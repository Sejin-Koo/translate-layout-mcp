"""여러 결과 파일을 한 파일로 합친다(1.8.0 — 2026-12-12 사용자 결정: 여러 문서의 쪽을 PDF·Word·PPT·엑셀 하나로).

parts: [{"data": bytes, "name": str, "pages": [쪽 번호(결과 파일 기준, 1부터)] | None,
         "sheets": [시트 이름] | None, "pdf_pages": bool(Word를 PDF 원본에서 만든 쪽 단위 문서인지)}]
결과: (bytes, report)
"""
from __future__ import annotations

import copy
import io
import re

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def combine(parts, fmt):
    if not parts:
        raise ValueError("합칠 파일이 없습니다")
    fn = {"pdf": _pdf, "docx": _docx, "pptx": _pptx, "xlsx": _xlsx}.get(fmt)
    if not fn:
        raise ValueError("합칠 수 있는 형식은 pdf·docx·pptx·xlsx입니다")
    return fn(parts)


# ---------------- PDF ----------------

def _pdf(parts):
    import pymupdf
    base = pymupdf.open()
    rows = []
    for p in parts:
        d = pymupdf.open(stream=p["data"], filetype="pdf")
        sel = _sel(p.get("pages"), d.page_count, p["name"])
        for i in sel:
            base.insert_pdf(d, from_page=i - 1, to_page=i - 1)
        rows.append({"file": p["name"], "pages": len(sel)})
    toc = []
    at = 1
    for p, r in zip(parts, rows):  # 책갈피: 파일마다 하나(PDF 보기 프로그램 옆 목록에서 바로 감)
        toc.append([1, re.sub(r"\.[A-Za-z0-9]+$", "", p["name"])[:80], at])
        at += r["pages"]
    try:
        base.set_toc(toc)
    except Exception:
        pass
    return base.tobytes(garbage=3, deflate=True), {"parts": rows, "pages": base.page_count}


def _sel(pages, n, name):
    if not pages:
        return list(range(1, n + 1))
    bad = [x for x in pages if not 1 <= x <= n]
    if bad:
        raise ValueError(f"{name}: 없는 쪽 {bad[:5]} — 이 파일은 {n}쪽입니다")
    return list(pages)


# ---------------- Word ----------------

def _page_paras(body):
    return [el for el in body if el.tag == W + "p"]


def _docx_pages(doc, pages, name):
    """PDF 원본에서 만든 Word(쪽마다 문단 하나 + 구역 나눔)에서 고른 쪽만 남긴다."""
    body = doc.element.body
    paras = _page_paras(body)
    sel = _sel(pages, len(paras), name)
    keep = set(sel)
    order = [paras[i - 1] for i in sel]
    last_sect = None
    # 마지막 쪽의 구역 설정(쪽 크기)을 본문 끝 구역으로 옮긴다
    for i, el in enumerate(paras, 1):
        if i not in keep:
            body.remove(el)
    for el in order:
        body.remove(el)
    sect_body = body.find(W + "sectPr")
    for el in order:
        sect_body.addprevious(el)
    tail = order[-1]
    ppr = tail.find(W + "pPr")
    sp = ppr.find(W + "sectPr") if ppr is not None else None
    if sp is not None:
        ppr.remove(sp)
        last_sect = sp
    # 쪽 순서를 바꾼 경우 앞 쪽들의 구역 설정도 각자 문단에 있으므로 그대로 둔다. 원래 마지막 쪽이 앞으로 오면 본문 끝 구역을 그 문단에 붙인다
    for el in order[:-1]:
        p2 = el.find(W + "pPr")
        if p2 is None or p2.find(W + "sectPr") is None:
            if p2 is None:
                p2 = el.makeelement(W + "pPr", {})
                el.insert(0, p2)
            p2.append(copy.deepcopy(sect_body))
    if last_sect is not None:
        body.replace(sect_body, last_sect)
    return len(sel)


def _docx(parts):
    import docx
    from docxcompose.composer import Composer

    docs, rows = [], []
    for p in parts:
        d = docx.Document(io.BytesIO(p["data"]))
        if p.get("pages"):
            if not p.get("pdf_pages"):
                raise ValueError(f"{p['name']}: Word 원본은 쪽을 고를 수 없습니다(쪽이 정해지지 않는 문서) — 파일 전체를 넣거나, "
                                 "원본에서 필요한 부분만 남겨 다시 올리세요")
            n = _docx_pages(d, p["pages"], p["name"])
        else:
            n = len(_page_paras(d.element.body)) if p.get("pdf_pages") else None
        docs.append(d)
        rows.append({"file": p["name"], "pages": n})
    master = docs[0]
    comp = Composer(master)
    for d in docs[1:]:
        # 앞 문서 끝에서 구역을 나눠 다음 문서가 새 쪽에서, 자기 쪽 크기·여백으로 시작하게 한다
        body = master.element.body
        sect = body.find(W + "sectPr")
        brk = master.element.body.makeelement(W + "p", {})
        ppr = brk.makeelement(W + "pPr", {})
        ppr.append(copy.deepcopy(sect))
        brk.append(ppr)
        sect.addprevious(brk)
        src = d.element.body.find(W + "sectPr")
        if src is not None:
            new = copy.deepcopy(src)
            for ref in list(new):
                if ref.tag in (W + "headerReference", W + "footerReference"):
                    new.remove(ref)
            body.replace(sect, new)
        comp.append(d)
    out = io.BytesIO()
    comp.save(out)
    return out.getvalue(), {"parts": rows}


# ---------------- PowerPoint ----------------

def _pptx(parts):
    from pptx import Presentation

    prs = [Presentation(io.BytesIO(p["data"])) for p in parts]
    dst = prs[0]
    rows = []
    # 첫 파일을 바탕으로: 고른 쪽만 남기고 순서대로
    first_sel = _sel(parts[0].get("pages"), len(dst.slides), parts[0]["name"])
    _keep_slides(dst, first_sel)
    rows.append({"file": parts[0]["name"], "slides": len(first_sel)})
    scaled = []
    for p, src in zip(parts[1:], prs[1:]):
        sel = _sel(p.get("pages"), len(src.slides), p["name"])
        sx = dst.slide_width / src.slide_width
        sy = dst.slide_height / src.slide_height
        if abs(sx - 1) > 0.01 or abs(sy - 1) > 0.01:
            scaled.append(p["name"])
        for i in sel:
            _copy_slide(dst, src.slides[i - 1], src)
        rows.append({"file": p["name"], "slides": len(sel)})
    out = io.BytesIO()
    dst.save(out)
    rep = {"parts": rows, "slides": len(dst.slides)}
    if scaled:
        rep["resized"] = scaled  # 슬라이드 크기가 달라 줄이거나 늘려 맞춘 파일
    return out.getvalue(), rep


def _keep_slides(prs, sel):
    lst = prs.slides._sldIdLst
    ids = list(lst)
    keep = []
    for i in sel:  # 같은 슬라이드를 두 번 고르면 한 번만(같은 슬라이드 부품을 두 번 가리키면 파일이 깨짐)
        if ids[i - 1] not in keep:
            keep.append(ids[i - 1])
    for el in ids:
        lst.remove(el)
    for el in keep:
        lst.append(el)
    # 빠진 슬라이드의 관계는 남겨도 열 때 문제없음(목록에 없는 슬라이드는 보이지 않음). 저장 크기를 줄이려 지운다
    used = {el.get(f"{{{R_NS}}}id") for el in keep}
    for rid, rel in list(prs.part.rels.items()):
        if rel.reltype.endswith("/slide") and rid not in used:
            prs.part.drop_rel(rid)
    # 남은 슬라이드 부품 이름을 1부터 다시 매긴다 — 안 하면 뒤에 붙이는 슬라이드가 남은 이름과 겹쳐 파일이 깨진다
    prs.part.rename_slide_parts([el.get(f"{{{R_NS}}}id") for el in keep])


def _blank_layout(prs):
    for lay in prs.slide_layouts:
        if lay.name and lay.name.lower() in ("blank", "빈 화면"):
            return lay
    return min(prs.slide_layouts, key=lambda l: len(l.placeholders))


def _copy_slide(dst, s, src_prs):
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    from pptx.opc.package import Part
    from pptx.opc.packuri import PackURI

    new = dst.slides.add_slide(_blank_layout(dst))
    tree = new.shapes._spTree
    for el in list(tree):
        if el.tag.split("}")[1] not in ("nvGrpSpPr", "grpSpPr"):
            tree.remove(el)
    sx = dst.slide_width / src_prs.slide_width
    sy = dst.slide_height / src_prs.slide_height
    k = min(sx, sy)
    ox = (dst.slide_width - src_prs.slide_width * k) / 2
    oy = (dst.slide_height - src_prs.slide_height * k) / 2
    rmap = {}
    memo = {}

    def clone(part):
        if id(part) in memo:
            return memo[id(part)]
        tmpl = re.sub(r"\d*(\.[A-Za-z0-9]+)$", r"%d\1", str(part.partname))
        pn = dst.part.package.next_partname(tmpl) if "%d" in tmpl else PackURI(str(part.partname))
        np = Part(pn, part.content_type, dst.part.package, part.blob)
        memo[id(part)] = np
        for rid, rel in part.rels.items():
            if rel.is_external:
                np.rels._rels[rid] = type(rel)(np.rels._base_uri, rid, rel.reltype, rel._target_mode, rel._target)
            else:
                tgt = clone(rel.target_part)
                np.rels._rels[rid] = type(rel)(np.rels._base_uri, rid, rel.reltype, rel._target_mode, tgt)
        return np

    for rid, rel in s.part.rels.items():
        if rel.reltype in (RT.SLIDE_LAYOUT, RT.NOTES_SLIDE):
            continue
        if rel.is_external:
            rmap[rid] = new.part.relate_to(rel.target_ref, rel.reltype, is_external=True)
        elif rel.reltype == RT.IMAGE:
            _, nrid = new.part.get_or_add_image_part(io.BytesIO(rel.target_part.blob))
            rmap[rid] = nrid
        else:
            rmap[rid] = new.part.relate_to(clone(rel.target_part), rel.reltype)
    # 바탕
    sbg = s._element.cSld.bg
    if sbg is not None:
        nbg = copy.deepcopy(sbg)
        new._element.cSld.insert(0, nbg)
        _remap(nbg, rmap)
    for el in s.shapes._spTree:
        if el.tag.split("}")[1] in ("nvGrpSpPr", "grpSpPr"):
            continue
        c = copy.deepcopy(el)
        _remap(c, rmap)
        if abs(k - 1) > 0.001 or ox or oy:
            _scale(c, k, ox, oy)
        tree.append(c)
    return new


def _remap(el, rmap):
    for node in el.iter():
        for att, val in list(node.attrib.items()):
            if att.startswith(f"{{{R_NS}}}") and val in rmap:
                node.set(att, rmap[val])


def _scale(el, k, ox, oy):
    A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    xf = None
    for path in (f"{P}spPr/{A}xfrm", f"{P}grpSpPr/{A}xfrm", f"{P}xfrm"):
        xf = el.find(path)
        if xf is not None:
            break
    if xf is None:
        return
    off, ext = xf.find(A + "off"), xf.find(A + "ext")
    if off is not None:
        off.set("x", str(int(int(off.get("x")) * k + ox)))
        off.set("y", str(int(int(off.get("y")) * k + oy)))
    if ext is not None:
        ext.set("cx", str(int(int(ext.get("cx")) * k)))
        ext.set("cy", str(int(int(ext.get("cy")) * k)))


# ---------------- Excel ----------------

def _xlsx(parts):
    import openpyxl
    from openpyxl.utils import get_column_letter

    out = openpyxl.Workbook()
    out.remove(out.active)
    rows, dropped, used = [], [], set()
    for p in parts:
        wb = openpyxl.load_workbook(io.BytesIO(p["data"]))
        names = p.get("sheets") or wb.sheetnames
        miss = [x for x in names if x not in wb.sheetnames]
        if miss:
            raise ValueError(f"{p['name']}: 없는 시트 {miss[:5]} — 이 파일의 시트는 {wb.sheetnames}")
        stem = re.sub(r"\.[A-Za-z0-9]+$", "", p["name"])
        for sn in names:
            ws = wb[sn]
            title = sn if sn not in used else f"{stem[:20]}_{sn}"[:31]
            n = 2
            while title in used:
                title = f"{title[:28]}_{n}"
                n += 1
            used.add(title)
            t = out.create_sheet(title)
            for row in ws.iter_rows():
                for c in row:
                    if c.value is None and not c.has_style:
                        continue
                    d = t.cell(row=c.row, column=c.column, value=c.value)
                    if c.has_style:
                        d.font = copy.copy(c.font)
                        d.fill = copy.copy(c.fill)
                        d.border = copy.copy(c.border)
                        d.alignment = copy.copy(c.alignment)
                        d.number_format = c.number_format
                        d.protection = copy.copy(c.protection)
            for rng in ws.merged_cells.ranges:
                t.merge_cells(str(rng))
            for key, dim in ws.column_dimensions.items():
                if dim.width:
                    t.column_dimensions[key].width = dim.width
                t.column_dimensions[key].hidden = dim.hidden
            for key, dim in ws.row_dimensions.items():
                if dim.height:
                    t.row_dimensions[key].height = dim.height
            t.freeze_panes = ws.freeze_panes
            t.sheet_view.showGridLines = ws.sheet_view.showGridLines
            for col in range(1, (ws.max_column or 0) + 1):
                get_column_letter(col)
            lost = len(getattr(ws, "_charts", [])) + len(getattr(ws, "_images", []))
            if lost:
                dropped.append({"sheet": title, "charts_images": lost})
            rows.append({"file": p["name"], "sheet": sn, "as": title})
    buf = io.BytesIO()
    out.save(buf)
    rep = {"parts": rows}
    if dropped:
        rep["dropped"] = dropped  # 차트·그림은 옮기지 못함 — 원본 파일에서 확인
    if any(r["as"] != r["sheet"] for r in rows):
        rep["renamed_note"] = "같은 이름 시트는 파일 이름을 붙여 바꿨습니다 — 다른 시트를 가리키는 수식은 원래 이름을 찾지 못할 수 있습니다"
    return buf.getvalue(), rep
