"""PDF 번역 결과를 편집 가능한 Word·PowerPoint로 — 쪽마다 글자를 지운 바탕 그림 위에 글상자를 얹는다."""
from __future__ import annotations

import html as htmllib
import io
import math
import re
from xml.sax.saxutils import escape as xesc

import pymupdf

from . import pdfx

EMU = 12700  # 1pt
FONT = "맑은 고딕"
TAG = re.compile(r"(</?(?:b|i|sup|sub|c\d{1,2})>)")


def runs(text: str, colors: dict, base_color: str):
    """표시 태그가 든 글 → 문단마다 [(글, 굵게, 기울임, 위첨자, 아래첨자, 색)]."""
    paras = []
    for para in (text or "").split("\n"):
        st = {"b": 0, "i": 0, "sup": 0, "sub": 0}
        col = []
        rs = []
        for x in TAG.split(para):
            if not x:
                continue
            m = re.fullmatch(r"<(/?)(b|i|sup|sub|c\d{1,2})>", x)
            if m:
                close, name = m.group(1) == "/", m.group(2)
                if name.startswith("c"):
                    if close:
                        col and col.pop()
                    else:
                        col.append(colors.get(name, base_color))
                else:
                    st[name] = max(0, st[name] + (-1 if close else 1))
                continue
            rs.append((htmllib.unescape(x), bool(st["b"]), bool(st["i"]), bool(st["sup"]), bool(st["sub"]),
                       (col[-1] if col else base_color).lstrip("#")))
        paras.append(rs)
    return paras


def _malgun_k(text) -> float:
    """1.8.6: Word·PPT 글꼴(맑은 고딕)의 한글은 글자 폭이 1.0em으로 PDF 글꼴(본고딕 0.92em)보다 약 9% 넓다(2026-12-13 Office 화면 실측 —
    10pt '가' 30자 298pt). PDF 기준으로 맞춘 크기를 그대로 쓰면 Word에서 줄이 더 바뀌어 그림 노드 글이 상자 밖으로 넘치고 본문 글상자가
    아래 글상자와 겹쳤다(답변 비교 40). 한글 비율만큼 줄이고 2% 여유를 둔다. 라틴·숫자 폭은 두 글꼴이 거의 같다."""
    t = re.sub(r"<[^>]+>", "", text or "")
    t = re.sub(r"\s", "", t)
    if not t:
        return 1.0
    nh = len(re.findall(r"[\uac00-\ud7a3\u3130-\u318f]", t))
    if not nh:
        return 1.0
    w_pdf = 0.92 * nh + (len(t) - nh)
    w_word = 1.0 * nh + (len(t) - nh)
    return 0.98 * w_pdf / w_word


def _layout(data: bytes, segs, tr, target_lang, dpi):
    doc = pdfx.open_doc(data)
    pl = pdfx.plan(doc, segs, tr, target_lang, all_text=True)
    # 1.8.2: 그림 속 인식 글 중 번역하지 않은(원문 그대로 둔) 것은 PDF처럼 그림 화소를 그대로 둔다 — 전에는 Word·PPT에서
    # 지우고 인식 상자 높이로 다시 써서, 세로로 쌓인 행렬 기호('ABCDEFGH')가 39pt 글상자로 그림을 덮었다(2026-12-12 답변 비교 40)
    keep = {s["id"] for s in segs if s.get("ocr") and s.get("kind") == "figure_text"
            and not (s["id"] in tr and pdfx._norm(tr[s["id"]]) != pdfx._norm(s["text"]))}
    if keep:
        for pno in pl:
            pl[pno] = [r for r in pl[pno] if r["seg"]["id"] not in keep]
    pdfx.measure(doc, pl)
    arch0 = pdfx.font_archive(pl)
    pdfx.fit_ocr(doc, pl, arch0)  # 그림 속 글: 같은 크기끼리 비율 맞추기·도형 안 위아래 가운데
    bgs = pdfx.page_backgrounds(data, dpi=dpi, segs=[s for s in segs if s["id"] not in keep])
    pages = []
    for pno, page in enumerate(doc):
        m = page.rotation_matrix
        rows = []
        for r in pl.get(pno, []):
            s = r["seg"]
            rect = pymupdf.Rect(r["room"]) * m
            rect.normalize()
            if r.get("spare", 0) >= 0:  # 실제로 쓴 높이만큼만(아래 덩어리와 겹치지 않게)
                pass
            rot = (s.get("rot", 0) - page.rotation) % 360
            text = tr.get(s["id"]) if r["changed"] else s["text"]
            if s.get("ocr") and not str(text or "").strip():  # 일부러 비운 인식 글(덧쓰기로 대신함)은 글상자를 만들지 않는다
                continue
            rows.append({"id": s["id"], "rect": rect, "rot": rot, "size": math.floor(max(3, s["size"] * r.get("scale", 1) * _malgun_k(text)) * 2) / 2,  # 1.8.7: 최소 4→3pt — PDF는 그림 노드 글을 3.5pt대로 줄여 넣는데 Word만 4pt로 막혀 줄이 넘쳤다
                         "align": s["align"], "bold": s["bold"], "italic": s["italic"], "lh": s.get("lh"),
                         "paras": runs(text, s.get("colors", {}), s["color"]), "color": s["color"].lstrip("#"),
                         "overflow": r.get("spare", 0) < 0})
        pages.append({"w": page.rect.width, "h": page.rect.height, "bg": bgs[pno], "rows": rows})
    return pages


def dump_pages(pages) -> bytes:
    """나눠 만든 쪽 배치(바탕 그림 + 글상자)를 보관소에 두려고 바이트로(1.5.0 — 긴 문서를 쪽 묶음으로 나눠 만든 뒤 한 파일로 합침)."""
    import base64
    import json
    out = []
    for pg in pages:
        rows = [dict(r, rect=[r["rect"].x0, r["rect"].y0, r["rect"].x1, r["rect"].y1]) for r in pg["rows"]]
        out.append({"w": pg["w"], "h": pg["h"], "bg": base64.b64encode(pg["bg"]).decode(), "rows": rows})
    return json.dumps(out, ensure_ascii=False).encode()


def load_pages(raw: bytes):
    import base64
    import json
    pages = json.loads(raw)
    for pg in pages:
        pg["bg"] = base64.b64decode(pg["bg"])
        for r in pg["rows"]:
            r["rect"] = pymupdf.Rect(r["rect"])
            r["paras"] = [[tuple(x) for x in para] for para in r["paras"]]
    return pages


def layout(data: bytes, segs, tr, target_lang: str = "ko", dpi: int = 150):
    return _layout(data, segs, tr, target_lang, dpi)


# ---------------- PowerPoint ----------------

def to_pptx(data: bytes, segs, tr, target_lang: str = "ko", dpi: int = 150, pages=None) -> bytes:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.oxml.ns import qn
    from pptx.util import Emu, Pt

    if pages is None:
        pages = _layout(data, segs, tr, target_lang, dpi)
    prs = Presentation()
    prs.slide_width = Emu(int(pages[0]["w"] * EMU))
    prs.slide_height = Emu(int(pages[0]["h"] * EMU))
    blank = prs.slide_layouts[6]
    al = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT, "justify": PP_ALIGN.JUSTIFY}
    for pg in pages:
        sl = prs.slides.add_slide(blank)
        # 슬라이드 크기는 하나뿐이라, 크기·방향이 다른 쪽은 비율을 지켜 가운데에 맞춘다
        k = min(prs.slide_width / (pg["w"] * EMU), prs.slide_height / (pg["h"] * EMU))
        ox = (prs.slide_width - pg["w"] * EMU * k) / 2
        oy = (prs.slide_height - pg["h"] * EMU * k) / 2
        sl.shapes.add_picture(io.BytesIO(pg["bg"]), Emu(int(ox)), Emu(int(oy)),
                              Emu(int(pg["w"] * EMU * k)), Emu(int(pg["h"] * EMU * k)))
        for r in pg["rows"]:
            rc = r["rect"]
            w, h = rc.width, rc.height
            if r["rot"] in (90, 270):
                w, h = h, w
            cx, cy = (rc.x0 + rc.x1) / 2, (rc.y0 + rc.y1) / 2
            tb = sl.shapes.add_textbox(Emu(int(ox + (cx - w / 2) * EMU * k)), Emu(int(oy + (cy - h / 2) * EMU * k)),
                                       Emu(int(w * EMU * k)), Emu(int(h * EMU * k)))
            tb.name = r["id"]
            if r["rot"]:
                tb.rotation = (360 - r["rot"]) % 360
            tf = tb.text_frame
            tf.word_wrap = True
            tf.auto_size = MSO_AUTO_SIZE.NONE
            tf.vertical_anchor = MSO_ANCHOR.TOP
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            for pi, para in enumerate(r["paras"]):
                p = tf.paragraphs[0] if pi == 0 else tf.add_paragraph()
                p.alignment = al.get(r["align"], PP_ALIGN.LEFT)
                p._p.get_or_add_pPr().set("eaLnBrk", "0")  # 한국어를 낱말 단위로 줄바꿈(글자 중간에서 끊지 않음)
                if r["lh"]:
                    p.line_spacing = min(max(r["lh"], 1.0), 1.9) * 0.83  # PPT 줄 간격 1.0 ≈ 글자 크기의 1.2배
                for (t, b, i, sup, sub, col) in para:
                    run = p.add_run()
                    run.text = t
                    f = run.font
                    f.size = Pt(round(r["size"] * k * 2) / 2)
                    f.name = FONT
                    f.bold = b or r["bold"]
                    f.italic = i or r["italic"]
                    f.color.rgb = RGBColor.from_string(col.upper())
                    rpr = run._r.get_or_add_rPr()
                    ea = rpr.find(qn("a:ea"))
                    if ea is None:
                        ea = rpr.makeelement(qn("a:ea"), {})
                        rpr.append(ea)
                    ea.set("typeface", FONT)
                    if target_lang.lower().startswith("ko"):
                        # 글 조각 언어가 en-US(기본)면 PowerPoint가 한글을 글자 단위로 끊는다(2026-11-13 실측)
                        rpr.set("lang", "ko-KR")
                        rpr.set("altLang", "en-US")
                    if sup or sub:
                        rpr.set("baseline", "30000" if sup else "-25000")
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()


# ---------------- Word ----------------

def _wrun(t, b, i, sup, sub, col, size):
    rpr = [f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>']
    if b:
        rpr.append("<w:b/>")
    if i:
        rpr.append("<w:i/>")
    rpr.append(f'<w:color w:val="{col}"/>')
    rpr.append(f'<w:sz w:val="{int(round(size * 2))}"/><w:szCs w:val="{int(round(size * 2))}"/>')
    if sup or sub:
        rpr.append(f'<w:vertAlign w:val="{"superscript" if sup else "subscript"}"/>')
    return f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{xesc(t)}</w:t></w:r>'


def _anchor(rid_or_none, idx, x, y, w, h, inner, behind, rot=0, name="s"):
    # 1.8.4: 세로 글(90·270도)은 도형을 돌리지 않고 글 방향(vert)으로 — 도형 회전은 LibreOffice 등에서 무시돼 가로 글로 보였다
    vert = {90: "vert270", 270: "vert"}.get(rot % 360, "horz") if rot else "horz"
    rot_attr = f' rot="{int(((360 - rot) % 360) * 60000)}"' if rot and vert == "horz" else ""
    common = (f'<wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="{idx + 2}" '
              f'behindDoc="{1 if behind else 0}" locked="0" layoutInCell="1" allowOverlap="1">'
              f'<wp:simplePos x="0" y="0"/>'
              f'<wp:positionH relativeFrom="page"><wp:posOffset>{int(x)}</wp:posOffset></wp:positionH>'
              f'<wp:positionV relativeFrom="page"><wp:posOffset>{int(y)}</wp:posOffset></wp:positionV>'
              f'<wp:extent cx="{int(w)}" cy="{int(h)}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/>'
              f'<wp:docPr id="{idx + 1}" name="{name}"/><wp:cNvGraphicFramePr/>')
    if rid_or_none:
        g = (f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
             f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
             f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
             f'<pic:nvPicPr><pic:cNvPr id="{idx + 1}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
             f'<pic:blipFill><a:blip r:embed="{rid_or_none}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
             f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{int(w)}" cy="{int(h)}"/></a:xfrm>'
             f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>')
        return f'<w:r><w:drawing>{common}{g}</wp:anchor></w:drawing></w:r>'
    g = (f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
         f'<a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">'
         f'<wps:wsp><wps:cNvSpPr txBox="1"/>'
         f'<wps:spPr><a:xfrm{rot_attr}><a:off x="0" y="0"/><a:ext cx="{int(w)}" cy="{int(h)}"/></a:xfrm>'
         f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></wps:spPr>'
         f'<wps:txbx><w:txbxContent>{inner}</w:txbxContent></wps:txbx>'
         f'<wps:bodyPr rot="0" vert="{vert}" wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t" anchorCtr="0">'
         f'{"<a:noAutofit/>" if behind or rot else "<a:spAutoFit/>"}</wps:bodyPr></wps:wsp></a:graphicData></a:graphic>')
    return (f'<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing>{common}{g}</wp:anchor></w:drawing>'
            f'</mc:Choice></mc:AlternateContent></w:r>')


def to_docx(data: bytes, segs, tr, target_lang: str = "ko", dpi: int = 150, pages=None) -> bytes:
    import docx
    from docx.oxml import parse_xml
    from docx.shared import Pt

    if pages is None:
        pages = _layout(data, segs, tr, target_lang, dpi)
    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(9)
    st.element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", FONT)
    pf = st.paragraph_format
    pf.space_before = pf.space_after = Pt(0)
    body = d.element.body
    sect_proto = body[-1]
    for el in list(body):
        if el is not sect_proto:
            body.remove(el)
    ns = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
          'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
          'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
          'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')
    al = {"left": "left", "center": "center", "right": "right", "justify": "both"}
    idx = 0
    for pi, pg in enumerate(pages):
        rid, _ = d.part.get_or_add_image(io.BytesIO(pg["bg"]))
        parts = [_anchor(rid, idx, 0, 0, pg["w"] * EMU, pg["h"] * EMU, "", True, name=f"page{pi + 1}")]
        idx += 1
        for r in pg["rows"]:
            rc = r["rect"]
            w, h = rc.width, rc.height  # 1.8.4: 세로 글은 글 방향(vert)으로 쓰므로 상자는 쪽에 놓인 모양 그대로(돌리지 않음)
            cx, cy = (rc.x0 + rc.x1) / 2, (rc.y0 + rc.y1) / 2
            lh = int(round(min(max(r["lh"] or 1.2, 1.0), 1.9) * r["size"] * 20))
            ps = []
            for para in r["paras"]:
                rr = "".join(_wrun(t, b or r["bold"], i or r["italic"], sup, sub, col, r["size"])
                             for (t, b, i, sup, sub, col) in para) or ""
                # 한글·숫자 사이 자동 간격을 끈다(Word가 '2026 년'처럼 띄워 보이게 함)
                ps.append(f'<w:p><w:pPr><w:autoSpaceDE w:val="0"/><w:autoSpaceDN w:val="0"/>'
                          f'<w:spacing w:before="0" w:after="0" w:line="{lh}" w:lineRule="exact"/>'
                          f'<w:jc w:val="{al.get(r["align"], "left")}"/></w:pPr>{rr}</w:p>')
            parts.append(_anchor(None, idx, (cx - w / 2) * EMU, (cy - h / 2) * EMU, w * EMU, h * EMU,
                                 "".join(ps), False, r["rot"], name=r["id"]))
            idx += 1
        last = pi == len(pages) - 1
        sect = (f'<w:sectPr><w:pgSz w:w="{int(pg["w"] * 20)}" w:h="{int(pg["h"] * 20)}"'
                f'{" w:orient=\"landscape\"" if pg["w"] > pg["h"] else ""}/>'
                f'<w:pgMar w:top="0" w:right="0" w:bottom="0" w:left="0" w:header="0" w:footer="0" w:gutter="0"/>'
                f'</w:sectPr>')
        ppr = "" if last else f"<w:pPr>{sect}</w:pPr>"
        p = parse_xml(f'<w:p {ns}>{ppr}{"".join(parts)}</w:p>')
        body.insert(len(body) - 1, p)
        if last:
            new = parse_xml(f'<w:sectPr {ns}>' + sect[len("<w:sectPr>"):])
            body.replace(sect_proto, new)
    out = io.BytesIO()
    d.save(out)
    return out.getvalue()
