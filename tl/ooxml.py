"""Word·PowerPoint·Excel 원본을 XML 수준에서 번역 — 표·그림·차트·서식은 그대로 두고 글만 바꾼다."""
from __future__ import annotations

import copy
import html
import io
import re
import zipfile
from collections import Counter

from lxml import etree

from .markup import TAG_RE, esc, plain

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
LETTER = re.compile(r"[A-Za-zÀ-ɏͰ-ϿЀ-ӿ가-힣぀-ヿ一-鿿]")
KO_FONT = "맑은 고딕"


def kind_of(name: str, data: bytes) -> str | None:
    n = name.lower()
    for ext in ("docx", "pptx", "xlsx"):
        if n.endswith("." + ext):
            return ext
    try:
        names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    except zipfile.BadZipFile:
        return None
    if "word/document.xml" in names:
        return "docx"
    if "ppt/presentation.xml" in names:
        return "pptx"
    if "xl/workbook.xml" in names:
        return "xlsx"
    return None


def _parts(names: list[str], kind: str) -> list[str]:
    def num(x):
        m = re.search(r"(\d+)\.xml$", x)
        return int(m.group(1)) if m else 0
    if kind == "docx":
        order = ["word/document.xml"]
        order += sorted([n for n in names if re.match(r"word/(header|footer)\d*\.xml$", n)], key=num)
        order += [n for n in ("word/footnotes.xml", "word/endnotes.xml", "word/comments.xml") if n in names]
        return [n for n in order if n in names]
    if kind == "pptx":
        slides = sorted([n for n in names if re.match(r"ppt/slides/slide\d+\.xml$", n)], key=num)
        notes = sorted([n for n in names if re.match(r"ppt/notesSlides/notesSlide\d+\.xml$", n)], key=num)
        return slides + notes
    if kind == "xlsx":
        return [n for n in ("xl/sharedStrings.xml",) if n in names] + \
            sorted([n for n in names if re.match(r"xl/worksheets/sheet\d+\.xml$", n)], key=num)
    return []


# ---- 글 조각(run) 다루기: Word w:r / PPT a:r / Excel r ----

def _ns(kind):
    return {"docx": W, "pptx": A, "xlsx": S}[kind]


def _run_style(kind, r):
    """(굵게, 기울임, 위/아래첨자, 색) — 덩어리 기본과 비교하는 데 쓴다."""
    ns = _ns(kind)
    if kind == "pptx":
        rpr = r.find(f"{{{A}}}rPr")
        if rpr is None:
            return (False, False, "", "")
        b = rpr.get("b") in ("1", "true")
        i = rpr.get("i") in ("1", "true")
        bl = rpr.get("baseline") or "0"
        va = "sup" if bl.lstrip("+").isdigit() and int(bl) > 0 else ("sub" if bl.startswith("-") else "")
        c = rpr.find(f"{{{A}}}solidFill/{{{A}}}srgbClr")
        return (b, i, va, c.get("val") if c is not None else "")
    rpr = r.find(f"{{{ns}}}rPr")
    if rpr is None:
        return (False, False, "", "")

    def on(tag):
        e = rpr.find(f"{{{ns}}}{tag}")
        return e is not None and e.get(f"{{{ns}}}val" if kind == "docx" else "val", "1") not in ("0", "false")
    va = rpr.find(f"{{{ns}}}vertAlign")
    vav = va.get(f"{{{ns}}}val" if kind == "docx" else "val") if va is not None else ""
    c = rpr.find(f"{{{ns}}}color")
    cv = (c.get(f"{{{ns}}}val") if kind == "docx" else c.get("rgb")) if c is not None else ""
    return (on("b"), on("i"), {"superscript": "sup", "subscript": "sub"}.get(vav or "", ""), cv or "")


def _run_text(kind, r) -> str | None:
    """조각의 글. 글이 아닌 조각(그림·필드 등)은 None."""
    if kind == "docx":
        out = []
        for ch in r:
            tag = etree.QName(ch).localname
            if tag == "t":
                out.append(ch.text or "")
            elif tag == "tab":
                out.append("\t")
            elif tag in ("br", "cr"):
                if ch.get(f"{{{W}}}type") in (None, "textWrapping"):
                    out.append("\n")
                else:
                    return None
            elif tag in ("rPr", "lastRenderedPageBreak", "softHyphen", "noBreakHyphen", "proofErr"):
                if tag == "noBreakHyphen":
                    out.append("-")
            else:
                return None
        return "".join(out)
    if kind == "pptx":
        t = r.find(f"{{{A}}}t")
        return (t.text or "") if t is not None else None
    t = r.find(f"{{{S}}}t")
    return (t.text or "") if t is not None else None


def _groups(kind, p):
    """덩어리 하나(문단)를 번역 단위로 나눈다 — 그림·필드·하이퍼링크 등 글이 아닌 것이 끼면 거기서 끊는다."""
    ns = _ns(kind)
    rtag = f"{{{ns}}}r"
    groups, cur = [], []
    for ch in p:
        tag = etree.QName(ch).localname
        if ch.tag == rtag and _run_text(kind, ch) is not None:
            cur.append(ch)
            continue
        if kind == "pptx" and tag == "br":
            cur.append(ch)
            continue
        if tag in ("pPr", "rPr", "proofErr", "bookmarkStart", "bookmarkEnd", "endParaRPr"):
            continue
        if cur:
            groups.append(cur)
        cur = []
        if kind == "docx" and tag in ("hyperlink", "smartTag", "ins", "fldSimple", "sdt"):
            # 안쪽 조각만 따로 한 묶음
            inner = [x for x in ch.iter(rtag) if _run_text(kind, x) is not None]
            if inner and all(x.getparent() is ch for x in inner):
                groups.append(inner)
    if cur:
        groups.append(cur)
    return groups


def _group_markup(kind, runs):
    styles = Counter()
    texts = []
    for r in runs:
        if kind == "pptx" and etree.QName(r).localname == "br":
            texts.append((None, "\n"))
            continue
        t = _run_text(kind, r) or ""
        st = _run_style(kind, r)
        styles[st] += len(t.strip())
        texts.append((st, t))
    base = styles.most_common(1)[0][0] if styles else (False, False, "", "")
    colors, ckey, out = {}, {}, []
    for st, t in texts:
        if st is None or not t.strip():
            out.append(esc(t))
            continue
        x = esc(t)
        wraps = []
        if st[2] and st[2] != base[2]:
            wraps.append(st[2])
        if st[0] and not base[0]:
            wraps.append("b")
        if st[1] and not base[1]:
            wraps.append("i")
        if st[3] and st[3] != base[3]:
            if st[3] not in ckey:
                ckey[st[3]] = f"c{len(ckey) + 1}"
                colors[ckey[st[3]]] = "#" + st[3][-6:]
            wraps.append(ckey[st[3]])
        for w in wraps:
            x = f"<{w}>{x}</{w}>"
        out.append(x)
    text = re.sub(r"</(\w+)>(\s*)<\1>", r"\2", "".join(out))
    return text, colors, base


def _units(kind, part, root):
    """번역 단위를 문서 순서대로: (id, 묶음 조각들, 문단 요소)."""
    ns = _ns(kind)
    n = 0
    if kind == "xlsx" and part.endswith("sharedStrings.xml"):
        for si in root.iter(f"{{{S}}}si"):
            n += 1
            rs = si.findall(f"{{{S}}}r")
            if rs:
                yield f"{part}#{n}", rs, si
            else:
                t = si.find(f"{{{S}}}t")
                if t is not None:
                    yield f"{part}#{n}", [si], si
        return
    if kind == "xlsx":  # 셀 안 글(inlineStr)
        for c in root.iter(f"{{{S}}}c"):
            if c.get("t") == "inlineStr":
                is_ = c.find(f"{{{S}}}is")
                if is_ is not None:
                    n += 1
                    rs = is_.findall(f"{{{S}}}r")
                    yield f"{part}#{n}", rs or [is_], is_
        return
    ptag = f"{{{ns}}}p"
    for p in root.iter(ptag):
        if p.find(f".//{ptag}") is not None:  # 글상자를 품은 문단은 안쪽 문단에서 처리
            continue
        for g in _groups(kind, p):
            n += 1
            yield f"{part}#{n}", g, p


def extract(data: bytes, kind: str) -> dict:
    z = zipfile.ZipFile(io.BytesIO(data))
    segs = []
    for part in _parts(z.namelist(), kind):
        root = etree.fromstring(z.read(part))
        for uid, runs, _ in _units(kind, part, root):
            text, colors, base = _group_markup(kind, runs)
            pt = plain(text)
            if not pt.strip():
                continue
            segs.append({"id": uid, "part": part, "kind": "notes" if "notesSlide" in part else
                         ("header_footer" if re.search(r"header|footer", part) else "body"),
                         "translate": bool(LETTER.search(pt)), "text": text, "colors": colors, "chars": len(pt)})
    return {"segments": segs, "pages": [], "scanned_pages": []}


# ---- 다시 쓰기 ----

def _new_runs(kind, proto, text, colors, target_ko):
    """번역문(표시 태그) → 원래 첫 조각의 서식을 바탕으로 만든 조각들."""
    ns = _ns(kind)
    out = []
    st = {"b": 0, "i": 0, "sup": 0, "sub": 0}
    col = []
    for x in re.split(r"(</?(?:b|i|sup|sub|c\d{1,2})>)", text):
        if not x:
            continue
        m = re.fullmatch(r"<(/?)(b|i|sup|sub|c\d{1,2})>", x)
        if m:
            close, name = m.group(1) == "/", m.group(2)
            if name.startswith("c"):
                if close:
                    if col:
                        col.pop()
                else:
                    col.append(colors.get(name, ""))
            else:
                st[name] = max(0, st[name] + (-1 if close else 1))
            continue
        t = html.unescape(x)
        pieces = re.split(r"(\t|\n)", t) if kind == "docx" else re.split(r"(\n)", t)
        for piece in pieces:
            if piece == "":
                continue
            if kind == "pptx" and piece == "\n":
                br = etree.Element(f"{{{A}}}br")
                rp = proto.find(f"{{{A}}}rPr")
                if rp is not None:
                    br.append(copy.deepcopy(rp))
                out.append(br)
                continue
            r = etree.Element(proto.tag)
            rp = proto.find(f"{{{ns}}}rPr")
            rp = copy.deepcopy(rp) if rp is not None else None
            r_style = (st["b"] > 0, st["i"] > 0, "sup" if st["sup"] else ("sub" if st["sub"] else ""), col[-1] if col else "")
            rp = _apply_style(kind, rp, r_style, target_ko)
            if rp is not None:
                r.append(rp)
            if kind == "docx" and piece == "\t":
                etree.SubElement(r, f"{{{W}}}tab")
            elif kind == "docx" and piece == "\n":
                etree.SubElement(r, f"{{{W}}}br")
            else:
                t_el = etree.SubElement(r, f"{{{ns}}}t")
                t_el.text = piece
                if kind != "pptx" and (piece != piece.strip()):
                    t_el.set(XML_SPACE, "preserve")
            out.append(r)
    return out


def _apply_style(kind, rp, style, target_ko):
    b, i, va, color = style
    ns = _ns(kind)
    if kind == "pptx":
        if rp is None:
            rp = etree.Element(f"{{{A}}}rPr")
        if b:
            rp.set("b", "1")
        if i:
            rp.set("i", "1")
        if va:
            rp.set("baseline", "30000" if va == "sup" else "-25000")
        if color:
            for f in rp.findall(f"{{{A}}}solidFill"):
                rp.remove(f)
            sf = etree.Element(f"{{{A}}}solidFill")
            etree.SubElement(sf, f"{{{A}}}srgbClr", val=color.lstrip("#")[-6:].upper())
            # rPr 자식 순서: ln, fill, effect ... latin, ea — fill은 앞쪽에
            rp.insert(0, sf)
        if target_ko:
            rp.set("lang", "ko-KR")  # en-US면 PowerPoint가 한글을 글자 단위로 끊음
            rp.set("altLang", "en-US")
            ea = rp.find(f"{{{A}}}ea")
            if ea is None:
                ea = etree.SubElement(rp, f"{{{A}}}ea")
            ea.set("typeface", KO_FONT)
        return rp
    if rp is None and not (b or i or va or color or (target_ko and kind == "docx")):
        return None
    if rp is None:
        rp = etree.Element(f"{{{ns}}}rPr")
    q = (lambda a: f"{{{W}}}{a}") if kind == "docx" else (lambda a: a)

    def setel(tag, attrs=None, front=False):
        e = rp.find(f"{{{ns}}}{tag}")
        if e is None:
            e = etree.Element(f"{{{ns}}}{tag}")
            rp.insert(0, e) if front else rp.append(e)
        for k, v in (attrs or {}).items():
            e.set(q(k), v)
        return e
    if b:
        setel("b")
    if i:
        setel("i")
    if color:
        setel("color", {"val": color.lstrip("#")[-6:].upper()} if kind == "docx" else {"rgb": "FF" + color.lstrip("#")[-6:].upper()})
    if va:
        setel("vertAlign", {"val": "superscript" if va == "sup" else "subscript"})
    if target_ko and kind == "docx":
        rf = setel("rFonts", front=True)
        rf.set(q("eastAsia"), KO_FONT)
        rf.set(q("hint"), "eastAsia")
    if kind == "docx":
        _order_wrpr(rp)
    return rp


_WRPR_ORDER = ["rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike", "dstrike", "outline", "shadow",
               "emboss", "imprint", "noProof", "snapToGrid", "vanish", "webHidden", "color", "spacing", "w", "kern",
               "position", "sz", "szCs", "highlight", "u", "effect", "bdr", "shd", "fitText", "vertAlign", "rtl", "cs",
               "em", "lang", "eastAsianLayout", "specVanish", "oMath"]


def _order_wrpr(rp):
    kids = list(rp)
    kids.sort(key=lambda e: _WRPR_ORDER.index(etree.QName(e).localname) if etree.QName(e).localname in _WRPR_ORDER else 99)
    for e in kids:
        rp.remove(e)
    for e in kids:
        rp.append(e)


def build(data: bytes, kind: str, tr: dict[str, str], target_lang: str = "ko") -> tuple[bytes, dict]:
    target_ko = target_lang.lower().startswith("ko")
    zin = zipfile.ZipFile(io.BytesIO(data))
    parts = set(_parts(zin.namelist(), kind))
    out = io.BytesIO()
    report = {"placed": 0, "same_as_source": 0}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            raw = zin.read(info.filename)
            if info.filename in parts:
                root = etree.fromstring(raw)
                units = list(_units(kind, info.filename, root))
                for uid, runs, _ in units:
                    if uid not in tr:
                        continue
                    text, colors, _base = _group_markup(kind, runs)
                    if re.sub(r"\s+", " ", plain(tr[uid])).strip() == re.sub(r"\s+", " ", plain(text)).strip():
                        report["same_as_source"] += 1
                        continue
                    _replace(kind, runs, tr[uid], colors, target_ko)
                    report["placed"] += 1
                raw = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            zout.writestr(info, raw)
    return out.getvalue(), report


def _replace(kind, runs, text, colors, target_ko):
    if kind == "xlsx" and len(runs) == 1 and etree.QName(runs[0]).localname in ("si", "is"):
        holder = runs[0]
        t = holder.find(f"{{{S}}}t")
        t.text = plain(text)
        if t.text != t.text.strip():
            t.set(XML_SPACE, "preserve")
        return
    _t, _c, base = _group_markup(kind, runs)
    rr = [r for r in runs if etree.QName(r).localname == "r"]
    # 덩어리 기본 서식인 조각을 바탕으로(첫 조각이 굵은 낱말이면 전체가 굵어지는 것을 막음)
    proto = next((r for r in rr if _run_style(kind, r) == base), rr[0] if rr else runs[0])
    parent = proto.getparent()
    pos = parent.index(runs[0])
    new = _new_runs(kind, proto, text, colors, target_ko)
    for r in runs:
        r.getparent().remove(r)
    for k, r in enumerate(new):
        parent.insert(pos + k, r)
    if kind == "pptx" and target_ko and etree.QName(parent).localname == "p":
        ppr = parent.find(f"{{{A}}}pPr")
        if ppr is None:
            ppr = etree.Element(f"{{{A}}}pPr")
            parent.insert(0, ppr)
        ppr.set("eaLnBrk", "0")  # 한국어를 낱말 단위로 줄바꿈
