"""한글(HWPX) 원본 번역 — 본문·표 칸·머리말·꼬리말·각주의 글만 바꾸고 서식·표·그림은 그대로 둔다.

HWPX 글 조각(hp:run)은 서식을 번호(charPrIDRef)로 가리킨다. 덩어리에서 가장 많이 쓴 서식이 기본이고,
다른 서식 조각은 <c1>·<c2>… 태그로 표시한다(태그마다 서식 번호를 기억해 두었다가 그대로 되살린다).
"""
from __future__ import annotations

import html
import io
import re
import zipfile
from collections import Counter

from lxml import etree

from .markup import esc, plain

HP = "http://www.hancom.co.kr/hwpml/2011/paragraph"
LETTER = re.compile(r"[A-Za-zÀ-ɏͰ-ϿЀ-ӿ가-힣぀-ヿ一-鿿]")
INLINE_TEXT = {"tab": "\t", "lineBreak": "\n", "fwSpace": " ", "nbSpace": " ", "hyphen": "-"}


def is_hwpx(name: str, data: bytes) -> bool:
    if name.lower().endswith(".hwpx"):
        return True
    try:
        return "Contents/section0.xml" in zipfile.ZipFile(io.BytesIO(data)).namelist()
    except zipfile.BadZipFile:
        return False


def _parts(names):
    secs = [n for n in names if re.match(r"Contents/section\d+\.xml$", n)]
    return sorted(secs, key=lambda x: int(re.search(r"(\d+)\.xml$", x).group(1)))


def _q(tag):
    return f"{{{HP}}}{tag}"


def _run_text(r) -> str | None:
    """조각의 글. 표·그림·필드 같은 개체가 든 조각은 None(번역 단위의 경계)."""
    out = []
    for ch in r:
        tag = etree.QName(ch).localname
        if tag == "t":
            out.append(ch.text or "")
            for sub in ch:
                st = etree.QName(sub).localname
                out.append(INLINE_TEXT.get(st, ""))
                out.append(sub.tail or "")
        elif tag in ("secPr", "ctrl", "tbl", "pic", "container", "ole", "equation", "rect", "ellipse", "line",
                     "arc", "polygon", "curve", "connectLine", "textart", "compose", "dutmal", "btn", "radioBtn",
                     "checkBtn", "comboBox", "edit", "listBox", "scrollBar", "video", "chart", "fieldBegin", "fieldEnd"):
            return None
    return "".join(out)


def _groups(p):
    groups, cur = [], []
    for ch in p:
        tag = etree.QName(ch).localname
        if tag == "run":
            t = _run_text(ch)
            if t is not None:
                cur.append(ch)
                continue
        elif tag == "linesegarray":
            continue
        if cur:
            groups.append(cur)
        cur = []
    if cur:
        groups.append(cur)
    return groups


def _markup(runs):
    cnt = Counter()
    parts = []
    for r in runs:
        t = _run_text(r) or ""
        cp = r.get("charPrIDRef", "0")
        cnt[cp] += len(t.strip())
        parts.append((cp, t))
    base = cnt.most_common(1)[0][0] if cnt else "0"
    styles, key, out = {}, {}, []
    for cp, t in parts:
        x = esc(t)
        if cp != base and t.strip():
            if cp not in key:
                key[cp] = f"c{len(key) + 1}"
                styles[key[cp]] = "@" + cp
            x = f"<{key[cp]}>{x}</{key[cp]}>"
        out.append(x)
    text = re.sub(r"</(\w+)>(\s*)<\1>", r"\2", "".join(out))
    return text, styles, base


def _units(part, root):
    n = 0
    for p in root.iter(_q("p")):
        for g in _groups(p):
            n += 1
            yield f"{part}#{n}", g, p


def extract(data: bytes) -> dict:
    z = zipfile.ZipFile(io.BytesIO(data))
    segs = []
    for part in _parts(z.namelist()):
        root = etree.fromstring(z.read(part))
        for uid, runs, p in _units(part, root):
            text, styles, _ = _markup(runs)
            pt = plain(text)
            if not pt.strip():
                continue
            anc = {etree.QName(a).localname for a in p.iterancestors()}
            kind = "header_footer" if anc & {"header", "footer"} else ("table" if "tc" in anc else
                                                                       ("notes" if anc & {"footNote", "endNote"} else "body"))
            segs.append({"id": uid, "part": part, "kind": kind, "translate": bool(LETTER.search(pt)),
                         "text": text, "colors": styles, "chars": len(pt)})
    return {"segments": segs, "pages": [], "scanned_pages": []}


def _new_runs(text, styles, base):
    out, stack = [], []
    for x in re.split(r"(</?(?:b|i|sup|sub|c\d{1,2})>)", text):
        if not x:
            continue
        m = re.fullmatch(r"<(/?)(b|i|sup|sub|c\d{1,2})>", x)
        if m:
            if m.group(2).startswith("c"):
                if m.group(1):
                    stack and stack.pop()
                else:
                    stack.append(styles.get(m.group(2), "@" + base)[1:])
            continue  # b·i·sup·sub은 HWPX 서식 번호로 바꿀 수 없어 글만 넣는다(원문에 없던 태그)
        t = html.unescape(x)
        r = etree.Element(_q("run"), charPrIDRef=stack[-1] if stack else base)
        te = etree.SubElement(r, _q("t"))
        last = None
        for piece in re.split(r"(\t|\n)", t):
            if piece in ("\t", "\n"):
                last = etree.SubElement(te, _q("tab" if piece == "\t" else "lineBreak"))
            elif piece:
                if last is None:
                    te.text = (te.text or "") + piece
                else:
                    last.tail = (last.tail or "") + piece
        out.append(r)
    return out


def build(data: bytes, tr: dict[str, str], target_lang: str = "ko") -> tuple[bytes, dict]:
    zin = zipfile.ZipFile(io.BytesIO(data))
    parts = set(_parts(zin.namelist()))
    out = io.BytesIO()
    report = {"placed": 0, "same_as_source": 0}
    with zipfile.ZipFile(out, "w") as zout:
        for info in zin.infolist():
            raw = zin.read(info.filename)
            if info.filename in parts:
                root = etree.fromstring(raw)
                for uid, runs, p in list(_units(info.filename, root)):
                    if uid not in tr:
                        continue
                    text, styles, base = _markup(runs)
                    if re.sub(r"\s+", " ", plain(tr[uid])).strip() == re.sub(r"\s+", " ", plain(text)).strip():
                        report["same_as_source"] += 1
                        continue
                    pos = p.index(runs[0])
                    for r in runs:
                        p.remove(r)
                    for k, r in enumerate(_new_runs(tr[uid], styles, base)):
                        p.insert(pos + k, r)
                    # 줄 배치 정보는 원문 기준이라 지운다(한글이 열 때 다시 계산)
                    for ls in p.findall(_q("linesegarray")):
                        p.remove(ls)
                    report["placed"] += 1
                raw = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            # mimetype은 압축하지 않고 맨 앞에(HWPX·ODF 규칙)
            zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            zi.external_attr = info.external_attr
            zi.compress_type = (zipfile.ZIP_STORED if info.filename == "mimetype" or info.filename.endswith("/")
                                else zipfile.ZIP_DEFLATED)  # 폴더 항목은 내용 없이
            zout.writestr(zi, raw)
    return out.getvalue(), report
