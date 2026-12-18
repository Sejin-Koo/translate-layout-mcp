"""PDF — 글 덩어리 꺼내기와 번역문 다시 넣기 (PyMuPDF)."""
from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf

from .markup import esc, plain, to_html

FONT_DIR = str(Path(__file__).resolve().parents[1] / "fonts")
LETTER = re.compile(r"[A-Za-zÀ-ɏͰ-ϿЀ-ӿ가-힣぀-ヿ一-鿿]")
CJK = re.compile(r"[가-힣぀-ヿ一-鿿]")
# 1.7.0: 수식 글꼴(TeX·newtx·STIX·Cambria Math 등)과 수식 기호
MATH_FONT = re.compile(r"CMMI|CMSY|CMEX|CMBSY|CMMIB|MSAM|MSBM|EUFM|EUSM|EUEX|RSFS|rtx|txsy|txex|txmi|txsym|NewTX(?:MI|SY|EX)|"
                       r"LMMath|Math|Symbol|STIX|MTSY|MTEX|MTMI|esint|wasy|stmary", re.I)
MATH_CH = re.compile(r"[\u2200-\u22FF\u2A00-\u2AFF\u0391-\u03C9\u03D1-\u03F6\u2190-\u21FF\u27E8-\u27EF\u2016\u2032-\u2034"
                     r"\u0300-\u036F=+\-<>()\[\]{}|/^_.,·∗*0-9¯ˆ˜′\s]")
# TeX가 악센트를 낱자 앞 띄움 글자로 찍은 것('Clavi´e', 'G¨unther') — 합친 글자로
_ACC = {"´": "\u0301", "`": "\u0300", "¨": "\u0308", "ˆ": "\u0302", "˜": "\u0303", "¸": "\u0327", "ˇ": "\u030C",
        "˘": "\u0306", "˙": "\u0307", "˚": "\u030A"}
_ACC_RE = re.compile("([" + "".join(_ACC) + r"])\s?([A-Za-z])")
ONLY_REF = re.compile(r"^\s*(https?://[!-~]+|www\.[!-~]+|[!-~]+@[!-~]+\.[!-~]+|doi:\s*[!-~]+|10\.\d{4,}/[!-~]+)\s*$", re.I)  # 주소 글자만(띄어쓰기 없는 중국어 문장 통째 일치 방지)


def _rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _hex(c: int) -> str:
    return "#%06X" % (c & 0xFFFFFF)


def _style(span) -> tuple:
    f = span.get("flags", 0)
    name = span.get("font", "")
    bold = bool(f & 16) or bool(re.search(r"bold|black|heavy|semibold|-(7|8|9)00", name, re.I))
    ital = bool(f & 2) or bool(re.search(r"italic|oblique", name, re.I))
    sup = bool(f & 1)
    return (round(span.get("size", 0) * 2) / 2, span.get("color", 0), bold, ital, sup)


_MATH_SYM = re.compile(r"[\u2200-\u22FF\u2A00-\u2AFF\u0391-\u03C9\u03D1-\u03F6\u2016\u2032-\u2034=]")


_MATH_WORDS = {"softmax", "attn", "sigmoid", "tanh", "relu", "gelu", "topk", "concat", "layernorm", "norm", "argmax", "argmin",
               "diag", "trace", "logit", "logits", "sign", "rank", "span", "sinh", "cosh", "arcsin", "arccos", "arctan", "mlp",
               "head", "heads", "comp", "exp", "log", "max", "min", "sup", "inf", "lim"}


def _mathy(sp) -> bool:
    """1.7.0: 수식 조각 — 수식 글꼴이거나, 수식 기호가 들어 있고 수식에 쓰는 글자로만 된 조각."""
    t = sp["text"].strip()
    if not t:
        return False
    if MATH_FONT.search(sp.get("font", "")):
        return True
    return bool(_MATH_SYM.search(t)) and all(MATH_CH.match(c) or c.isalpha() and len(t) <= 3 for c in t)


def _math_ratio(spans) -> float:
    tot = sum(len(sp["text"].strip()) for sp in spans)
    return sum(len(sp["text"].strip()) for sp in spans if _mathy(sp)) / tot if tot else 0.0


def _dom(l) -> tuple:
    """줄의 대표 글자 크기·굵기(글자 수 기준)."""
    c = Counter()
    for sp in l["spans"]:
        t = sp["text"].strip()
        if t:
            c[(round(sp["size"] * 2) / 2, bool(sp.get("flags", 0) & 16) or bool(re.search(r"bold|black|heavy", sp.get("font", ""), re.I)))] += len(t)
    return c.most_common(1)[0][0] if c else (0.0, False)


def _ltext(l) -> str:
    return "".join(sp["text"] for sp in l["spans"])


def _fix_metrics(blocks) -> None:
    """1.7.0: 글꼴 높이 정보가 부풀려진 PDF(중국 조판 프로그램 方正飞翔 등)는 줄 상자가 글자 크기의 2배를 넘어 위아래 줄과
    겹쳤다 — 번역문 자리와 지울 자리가 이웃 줄까지 덮어 글이 겹쳐 찍혔다(2026-12-10 중국어 논문). 줄 상자가 글자 크기의 1.45배를
    넘으면 기준선 기준으로(위 0.88배·아래 0.24배) 다시 잡는다."""
    for b in blocks:
        bb = None
        for l in b["lines"]:
            sps = [sp for sp in l["spans"] if sp["text"].strip()]
            lb = pymupdf.Rect(l["bbox"])
            if sps and _line_rot(l) == 0:
                sz = max(sp["size"] for sp in sps)
                if lb.height > 1.45 * sz:
                    y0 = min(sp["origin"][1] - 0.88 * sp["size"] for sp in sps)
                    y1 = max(sp["origin"][1] + 0.24 * sp["size"] for sp in sps)
                    for sp in l["spans"]:
                        r = pymupdf.Rect(sp["bbox"])
                        sp["bbox"] = (r.x0, max(r.y0, sp["origin"][1] - 0.88 * sp["size"]), r.x1,
                                      min(r.y1, sp["origin"][1] + 0.24 * sp["size"]))
                    lb = pymupdf.Rect(lb.x0, max(lb.y0, y0), lb.x1, min(lb.y1, y1))
                    l["bbox"] = tuple(lb)
            bb = pymupdf.Rect(lb) if bb is None else bb | lb
        if bb is not None:
            b["bbox"] = tuple(bb)


def _insert(host: list, add: list, m: pymupdf.Rect, mark: bool = True) -> list:
    """조각(add, 자리 m)을 줄의 조각들(host) 사이 x 자리에 넣는다. 한 조각이 다른 조각 글('and  is the block') 안의 빈자리에
    들어가면 그 빈칸에서 글을 나누고, 틈이 벌어진 곳에는 빈칸을 넣는다."""
    allsp = [dict(sp, _math=True) if mark else dict(sp) for sp in add if sp["text"].strip()] + [dict(sp) for sp in host]
    for _ in range(12):
        done = True
        for x in allsp:
            r = pymupdf.Rect(x["bbox"])
            t = x["text"]
            if x.get("_math") or len(t) <= 2:
                continue
            inner = [y for y in allsp if y is not x and y["text"].strip()
                     and r.x0 + 1 < (pymupdf.Rect(y["bbox"]).x0 + pymupdf.Rect(y["bbox"]).x1) / 2 < r.x1 - 1
                     and pymupdf.Rect(y["bbox"]).width < 0.8 * r.width]
            if not inner:
                continue
            yr = pymupdf.Rect(inner[0]["bbox"])
            cx = (yr.x0 + yr.x1) / 2
            gaps = [mm.start() for mm in re.finditer(r" {2,}", t)] or [mm.start() for mm in re.finditer(r" ", t)]
            if not gaps:
                continue
            est = lambda k: r.x0 + r.width * (k + 0.5) / len(t)  # noqa: E731
            k = min(gaps, key=lambda k: abs(est(k) - cx))
            if abs(est(k) - cx) >= 3 * x["size"]:
                continue
            i0 = allsp.index(x)
            allsp[i0:i0 + 1] = [dict(x, text=t[:k + 1], bbox=(r.x0, r.y0, max(r.x0, yr.x0 - 0.1), r.y1)),
                                dict(x, text=" " + t[k + 1:].lstrip(), bbox=(min(r.x1, yr.x1 + 0.1), r.y0, r.x1, r.y1))]
            done = False
            break
        if done:
            break
    sps = sorted(allsp, key=_sx0)
    out, last = [], None
    for sp in sps:
        r = pymupdf.Rect(sp["bbox"])
        if out and last is not None and r.x0 - last > 0.18 * sp["size"] \
                and not out[-1]["text"].endswith(" ") and not sp["text"].startswith(" "):
            sp = dict(sp, text=" " + sp["text"])
        out.append(sp)
        if sp["text"].strip():
            last = r.x1
    return out


def _absorb_math(blocks) -> list:
    """1.7.0: 문단 줄에 끼운 수식 조각을 그 줄에 되돌린다. 수식을 따로 찍는 PDF(TeX·Word 수식)는 'model size (N)'의 N,
    'L(X) = CX X−αX' 같은 조각이 문단과 다른 블록·줄로 나와, 번역할 때 문단만 다시 흘려 넣으면 수식이 빠지거나('모델 크기( )')
    따로 남은 수식 조각이 번역문과 겹쳤다(2026-12-10 영어 논문 4·7쪽).
    글 줄(4자 이상 낱말 둘 이상, 또는 한중일 글자 넷 이상) 바로 옆·안의 조각(수식 글꼴·기호이거나, 4자 이상 낱말이 없는 40자 이하
    조각)을 세로로 가장 가까운 글 줄에 x 순서로 넣는다 — 위·아래로 쌓인 첨자·분수 조각은 그 줄의 위·아래첨자가 된다. 조각을 넣으면
    줄이 넓어지므로 이어진 조각까지 되풀이한다. 표로 보이는 블록과 문단 밖 수식(가운데 놓인 식)은 건드리지 않는다."""
    def main(l):
        t = _ltext(l)
        return len(re.findall(r"[A-Za-z]{4,}", t)) + len(CJK.findall(t)) // 4 >= 1 and _math_ratio(l["spans"]) < 0.6

    def piece(l):  # 수식 조각 — 표의 숫자 칸·인용 번호처럼 기울임·수식 기호가 없는 조각은 넣지 않는다
        t = _ltext(l).strip()
        if not t:
            return False
        if _math_ratio(l["spans"]) >= 0.6:
            return True
        return len(t) <= 40 and not re.search(r"[A-Za-z]{4,}|[가-힣぀-ヿ一-鿿]", t) and (
            bool(_MATH_SYM.search(t)) or any(sp["text"].strip() and (sp.get("flags", 0) & 2 or re.search(r"ital|oblique", sp.get("font", ""), re.I))
                                             and re.search(r"[A-Za-z]", sp["text"]) for sp in l["spans"]))

    tab: set = set()
    mains = [l for b in blocks if id(b) not in tab for l in b["lines"] if _line_rot(l) == 0 and _ltext(l).strip() and main(l)]
    if not mains:
        return blocks
    mid = {id(l) for l in mains}
    for L in mains:
        L["_band"] = tuple(L["bbox"])
    pieces = [l for b in blocks if id(b) not in tab for l in b["lines"]
              if _line_rot(l) == 0 and id(l) not in mid and piece(l)]
    moved = set()
    for _ in range(8):
        changed = False
        for p_ in pieces:
            if id(p_) in moved:
                continue
            m = pymupdf.Rect(p_["bbox"])
            cy = (m.y0 + m.y1) / 2
            best = None
            for L in mains:
                r = pymupdf.Rect(L["bbox"])
                band = pymupdf.Rect(L["_band"])  # 세로 거리는 조각을 넣기 전 줄 자리로(넣은 첨자 때문에 줄이 위아래로 부푼 것 말고)
                sz = _dom(L)[0] or 9
                d = abs((band.y0 + band.y1) / 2 - cy)
                hx = max(0.0, r.x0 - m.x1, m.x0 - r.x1)
                if d > 0.9 * sz or hx > 1.5 * sz:
                    continue
                k = d + 0.5 * hx
                if best is None or k < best[0]:
                    best = (k, L)
            if best is None:
                continue
            L = best[1]
            out = _insert(L["spans"], p_["spans"], m)
            L["spans"] = out
            L["bbox"] = tuple(pymupdf.Rect(L["bbox"]) | m)
            moved.add(id(p_))
            changed = True
        if not changed:
            break
    if not moved:
        return blocks
    res = []
    for b in blocks:
        b["lines"] = [l for l in b["lines"] if id(l) not in moved]
        if b["lines"]:
            bb = pymupdf.Rect(b["lines"][0]["bbox"])
            for l in b["lines"][1:]:
                bb |= pymupdf.Rect(l["bbox"])
            b["bbox"] = tuple(bb)
            res.append(b)
    return res


_OPEN_P = set("“‘「『（《〈【〔([")


def _x0(l) -> float:
    """줄 시작(여는 따옴표·괄호를 단 밖으로 내민 중국어·일본어 조판은 반 글자 안쪽으로 친다)."""
    r = pymupdf.Rect(l["bbox"])
    t = _ltext(l).lstrip()
    return r.x0 + (0.5 * _dom(l)[0] if t[:1] in _OPEN_P else 0.0)


def _sx0(sp) -> float:
    """조각의 첫 글자 x(앞 빈칸을 뺀 시작 — 빈칸으로 시작하는 조각이 빈자리에 넣을 수식보다 앞에 정렬되지 않게)."""
    r = pymupdf.Rect(sp["bbox"])
    t = sp["text"]
    n = len(t) - len(t.lstrip())
    return r.x0 + (r.width * n / len(t) if t and n else 0.0)


def _sx1(l) -> float:
    """줄의 마지막 글자 끝 x(뒤 빈칸 제외)."""
    r = pymupdf.Rect(l["bbox"])
    sps = [z for z in l["spans"] if z["text"]]
    if not sps:
        return r.x1
    z = max(sps, key=lambda q: pymupdf.Rect(q["bbox"]).x1)
    t = z["text"]
    n = len(t) - len(t.rstrip())
    zr = pymupdf.Rect(z["bbox"])
    return zr.x1 - (zr.width * n / len(t) if t and n else 0.0)


def _gutter(items, a, c) -> bool:
    """a 끝과 c 시작 사이가 단 사이 여백인가 — 위아래(40pt 안)에 a와 같은 곳에서 끝나는 줄과 c와 같은 곳에서 시작하는 줄이 함께 있으면."""
    ax1, cx0 = a["r"].x1, c["r"].x0
    ends = starts = False
    for o in items:
        if o is a or o is c or abs(o["y"] - a["y"]) > 40 or abs(o["y"] - a["y"]) < 0.3 * a["s"]:
            continue
        if abs(o["r"].x1 - ax1) < 1.5:
            ends = True
        if abs(o["r"].x0 - cx0) < 1.5:
            starts = True
        if ends and starts:
            return True
    return False


def _rebuild_lines(blocks) -> list:
    """1.7.0: 같은 기준선에서 서로 다른 블록으로 갈린 조각을 한 줄로 잇는다 — 수식을 끼운 표 제목('Table 1 … Here, k̄b = … for MoBA
    and')이 낱말·수식 조각마다 다른 블록으로 나와 조각마다 번역·배치돼 뒤섞였다(2026-12-10 영어 논문 7쪽). 글끼리는 글자 0.6배
    안, 수식 조각이 끼면 1.1배 안의 틈만 잇는다(두 단 사이 여백은 보통 글자 1.2배 이상)."""
    items = []
    for bi, b in enumerate(blocks):
        for l in b["lines"]:
            if _line_rot(l) == 0 and _ltext(l).strip():
                cand = [z for z in l["spans"] if z["text"].strip() and not z.get("_math")] or [z for z in l["spans"] if z["text"].strip()]
                sp = max(cand, key=lambda z: (round(z["size"], 1), len(z["text"].strip())))
                items.append({"b": bi, "l": l, "y": sp["origin"][1], "s": sp["size"], "r": pymupdf.Rect(l["bbox"]),
                              "w": {bi: len(re.findall(r"[A-Za-z가-힣぀-ヿ一-鿿]", _ltext(l)))},
                              "m": _math_ratio(l["spans"]) >= 0.5 or (len(_ltext(l).strip()) <= 12 and not re.search(r"[A-Za-z]{4,}", _ltext(l)))})
    if len(items) < 2:
        return blocks
    items.sort(key=lambda it: (it["y"], it["r"].x0))
    gone = set()
    for i, a in enumerate(items):
        if id(a["l"]) in gone:
            continue
        while True:
            best = None
            for j in range(i + 1, len(items)):
                c = items[j]
                if c["y"] - a["y"] > 0.3 * a["s"]:
                    break
                if id(c["l"]) in gone or abs(c["y"] - a["y"]) > 0.3 * min(a["s"], c["s"]):
                    continue
                g = min(_sx0(z) for z in c["l"]["spans"] if z["text"].strip()) - _sx1(a["l"])
                thr = (1.1 if (a["m"] or c["m"]) else 0.8) * max(a["s"], c["s"])
                if not (a["m"] or c["m"]) and abs(a["s"] - c["s"]) > 0.6:
                    continue
                # 같은 기준선에서 겹치는 조각(첨자가 엇갈려 찍힌 'g1t, g2t, g3t')은 한 줄 — 기준선이 거의 같을 때만
                if g < -1.0 and not (abs(c["y"] - a["y"]) <= 0.15 * a["s"] and c["r"].x1 > a["r"].x1):
                    continue
                if g <= thr and not _gutter(items, a, c) and (best is None or g < best[0]):
                    best = (g, c)
            if best is None:
                break
            g, c = best
            a["l"]["spans"] = _insert(list(a["l"]["spans"]), [dict(z) for z in c["l"]["spans"]], c["r"], mark=False)
            a["r"] = a["r"] | c["r"]
            a["l"]["bbox"] = tuple(a["r"])
            a["m"] = a["m"] and c["m"]
            for k, v in c["w"].items():
                a["w"][k] = a["w"].get(k, 0) + v
            gone.add(id(c["l"]))
    if not gone:
        return blocks
    # 이은 줄은 글자를 가장 많이 낸 블록에 둔다(수식 조각 블록에 문단 줄이 딸려 가 문단에서 빠지지 않게)
    for a in items:
        if id(a["l"]) in gone or len(a["w"]) < 2:
            continue
        home = max(a["w"], key=a["w"].get)
        if home != a["b"] and a["w"][home] > 0:
            blocks[a["b"]]["lines"] = [l for l in blocks[a["b"]]["lines"] if l is not a["l"]]
            blocks[home]["lines"] = list(blocks[home]["lines"]) + [a["l"]]
    res = []
    for b in blocks:
        b["lines"] = [l for l in b["lines"] if id(l) not in gone]
        if b["lines"]:
            bb = pymupdf.Rect(b["lines"][0]["bbox"])
            for l in b["lines"][1:]:
                bb |= pymupdf.Rect(l["bbox"])
            b["bbox"] = tuple(bb)
            res.append(b)
    return res


def _lbox(l) -> pymupdf.Rect:
    """줄의 글자 자리(기준선 기준 — 넣은 첨자·수식 조각으로 부푼 상자 말고)."""
    r = pymupdf.Rect(l["bbox"])
    cand = [z for z in l["spans"] if z["text"].strip() and not z.get("_math")] or [z for z in l["spans"] if z["text"].strip()]
    if not cand:
        return r
    sp = max(cand, key=lambda z: (round(z["size"], 1), len(z["text"].strip())))
    y, sz = sp["origin"][1], sp["size"]
    return pymupdf.Rect(r.x0, y - 0.8 * sz, r.x1, y + 0.2 * sz)


# 줄 머리가 새 항목인 꼴: 대시 글머리('- '), 참고문헌 번호('[12] ')
# 1.7.3: '2. School of …'처럼 번호+점·괄호로 시작하는 줄(소속 목록·번호 목록)도 새 항목 — 앞 줄 '1. … China'와 한 문단으로
# 이어져 번역문에서 줄이 바뀌지 않았다(2026-12-10 영어 논문 1쪽 소속). 번호 뒤 대문자·한자·한글이 올 때만(본문 '3. 5'·연도 제외)
_REF_KEY = re.compile(r"^\[[^\[\]\d]{1,24}\s?\d{2}[a-z]?\]")  # 저자·연도 참고문헌 키('[遠藤07]'·'[Masterman 02]')
# 1.7.15: 여러 단 번호('1.1.1 事象…'·'2.2.3 …' — 표 칸 안 항목 목록)도 새 항목 — 한 칸의 항목 셋이 한 문단으로 이어져 번역문에서 줄이
# 바뀌지 않았다(2026-12-11 일본어 논문 표 2). 저자·연도 참고문헌 키는 본문 줄 머리 인용('[Hirashima 15]を利用')과 같은 꼴이라 _REF_KEY로 따로 본다
_NEW_ITEM = re.compile(r"^([-–*]\s|\[\d{1,3}\]\s|\d{1,2}[.)]\s+[A-Z가-힣\u3040-\u30ff\u4e00-\u9fff]"
                       r"|\d{1,2}(?:\.\d{1,2}){1,3}\.?\s+[A-Z가-힣\u3040-\u30ff\u4e00-\u9fff])")
# 항목 이름+쌍점('Employee ID: '·'关键词：') — 앞뒤 줄이 둘 다 이 꼴이면 서식 항목 목록(문장 속 'PaLM: …'은 뒤 줄만 해당)
_LABEL = re.compile(r"^([A-Z][A-Za-z0-9 /#&().'-]{0,28}:\s|[\u4e00-\u9fff\u3040-\u30ff]{1,6}[：:])")
# 문단이 아닌 줄: 세로줄(|)로 칸을 나눈 글자 표, 대시·등호를 늘어놓은 구분선
_NOT_PROSE = re.compile(r"(^|\s)\|\s|[-=_~]{8,}")


def _join_paras(blocks) -> list:
    """1.7.0: 줄마다 따로 블록으로 나온 문단을 다시 잇는다. TeX(dvipdfmx) 일본어 논문·중국 조판 프로그램 논문은 PyMuPDF가 줄 하나를
    블록 하나로 주어, 덩어리가 줄마다 갈렸다 — 번역도 줄 단위 조각으로 되고(문장이 줄 끝에서 끊긴 채 번역), 양쪽 맞춤 줄의 끝이
    같아 '오른쪽 맞춤'으로 잘못 읽혀 번역문이 오른쪽·가운데로 쏠렸다(2026-12-10 일본어·중국어 논문).
    잇는 조건: 같은 크기·굵기, 줄 사이가 글자 높이 0.95배 안이고 앞 줄 간격과 같음, 같은 단(왼쪽 끝이 같음 — 다음 줄이 들여 쓰면 새
    문단), 앞 줄이 단 오른쪽 끝까지 참(짧게 끝난 줄은 문단 끝), 다음 줄이 글머리 기호로 시작하지 않음, 두 줄 다 표처럼 벌어진 틈이 없음."""
    def lines(b):
        return sorted([l for l in b["lines"] if _ltext(l).strip()], key=lambda l: pymupdf.Rect(l["bbox"]).y0)

    # 단 오른쪽 끝: 같은 왼쪽 끝·같은 크기로 위아래 가까이 놓인 줄들의 가장 먼 오른쪽 끝(쪽 전체에서) — 한 줄짜리 블록끼리 비교하면
    # 서식 항목 줄('Name: …'·'Employee ID: …')도 앞 줄이 더 길면 '꽉 찬 줄'로 보여 이어 붙였다(2026-12-10 경비보고서 회귀 시험)
    allx = [(_x0(l), pymupdf.Rect(l["bbox"]).x1, _lbox(l).y0, _dom(l)[0]) for bk in blocks for l in bk["lines"]
            if _line_rot(l) == 0 and _ltext(l).strip()]

    def at_edge(la, lb, s) -> bool:
        """앞 줄 끝이 단의 '공통 오른쪽 끝'(같은 왼쪽 끝·같은 크기 줄 셋 이상이 끝나는 자리)에 닿았는가. 한 단 논문은 단 끝,
        두 단 논문은 왼쪽 단 끝·전체 폭 캡션 끝이 각각 공통 끝이 된다. 줄 끝 전각 쉼표(，)는 글자 상자가 반 칸 더 나가 0.75배까지 허용. 공통 끝이 없는 서식 항목 줄 목록은 잇지 않는다."""
        x, y, e = _x0(lb), _lbox(lb).y0, pymupdf.Rect(la["bbox"]).x1
        near = [q[1] for q in allx if -1.5 * s <= q[0] - x <= 3.5 * s and abs(q[3] - s) <= 0.6 and abs(q[2] - y) <= 40 * s]  # 들여 쓴 첫 줄 포함
        return any(v - 1.0 * s <= e <= v + 0.75 * s and sum(abs(w - v) <= 0.5 * s for w in near) >= 3 for v in near)

    out: list = []
    for b in blocks:
        bl = lines(b)
        if not bl or any(_line_rot(l) != 0 for l in bl):
            out.append(b)
            continue
        lb = bl[0]
        fb = _lbox(lb)
        sb, bb_ = _dom(lb)
        best = None
        for a in out:
            al = lines(a)
            if not al or any(_line_rot(l) != 0 for l in al):
                continue
            la = al[-1]
            fa = _lbox(la)
            sa, ba = _dom(la)
            if abs(sa - sb) > 0.6 or ba != bb_ or not sa:
                continue
            s = sa
            gap, pitch = fb.y0 - fa.y1, fb.y0 - fa.y0
            if not (-0.35 * s <= gap <= 0.95 * s and 0 < pitch <= 2.0 * s):
                continue
            if len(al) >= 2:
                p0 = fa.y0 - _lbox(al[-2]).y0
                if abs(pitch - p0) > 0.3 * s:
                    continue
                colx0 = min(_x0(l) for l in al[1:])
                # 1.7.2: 여는 괄호로 시작하는 줄은 조판 프로그램마다 괄호를 내미는 폭이 달라(반 글자로 친 _x0와 2~3pt 차이) 문단이
                # 괄호 줄에서 갈렸다(2026-12-10 중국어 논문 16쪽 '（score distillation…'·'（2024）') — 괄호 줄은 0.6글자까지 같은 단으로 본다
                tol = 0.6 * s if _ltext(lb).lstrip()[:1] in _OPEN_P else 1.0
                if abs(_x0(lb) - colx0) > tol:
                    continue
            elif not (-1.0 <= _x0(la) - _x0(lb) <= 3.5 * s):
                continue
            colx1 = max([pymupdf.Rect(l["bbox"]).x1 for l in al] + [fb.x1])
            if fa.x1 < colx1 - 1.0 * s or fa.width < 10 * s or not at_edge(la, lb, s):  # 짧은 줄끼리(표 항목 이름 목록)는 잇지 않는다
                continue
            if min(fa.x1, fb.x1) - max(fa.x0, fb.x0) < 0.5 * min(fa.width, fb.width):
                continue
            if _ltext(lb).strip()[:1] in _BULLETS or len(_split_line(la)) > 1 or len(_split_line(lb)) > 1:
                continue
            if _NEW_ITEM.match(_ltext(lb).strip()) or _NOT_PROSE.search(_ltext(la)) or _NOT_PROSE.search(_ltext(lb)) \
                    or (_LABEL.match(_ltext(la).strip()) and _LABEL.match(_ltext(lb).strip())):
                continue
            if best is None or gap < best[0]:
                best = (gap, a)
        if best is None:
            out.append(b)
            continue
        a = best[1]
        a["lines"] = list(a["lines"]) + list(b["lines"])
        a["bbox"] = tuple(pymupdf.Rect(a["bbox"]) | pymupdf.Rect(b["bbox"]))
    return out


_CAP_TAB = re.compile(r"^\s*(Table|TABLE|Tab\.|表)\s*[0-9０-９IVX]+", re.M)
_CAP_FIG = re.compile(r"^\s*(Fig\.|Figure|FIGURE|图|図|圖|그림)\s*[0-9０-９]+", re.M)


def page_features(data: bytes, segs: list[dict]) -> dict:
    """1.7.0: 표·그림·수식이 있어 보이는 쪽(추정). '표·그림이 있는 쪽만 번역' 같은 요청에서 쪽을 고를 때 쓴다.
    표: 표 제목 줄(Table N·表N)이 있고 가로세로 선이 3개 이상(booktabs 표는 3줄)이거나 표 칸 덩어리가 8개 이상(장 번호·제목 둘로 갈린 제목 칸 제외). 그림: 쪽 넓이 2% 넘는 그림, 그림 속 글
    덩어리, 또는 그림 제목 줄(Fig. N·图N·図N)이 있는 쪽. 수식: 수식 덩어리(kind math)가 있는 쪽."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    tab, fig, mth = set(), set(), set()
    cells: dict[int, int] = {}
    for sg in segs:
        if sg["kind"] == "table":
            cells[sg["page"]] = cells.get(sg["page"], 0) + 1
        elif sg["kind"] == "figure_text":
            fig.add(sg["page"])
        elif sg["kind"] == "math":
            mth.add(sg["page"])
    for i, pg in enumerate(doc):
        n = i + 1
        try:
            txt = pg.get_text()
            area = abs(pg.rect)
            if any(abs(pymupdf.Rect(im["bbox"]) & pg.rect) > 0.02 * area for im in pg.get_image_info()):
                fig.add(n)
            if _CAP_FIG.search(txt):
                fig.add(n)
            if _CAP_TAB.search(txt):
                lines = sum(1 for d in pg.get_drawings() for it in d["items"] if it[0] in ("l", "re"))
                if lines >= 3 or cells.get(n, 0) >= 8:
                    tab.add(n)
        except Exception:
            continue
    return {"tables": sorted(tab), "figures": sorted(fig), "math": sorted(mth),
            "note": "추정(표·그림 제목 줄, 그림, 선, 덩어리 종류) — 고른 쪽은 doc_segments(pages=…)로 내용을 보고 확인"}


def open_doc(data: bytes, name: str = "") -> pymupdf.Document:
    return pymupdf.open(stream=data, filetype="pdf")


ROT = {(1, 0): 0, (0, -1): 90, (-1, 0): 180, (0, 1): 270}


def _frame(r, rot) -> pymupdf.Rect:
    """글 방향을 가로쓰기로 돌린 좌표(읽는 방향 = x, 줄이 쌓이는 방향 = y)."""
    x0, y0, x1, y1 = r
    if rot == 90:
        return pymupdf.Rect(-y1, x0, -y0, x1)
    if rot == 270:
        return pymupdf.Rect(y0, -x1, y1, -x0)
    if rot == 180:
        return pymupdf.Rect(-x1, -y1, -x0, -y0)
    return pymupdf.Rect(x0, y0, x1, y1)


def _base_line(o, rot) -> float:
    x, y = o
    return {90: x, 270: -x, 180: -y}.get(rot, y)


def _line_rot(l) -> int:
    return ROT.get((round(l["dir"][0]), round(l["dir"][1])), 0)


# 1.7.15: TeX가 둥근 상자·사선을 글꼴 글자로 그린 조각(LCIRCLE·LINE 글꼴, 제어 문자 \x04·\x06·\x0c 등)은 글이 아니라 그림이다.
# 덩어리에 넣으면 번역문에 '�'로 찍히고, 지울 때 상자 모서리까지 지워졌다(2026-12-11 일본어 논문 1쪽 '速報論文' 둥근 상자·'Short Paper' 사선)
_ORN_FONT = re.compile(r"^(LCIRCLE|LCIRCLEW|LINE|LINEW)\d*$", re.I)
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _drop_ornaments(blocks) -> list:
    out = []
    for b in blocks:
        lines = []
        for l in b.get("lines", []):
            sps = [sp for sp in l["spans"] if not _ORN_FONT.match(str(sp.get("font", "")).split("+")[-1])
                   and not (sp["text"].strip() and not _CTRL.sub("", sp["text"]).strip())]
            for sp in sps:
                if _CTRL.search(sp["text"]):
                    sp["text"] = _CTRL.sub("", sp["text"])
            if not any(sp["text"].strip() for sp in sps):
                continue
            if len(sps) < len(l["spans"]):  # 뺀 조각이 있을 때만 줄 상자를 다시 잰다(그 밖에는 원래 상자 그대로)
                l = dict(l, spans=sps)
                bb = pymupdf.Rect()
                for sp in sps:
                    if sp["text"].strip():
                        bb |= pymupdf.Rect(sp["bbox"])
                l["bbox"] = tuple(bb)
            lines.append(l)
        if len(lines) == len(b.get("lines", [])) and all(a is c for a, c in zip(lines, b.get("lines", []))):
            out.append(b)
        elif lines:
            bb = pymupdf.Rect()
            for l in lines:
                bb |= pymupdf.Rect(l["bbox"])
            out.append(dict(b, lines=lines, bbox=tuple(bb)))
    return out


def _make_seg(lines, sid, pno, kind_hint, img_rects, bbox=None) -> dict | None:
    lines = [l for l in lines if any(s["text"].strip() for s in l["spans"])]
    if not lines:
        return None
    rot = Counter(_line_rot(l) for l in lines).most_common(1)[0][0]
    lines = sorted(lines, key=lambda l: (round(_frame(l["bbox"], rot).y0, 0), _frame(l["bbox"], rot).x0))
    spans = [s for l in lines for s in l["spans"] if s["text"].strip()]
    cnt = Counter()
    for sp in spans:
        cnt[_style(sp)] += len(sp["text"].strip())
    base = cnt.most_common(1)[0][0]
    size, color, bold, ital, _ = base
    # 1.8.9: 굵게·기울임은 모든 조각이 그럴 때만 기본(많은 쪽을 기본으로 하면 적은 쪽 보통 글자가 굵게·기울게 바뀜)
    bold = bold and all(_style(sp)[2] for sp in spans)
    ital = ital and all(_style(sp)[3] for sp in spans)
    base = (size, color, bold, ital) + tuple(base[4:])
    colors: dict[str, str] = {}
    ckey: dict[int, str] = {}
    fb = pymupdf.Rect()
    for l in lines:
        fb |= _frame(l["bbox"], rot)
    out, prev, steps = [], None, []
    first = ""  # 지금 문단 첫 줄의 글(번호 목록인지 보려고)
    # 1.7.15: 내어쓰기 참고문헌 — 키('[遠藤07]'·'[Masterman 02]')로 시작하는 줄의 왼쪽 끝에서 시작하는 줄이 모두 키 줄이고, 다른 줄은 그보다
    # 들여 쓴 꼴이면 키 줄마다 새 항목(본문 줄 머리 인용 '[Hirashima 15]を利用'은 같은 왼쪽 끝에 키 아닌 줄이 있어 해당 없음)
    ref_x = None
    _lx = [(_frame(l["bbox"], rot).x0, "".join(sp["text"] for sp in l["spans"]).lstrip()) for l in lines]
    _kx = [x for x, t in _lx if _REF_KEY.match(t)]
    if _kx and rot == 0:
        kx = min(_kx)
        at = [t for x, t in _lx if abs(x - kx) <= 1.0]
        if all(_REF_KEY.match(t) for t in at) and any(x > kx + 0.3 * size for x, _ in _lx):
            ref_x = kx
    for l in lines:
        lsp = [sp for sp in l["spans"] if sp["text"]]
        lb = _frame(l["bbox"], rot)
        ltxt = "".join(sp["text"] for sp in lsp).lstrip()
        if prev is None:
            first = ltxt
            prev_txt = ""
        if prev is not None:
            if abs(lb.y0 - prev.y0) < 0.3 * size:  # 같은 줄에 이어진 조각
                out.append(" ")
            else:
                steps.append(lb.y0 - prev.y0)
                gap = lb.y0 - prev.y1
                indent = lb.x0 - fb.x0
                new_para = gap > 0.9 * size or (indent > 0.8 * size and prev.x1 < fb.x1 - 2 * size)
                # 1.7.3: 번호 목록('1. …'·'[3] …')의 다음 번호 줄은 한 블록 안에 있어도 새 줄로(영어 논문 1쪽 소속 '1. … China'·'2. School …')
                if not new_para and _NEW_ITEM.match(ltxt) and _NEW_ITEM.match(first):
                    new_para = True
                # 1.7.15: 내어쓰기 참고문헌('[遠藤07] …' 다음 줄은 들여 씀) — 키 줄이 앞 줄보다 왼쪽에서 시작하거나 앞 줄도 키 줄이면 새 항목.
                # 덩어리가 항목 중간('Changing the paradigm, …')에서 시작하면 첫 줄 조건으로는 잡히지 않았다
                if not new_para and ref_x is not None and abs(lb.x0 - ref_x) <= 1.0 and _REF_KEY.match(ltxt):
                    new_para = True
                last = plain(out[-1]) if out else ""
                if new_para:
                    out.append("\n")
                    first = ltxt
                elif last.endswith("-") and lsp[0]["text"][:1].islower():
                    out[-1] = re.sub(r"-((?:</?\w+>)*)$", r"\1", out[-1])  # 줄 끝 하이픈(뒤에 닫는 태그가 있어도)
                elif last.endswith("-") and lsp[0]["text"][:1].isalnum():
                    pass  # 1.3.4: 'CDR-\nSB'·'peptidase-\n4'처럼 하이픈이 낱말의 일부면 띄우지 않고 붙인다(전에는 'CDR- SB'로 넘어가 번역문에 그대로 남음)
                elif last and not last.endswith(" ") and not (CJK.search(last[-1:]) and CJK.search(lsp[0]["text"][:1])):
                    out.append(" ")
        cand = [z for z in lsp if z["text"].strip() and not z.get("_math")] or lsp
        base_y = _base_line(max(cand, key=lambda z: (round(z["size"], 1), len(z["text"].strip())))["origin"], rot)
        for sp in lsp:
            st = _style(sp)
            sub = False
            if not st[4] and sp["size"] < 0.8 * size and _base_line(sp["origin"], rot) < base_y - 0.12 * size:
                st = st[:4] + (True,)
            elif not st[4] and sp["size"] < 0.85 * size and _base_line(sp["origin"], rot) > base_y + 0.08 * size:
                sub = True  # 1.7.0: 아래첨자(수식 D_q·C_X) — 전에는 표시하지 않아 'Dq'처럼 본문 글자로 붙었다
            txt = esc(sp["text"])
            if not sp["text"].strip():
                out.append(txt)
                continue
            wraps = []
            if st[4] and not base[4]:
                wraps.append("sup")
            elif sub:
                wraps.append("sub")
            if st[2] and not bold:
                wraps.append("b")
            if st[3] and not ital:
                wraps.append("i")
            if st[1] != color:
                if st[1] not in ckey:
                    ckey[st[1]] = f"c{len(ckey) + 1}"
                    colors[ckey[st[1]]] = _hex(st[1])
                wraps.append(ckey[st[1]])
            for w in wraps:
                txt = f"<{w}>{txt}</{w}>"
            out.append(txt)
        if prev is None or abs(lb.y0 - prev.y0) >= 0.3 * size:
            prev_txt = ltxt
        prev = lb if prev is None or abs(lb.y0 - prev.y0) >= 0.3 * size else prev | lb
    text = re.sub(r"</(\w+)>(\s*)<\1>", r"\2", "".join(out))  # 같은 서식이 이어진 조각을 합친다
    text = re.sub(r"[ \t]+\n", "\n", re.sub(r" {2,}", " ", text)).strip()
    if _ACC_RE.search(text):
        text = unicodedata.normalize("NFC", _ACC_RE.sub(lambda m: m.group(2) + _ACC[m.group(1)], text))
    bb = pymupdf.Rect(bbox) if bbox else pymupdf.Rect()
    if not bbox:
        for l in lines:
            bb |= pymupdf.Rect(l["bbox"])
    pt = plain(text)
    lh = None
    if steps:
        gs = sorted(steps)
        lh = round(gs[len(gs) // 2] / max(size, 1), 2)
    kind = kind_hint
    if kind == "body" and any(r.contains(bb) for r in img_rects):
        kind = "figure_text"
    align, indent = "left", 0.0
    fl = []
    for l in lines:  # 같은 줄에 이어진 조각은 한 줄로
        f = _frame(l["bbox"], rot)
        if fl and abs(f.y0 - fl[-1].y0) < 0.3 * size:
            fl[-1] = fl[-1] | f
        else:
            fl.append(f)
    if len(fl) >= 2:
        xs0, xs1 = [r.x0 for r in fl], [r.x1 for r in fl]
        cx = [(a + c) / 2 for a, c in zip(xs0, xs1)]
        rest0 = xs0[1:]
        # 1.7.0: 첫 줄 들여쓰기만 다른 양쪽 맞춤 문단(줄 끝이 같음)을 '오른쪽 맞춤'으로 읽어 번역문이 오른쪽·가운데로 쏠렸다
        # (2026-12-10 세 논문). 오른쪽 맞춤은 첫 줄을 뺀 줄들의 시작이 들쭉날쭉할 때만(두 줄이면 둘째 줄이 더 오른쪽에서 시작할 때)
        ragged = (max(rest0) - min(rest0) > 3) if len(rest0) >= 2 else (xs0[1] > xs0[0] + 3)
        if max(xs0) - min(xs0) > 3 and max(cx) - min(cx) < 2:
            align = "center"
        elif max(xs1) - min(xs1) < 1.5 and ragged:
            align = "right"
        else:
            # 양쪽 맞춤: 마지막 줄을 뺀 줄의 끝이 같고(1.5pt 안) 시작도 같음(첫 줄 들여쓰기는 따로) — 번역문도 양쪽 맞춤·들여쓰기로
            full = fl[:-1]
            w = max(r.width for r in fl)
            tol = 0.6 * size if len(CJK.findall(pt)) > 0.3 * max(1, len(pt)) else 1.5  # 중국어·일본어 줄 끝 문장부호 내밀기
            if (len(full) >= 2 or (len(full) == 1 and fl[0].width >= 0.85 * w and fl[0].width >= 12 * size)) \
                    and max(r.x1 for r in full) - min(r.x1 for r in full) < tol \
                    and (max(rest0) - min(rest0) < tol) and all(r.width >= 0.8 * w for r in full):
                align = "justify"
            if align == "justify" and text.count("\n") >= len(fl) - 1:  # 1.7.3: 줄마다 새 항목인 번호 목록은 양쪽 맞춤이 아니다
                align = "left"
            if xs0[0] - min(rest0) > 0.5 * size and xs0[0] - min(rest0) < 4 * size and max(rest0) - min(rest0) < 1.5:
                indent = round(xs0[0] - min(rest0), 1)
    # 1.7.0: 수식 덩어리(수식 글꼴·기호가 절반 넘고, 수식 아닌 조각에 낱말이 없음)는 번역 대상에서 빼고 원래 그대로 둔다 —
    # 수식 조각을 '번역'해 넣으면 본고딕 글자로 다시 찍혀 분수·첨자가 무너지고 원래 식과 겹쳤다(2026-12-10 영어 논문 표 1)
    mr = _math_ratio(spans)
    words = sum(len(re.findall(r"[A-Za-z]{4,}|[가-힣぀-ヿ一-鿿]", sp["text"])) for sp in spans if not _mathy(sp))
    is_math = mr >= 0.5 and words == 0
    if not is_math and not CJK.search(pt) and _MATH_SYM.search(pt):
        # 식 칸('HEADi = Attn(XWQ i, XWK i, XWV i)', 'AttnSDPA = ∑ softmax(…)'): 기호가 있고 긴 낱말이 글자의 35% 미만
        nosub = plain(re.sub(r"<(sup|sub)>.*?</\1>", " ", text))  # 첨자 글자는 낱말에서 뺀다('HEADi'·'XWiQ')
        # 낱말: 앞뒤가 다른 로마자와 붙지 않은 '소문자 4자 이상(첫 글자만 대문자 허용)' — 'WqxiR'·'AttnMoBA' 같은 기호 묶음은 제외
        lw = [w for w in re.findall(r"(?<![A-Za-z])[A-Z]?[a-z]{3,}(?![A-Za-z])", nosub) if len(w) >= 4 and w.lower() not in _MATH_WORDS]
        is_math = sum(len(w) for w in lw) < 0.35 * max(1, len(re.sub(r"\s", "", pt))) and len(lw) <= 3
    if is_math and kind == "body":
        kind = "math"
    return {
        "id": sid, "page": pno + 1, "kind": kind, "rot": rot,
        "translate": bool(LETTER.search(pt)) and not ONLY_REF.match(pt) and not is_math,
        "nlines": len(fl), "indent": indent,
        "bbox": [round(v, 2) for v in bb], "size": size, "color": _hex(color), "bold": bold, "italic": ital,
        "lh": lh, "align": align, "colors": colors, "text": text, "chars": len(pt),
        "_lb": [list(l["bbox"]) for l in lines] if rot == 0 else [],
        **({"base": round(max(lines[0]["spans"], key=lambda z: z["size"])["origin"][1] - bb.y0, 2)} if rot == 0 else {}),
    }


def _drawings(page) -> dict:
    """1.6.6: 쪽의 그림 선·도형을 한 번에 모은다 — 가는 가로선(밑줄·취소선 후보), 세로선·상자 변, 범례 표시(작은 채운 네모),
    글을 담는 닫힌 도형(원·둥근 상자·네모)."""
    out = {"thin": [], "vert": [], "marks": [], "shapes": []}
    try:
        drs = page.get_drawings()
    except Exception:  # noqa: BLE001
        return out
    thin, vert = out["thin"], out["vert"]
    pw = page.rect.width
    for dr in drs:
        items = dr.get("items", [])
        kinds = {it[0] for it in items}
        r0 = pymupdf.Rect(dr["rect"])
        w = dr.get("width") or 0
        if dr.get("fill") is not None and dr.get("type") in ("f", "fs"):
            if "c" not in kinds and 2 <= r0.width <= 12 and 2 <= r0.height <= 12 and 0.6 <= r0.width / max(r0.height, 0.1) <= 1.6:
                out["marks"].append(r0)
            if r0.width >= 6 and r0.height >= 6 and r0.width < 0.5 * pw and ("c" in kinds or kinds <= {"re", "qu", "l"}):
                out["shapes"].append((r0, "c" in kinds))
        if dr.get("type") == "s" and len(items) >= 3:  # 테두리 상자·꺾인 선(설명 상자, 차트 괄호 화살표)의 한 변은 밑줄이 아니다
            for it in items:
                if it[0] == "l":
                    vert.append(pymupdf.Rect(it[1], it[2]).normalize() + (-1.5, -1.5, 1.5, 1.5))
                elif it[0] == "re":
                    vert.append(pymupdf.Rect(it[1]) + (-1.5, -1.5, 1.5, 1.5))
            continue
        hw = max(0.3, w / 2)  # 선 굵기만큼 위아래로(지울 때 선 전체를 덮도록 — 굵기 2pt 밑줄이 남았다, Uber 머리글)
        for it in items:
            if it[0] == "re":
                r = pymupdf.Rect(it[1])
            elif it[0] == "l" and abs(it[1].y - it[2].y) < 0.5:
                r = pymupdf.Rect(min(it[1].x, it[2].x), it[1].y - hw, max(it[1].x, it[2].x), it[1].y + hw)
            elif it[0] == "l" and abs(it[1].x - it[2].x) < 0.5:
                vert.append(pymupdf.Rect(it[1], it[2]).normalize() + (-1.5, -1.5, 1.5, 1.5))
                continue
            else:
                continue
            if r.height <= max(1.6, 2 * hw + 0.2) and r.width >= 6:
                thin.append(r)
            elif r.width <= 1.6 and r.height >= 3:
                vert.append(r + (-1.5, -1.5, 1.5, 1.5))
    out["thin"] = [r for r in thin if not any(v.contains(pymupdf.Point(r.x0, (r.y0 + r.y1) / 2)) or v.contains(pymupdf.Point(r.x1, (r.y0 + r.y1) / 2))
                                              for v in vert if v.height > 4 or v.width > 4)]
    return out


def _decorations(dw, segs):
    """1.6.5: 밑줄·취소선(글 아래·가운데를 지나는 가는 선)을 덩어리에 '꾸밈'으로 적는다 — 선은 그림으로 남아 있어 번역문 길이·줄 수가
    바뀌면 엉뚱한 자리에 가로줄이 남았다(2026-12-09 매매계약서 머리 '초안' 문구의 붉은 취소선). 만들 때 선을 지우고 글자 꾸밈으로 다시 그린다."""
    thin = dw["thin"]
    if not thin:
        return
    for sg in segs:
        lbs = [pymupdf.Rect(b) for b in sg.get("_lb") or []]
        if not lbs or sg.get("ocr"):
            continue
        tot = sum(b.width for b in lbs)
        hit = {"line-through": 0.0, "underline": 0.0}
        rects = []
        for r in thin:
            cy = (r.y0 + r.y1) / 2
            for b in lbs:
                if b.y0 <= cy <= b.y1 + 1.5 and r.x0 >= b.x0 - 1 and r.x1 <= b.x1 + 3:
                    rel = (cy - b.y0) / max(b.height, 1)
                    if rel < 0.2:  # 1.7.15: 줄 윗변에 닿은 선은 상자 윗변(취소선 아님 — '速報論文' 둥근 상자 위아래 변을 취소선으로 다시 그림)
                        break
                    if rel >= 0.72 and any(abs(t.x0 - r.x0) < 1.5 and abs(t.x1 - r.x1) < 1.5 and 0 < r.y0 - t.y0 <= 1.6 * max(b.height, 1)
                                           for t in thin if t is not r):
                        break  # 같은 폭의 윗변이 짝으로 있으면 상자 아랫변(밑줄 아님)
                    hit["line-through" if rel < 0.72 else "underline"] += r.width
                    rects.append(r)
                    break
        k = max(hit, key=hit.get)
        if hit[k] >= 0.6 * tot:
            sg["deco"] = k
            sg["deco_rects"] = [[round(v, 2) for v in r] for r in rects]


def _in_shapes(dw, segs):
    """1.6.6: 원·상자 같은 도형 한가운데에 놓인 한 줄 글은 번역문도 도형 가운데에 둔다 — 줄 시작점에서 왼쪽 맞춤으로 넣어 짧은 한글이
    도형 왼쪽에 쏠렸다(2026-12-09 Uber 원형 항목, OECD 거품 차트 이름표). 자리는 그 줄 높이에서 도형의 폭(원은 그 높이의 현)."""
    shapes = dw["shapes"]
    if not shapes:
        return
    for sg in segs:
        if sg.get("ocr") or sg.get("rot", 0) or sg.get("lh") is not None:
            continue
        b = pymupdf.Rect(sg["bbox"])
        cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        best = None
        for r, curved in shapes:
            if not (r.x0 - 1 <= cx <= r.x1 + 1 and r.y0 <= cy <= r.y1):
                continue
            if sg.get("region") and not curved:  # 표 칸 네모는 표 규칙에 맡긴다
                continue
            round_ = curved and 0.8 <= r.width / max(r.height, 0.1) <= 1.25  # 원(거품·원형 항목): 이름표가 조금 비껴 있어도 가운데로
            if abs((r.x0 + r.x1) / 2 - cx) > max(2.0, (0.25 if round_ else 0.08) * r.width) or r.width < 0.5 * b.width \
                    or r.height < 0.8 * b.height:
                continue
            if r.width > 8 * max(b.width, 1) or r.height > 12 * b.height:
                continue
            if best is None or r.get_area() < best[0].get_area():
                best = (r, curved)
        if best is None:
            continue
        r, curved = best
        half = r.width / 2
        if curved:  # 원·타원: 글 줄 가운데 높이에서의 현
            k = (cy - (r.y0 + r.y1) / 2) / max(r.height / 2, 1)
            half = half * max(0.0, 1 - k * k) ** 0.5
        half = max(0.9 * half, 0.75 * b.width)  # 원보다 긴 이름표(원문도 원 밖으로 나옴)는 원문 폭의 1.5배까지
        sg["align"] = "center"
        sg["shape"] = [round((r.x0 + r.x1) / 2 - half, 2), round((r.x0 + r.x1) / 2 + half, 2)]


def _cap_center(img_rects, segs) -> None:
    """1.7.3: 그림 바로 아래 한 줄 그림 제목(Fig. N·图N·그림 N)이 그림과 가운데가 같으면 가운데 맞춤으로 — 단 폭을 꽉 채운 제목은
    줄이 하나라 정렬을 알 수 없어 왼쪽으로 넣었고, 번역문이 짧아지면 그림 아래 왼쪽에 치우쳤다(2026-12-10 영어 논문 그림 6)."""
    for sg in segs:
        if sg.get("rot", 0) or sg.get("lh") is not None or sg["align"] != "left" or not _CAP_FIG.match(plain(sg["text"])):
            continue
        b = pymupdf.Rect(sg["bbox"])
        for r in img_rects:
            if 0 <= b.y0 - r.y1 <= 3 * sg["size"] and abs((b.x0 + b.x1) - (r.x0 + r.x1)) / 2 < 0.06 * r.width:
                sg["align"] = "center"
                break


def _col_align(segs):
    """1.6.5: 한 줄짜리 칸은 줄이 하나라 정렬을 알 수 없어 늘 왼쪽으로 넣었다 — 오른쪽 맞춤 항목 이름('Never married'·'Married')
    번역이 들쭉날쭉하고, 가운데 맞춤 머리칸('September 30,' / '2023')이 오른쪽으로 밀렸다(2026-12-09 임상 논문 표 1, Apple 손익계산서).
    1.6.6: 표 칸만이 아니라 모든 한 줄 덩어리, 돌린 글(차트 가로축 이름표)까지 글 방향 좌표로 본다 — 오른쪽 맞춤 머리칸
    'Adjusted / Comparable / Value', 가운데 맞춤 표 머리 세 줄(합의서), 축에 끝을 맞춘 세로 이름표(제조업 보고서)가 왼쪽으로 들어갔다.
    · 오른쪽: 끝이 같은(1pt 안) 덩어리 셋 이상이 위아래로 이어지고(가로 글은 줄 간격 2.5배, 돌린 글은 4배 안) 시작이 다르며,
      가로 글은 가장 짧은 것이 가장 긴 것의 75% 미만(문단을 줄마다 나눈 양쪽 맞춤 줄 제외). 돌린 글은 그 바로 다음 줄도 오른쪽.
    · 가운데: 바로 위아래로 붙은(0.8배 안) 덩어리끼리 가운데가 같고(1.5pt 안) 폭이 다른 묶음 — 셋 이상, 또는 둘이고 둘 다 20자 이하."""
    groups: dict = {}
    for s in segs:
        if s.get("ocr") or s.get("kind") == "figure_text":
            continue
        groups.setdefault((s["page"], s.get("rot", 0)), []).append(s)
    for (_, rot), g in groups.items():
        fb = {id(s): _frame(s["bbox"], rot) for s in g}
        one = [s for s in g if s.get("lh") is None and s["align"] == "left"]
        lim = 2.5 if rot == 0 else 4.0
        for s in one:
            f = fb[id(s)]
            col = sorted((o for o in g if o.get("lh") is None and abs(fb[id(o)].x1 - f.x1) < 1.0), key=lambda o: fb[id(o)].y0)
            chain, cur = [], []  # 위아래로 이어진 칸끼리만 한 열로 본다 — 멀리 떨어진 우연한 끝 맞춤 제외
            for o in col:
                if cur and fb[id(o)].y0 - fb[id(cur[-1])].y1 > lim * s["size"]:
                    chain.append(cur)
                    cur = []
                cur.append(o)
            chain.append(cur)
            mine = next(c for c in chain if s in c)
            ws = [fb[id(o)].width for o in mine]
            if len(mine) >= 3 and max(fb[id(o)].x0 for o in mine) - min(fb[id(o)].x0 for o in mine) > 3 \
                    and (rot != 0 or min(ws) < 0.75 * max(ws)):
                s["_r"] = True
        for s in one:
            if s.pop("_r", False):
                s["align"] = "right"
        if rot != 0:  # 돌린 이름표의 둘째 줄: 바로 앞 줄이 오른쪽 맞춤이면 같이 끝을 맞춘다(축 쪽으로)
            for s in one:
                if s["align"] != "left":
                    continue
                f = fb[id(s)]
                for o in g:
                    if o is s or o["align"] != "right" or o.get("lh") is not None:
                        continue
                    of = fb[id(o)]
                    if -1 <= f.y0 - of.y1 <= 0.8 * s["size"] and f.x0 >= of.x0 - 1 and f.x1 <= of.x1 + 1:
                        s["align"] = "right"
                        break
        # 가운데 묶음: 바로 아래 덩어리(가로로 겹침)와 가운데가 같으면 한 묶음(같은 높이의 다른 열 덩어리가 끼어도 열별로)
        par = {id(o): id(o) for o in g}

        def root(k):
            while par[k] != k:
                par[k] = par[par[k]]
                k = par[k]
            return k
        for o in g:
            f = fb[id(o)]
            for q in g:
                if q is o:
                    continue
                qf = fb[id(q)]
                gap = qf.y0 - f.y1
                # 1.7.3: 표 칸끼리는 행 사이(칸 안 여백)가 넓어 글자 1.8배까지 — 0.8배로는 행 간격 17pt·글자 9pt 표(영어 논문 표 3)의
                # 가운데 맞춤 칸이 묶이지 않아 왼쪽 맞춤으로 들어갔다
                lim2 = 1.8 if o.get("kind") == "table" and q.get("kind") == "table" else 0.8
                if -0.4 * q["size"] <= gap < lim2 * q["size"] and qf.y0 > f.y0 and min(qf.x1, f.x1) - max(qf.x0, f.x0) > 0 \
                        and abs((qf.x0 + qf.x1) - (f.x0 + f.x1)) / 2 < max(1.5, 0.15 * q["size"]):  # 큰 글은 줄 끝 빈칸만큼 비껴 있음
                    par[root(id(q))] = root(id(o))
        comp: dict = {}
        for o in g:
            comp.setdefault(root(id(o)), []).append(o)
        for run in comp.values():
            ws = [fb[id(o)].width for o in run]
            if len(run) < 2 or max(ws) - min(ws) <= 3:
                continue
            if len(run) == 2 and max(o["chars"] for o in run) > 20:
                # 긴 줄 둘: 시작·끝이 모두 크게 다를 때만(손익계산서 'Selling, general …'/'Total operating expenses'는 가운데가
                # 우연히 같았지만 들여쓰기 차이 18pt — 글자 2배, 폭의 13%)
                fa, fb2 = fb[id(run[0])], fb[id(run[1])]
                if min(abs(fa.x0 - fb2.x0), abs(fa.x1 - fb2.x1)) <= max(2.5 * run[0]["size"], 0.15 * max(ws)):
                    continue
            for o in run:
                if o.get("lh") is None and o["align"] == "left":
                    o["align"] = "center"


def _table_like(b, page_rect=None) -> bool:
    """한 블록에 읽는 방향 범위가 서로 겹치지 않는 줄이 섞여 있으면(표의 여러 칸이 한 블록으로 묶임) 표로 본다."""
    ls = [l for l in b["lines"] if any(sp["text"].strip() for sp in l["spans"])]
    if len(ls) < 2:
        return False
    if page_rect is not None:  # 쪽 위·아래 여백의 머리말·꼬리말('저자 … DOI', '학술지 … 쪽 … 주소')은 표가 아니다
        bb = pymupdf.Rect(b["bbox"])
        cy = (bb.y0 + bb.y1) / 2
        if cy < page_rect.y0 + 0.07 * page_rect.height or cy > page_rect.y1 - 0.07 * page_rect.height:
            if bb.height < 0.05 * page_rect.height:
                return False
    fr = [(_frame(l["bbox"], _line_rot(l)), max(sp["size"] for sp in l["spans"])) for l in ls]
    # 1.6.3: 문단 블록 안의 양쪽 맞춤 줄 — 낱말 사이가 크게 벌어진 줄을 PyMuPDF가 낱말마다 다른 줄로 주면, 그 줄 하나 때문에
    # 문단 전체가 표가 되어 낱말마다 덩어리로 갈렸다(2026-12-09 논문 2쪽 'effects are mediated through anti-' — 번역문이 겹치고
    # 낱말 조각이 따로 남음). 행 대부분이 블록 폭을 채운 한 줄이면 문단으로 본다(표의 행은 칸으로 나뉘어 블록 폭을 한 줄이 채우지 않음).
    bx0, bx1 = min(f.x0 for f, _ in fr), max(f.x1 for f, _ in fr)
    bw = bx1 - bx0
    rows: list[list[int]] = []
    for i, (f, s) in enumerate(fr):
        cy = (f.y0 + f.y1) / 2
        for r in rows:
            g = fr[r[0]][0]
            if abs((g.y0 + g.y1) / 2 - cy) < 0.5 * s:
                r.append(i)
                break
        else:
            rows.append([i])
    full = sum(1 for r in rows if len(r) == 1 and fr[r[0]][0].width >= 0.9 * bw)
    if bw > 0 and full >= 3 and full >= 0.6 * len(rows):
        return False
    # 1.7.0: 낱말 사이만 벌어진 양쪽 맞춤 줄(틈이 모두 글자 1.2배 안이고 조각 대부분이 낱말)은 표가 아니다 — 한두 줄짜리 블록이면
    # 위 규칙(3줄 이상)에 걸리지 않아 표 칸으로 낱말마다 갈렸다(2026-12-10 영어 논문 7쪽 'dependent scaling and modified …')
    txt = ["".join(sp["text"] for sp in l["spans"]).strip() for l in ls]
    gaps_ok = True
    for r in rows:
        xs = sorted(r, key=lambda k: fr[k][0].x0)
        for a_, b_ in zip(xs, xs[1:]):
            if fr[b_][0].x0 - fr[a_][0].x1 > 1.2 * fr[a_][1]:
                gaps_ok = False
    if gaps_ok and sum(1 for t in txt if re.search(r"[A-Za-z]{2,}|[가-힣぀-ヿ一-鿿]", t)) >= 0.7 * len(txt):
        return False
    for i in range(len(fr)):
        for j in range(i + 1, len(fr)):
            a, sa = fr[i]
            c, _ = fr[j]
            if c.x0 - a.x1 > 0.8 * sa or a.x0 - c.x1 > 0.8 * sa:
                return True
    return False


def _center_in(l, r) -> bool:
    b = pymupdf.Rect(l["bbox"])
    return r.contains(pymupdf.Point((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2))


def _split_line(l) -> list[dict]:
    """한 줄 안에서 글자 사이가 크게 벌어진 곳(표의 옆 칸)을 나눈다."""
    rot = _line_rot(l)
    groups, cur, last = [], [], None
    for sp in l["spans"]:
        f = _frame(sp["bbox"], rot)
        if cur and sp["text"].strip() and last is not None and f.x0 - last > 1.5 * sp["size"]:
            groups.append(cur)
            cur = []
        cur.append(sp)
        if sp["text"].strip():
            last = f.x1
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        bb = pymupdf.Rect()
        for sp in g:
            bb |= pymupdf.Rect(sp["bbox"])
        out.append({"bbox": tuple(bb), "dir": l["dir"], "spans": g})
    return out


_BULLETS = set("•◦▪▫■□●○‣⁃∙·")
_JOIN = {"and", "or", "of", "the", "a", "an", "for", "to", "in", "on", "by", "with", "from", "&", "&amp;", "-", "–"}


def _row_items(lines, others=None, marks=None) -> list[list[dict]]:
    """1.6.5: 한 덩어리의 줄을 '이어지는 문단'과 '따로 놓인 항목'으로 가른다. 따로 놓인 항목(머리칸 아래 값, 항목 이름 목록,
    서식의 칸 이름, 주소 줄)을 한 덩어리로 두면 번역문이 한 문단으로 다시 흘러 원래 줄 자리와 어긋나고 이웃 글과 겹쳤다
    (2026-12-09 공개 예제 20개 — 청구서 머리칸, 임상 표 1의 항목 이름, 보험 증명서 칸 이름, 손익계산서 'Net sales:/Products').
    줄을 나누는 경우: ① 줄 사이가 글자 높이의 0.9배 넘게 벌어짐 ② 두 줄의 굵기·크기가 다름(한 줄 전체가 한 모양일 때)
    ③ 다음 줄의 첫 낱말이 앞 줄 끝에 넉넉히 들어갈 자리가 있었음(가장 긴 줄의 92% 안 — 문단이면 앞 줄로 올라갔을 것, 들쭉날쭉한
    좁은 단을 잘못 자르지 않게 여유를 둠) ④ 다음 줄이 소문자로 시작하지 않고 같은 높이에 옆 칸의 짧은 글(30자 이하)이 있으며,
    앞 줄도 옆 칸 글이 있고 칸 폭을 다 채우지 않았거나(항목 목록) 앞 줄은 옆 칸 글이 없고 짧음(소제목 아래 항목 — 'Net sales:/Products')
    ⑤ 두 줄 모두 세 낱말 이하이고 다음 줄이 대문자·숫자·괄호로 시작하며 앞 줄이 접속어(and·of·the 등)로 끝나지 않음(칸 이름 목록).
    ⑥ 글머리 기호로 시작하는 줄 ⑦ 앞 줄이 쌍점(:)으로 끝나는 소제목 ⑧ 옆 칸 글이 붙은 행 다음의, 쌍점으로 끝나고 옆 칸 글이 없는 줄(행 다음 소제목).
    줄 끝 하이픈으로 나뉜 낱말은 나누지 않는다."""
    ls = [l for l in lines if any(sp["text"].strip() for sp in l["spans"])]
    if len(ls) < 2:
        return [ls] if ls else []
    rot = Counter(_line_rot(l) for l in ls).most_common(1)[0][0]
    ls.sort(key=lambda l: (round(_frame(l["bbox"], rot).y0), _frame(l["bbox"], rot).x0))
    rows: list[list] = []  # [줄들, 테두리, 크기]
    for l in ls:
        f = _frame(l["bbox"], rot)
        sz = max(sp["size"] for sp in l["spans"])
        if rows and abs(f.y0 - rows[-1][1].y0) < 0.3 * sz:
            rows[-1][0].append(l)
            rows[-1][1] |= f
            rows[-1][2] = max(rows[-1][2], sz)
        else:
            rows.append([[l], pymupdf.Rect(f), sz])
    if len(rows) < 2:
        return [ls]
    W = max(r[1].width for r in rows)
    own = {id(l) for l in ls}
    oth = [(_frame(o["bbox"], rot), "".join(sp["text"] for sp in o["spans"]).strip()) for o in (others or [])
           if id(o) not in own and _line_rot(o) == rot and any(sp["text"].strip() for sp in o["spans"])]

    def style(row):
        c = Counter()
        for l in row[0]:
            for sp in l["spans"]:
                if sp["text"].strip():
                    c[(bool(sp["flags"] & 16) or "bold" in sp["font"].lower(), round(sp["size"] * 2) / 2)] += len(sp["text"].strip())
        if not c:
            return None
        k, n = c.most_common(1)[0]
        return k if n >= 0.9 * sum(c.values()) else None

    def mate(row):
        f, sz = row[1], row[2]
        cy = (f.y0 + f.y1) / 2
        for o, t in oth:
            if o.width >= 0.6 * W and not re.search(r"\d", t[:1]):  # 1.7.0: 옆 단의 본문 줄(중국어 한 줄은 30자 이하)은 옆 칸이 아니다
                continue
            num = not re.search(r"[A-Za-z가-힣]{2,}", t) and re.search(r"\d", t)  # 숫자 칸은 멀리 떨어져 있어도 같은 행
            if t and len(t) <= 30 and abs((o.y0 + o.y1) / 2 - cy) <= 0.35 * sz and (o.x0 - f.x1 > 0.8 * sz or f.x0 - o.x1 > 0.8 * sz) \
                    and min(abs(o.x0 - f.x1), abs(f.x0 - o.x1)) < (80 if num else 20) * sz:
                return True
        return False

    def first_word(row):
        l = min(row[0], key=lambda l: _frame(l["bbox"], rot).x0)
        t = "".join(sp["text"] for sp in l["spans"]).strip()
        w = t.split()[0] if t.split() else t
        return w, _frame(l["bbox"], rot).width * len(w) / max(1, len(t))

    def short(row):  # 세 낱말 이하의 짧은 줄(칸 이름·항목 이름)
        t = "".join(sp["text"] for l in row[0] for sp in l["spans"])
        # 1.7.0: 띄어쓰기가 없는 중국어·일본어 문단 줄은 '세 낱말 이하'로 세져, 'LLM 和LVM…'처럼 대문자로 시작하는 줄에서 문단이 갈렸다
        return len(t.split()) <= 3 and len(CJK.findall(t)) <= 8

    out = [list(rows[0][0])]
    for prev, cur in zip(rows, rows[1:]):
        pf, cf, sz = prev[1], cur[1], max(prev[2], cur[2])
        w, fw = first_word(cur)
        sp, sc = style(prev), style(cur)
        ptxt = "".join(sp["text"] for l in prev[0] for sp in l["spans"]).rstrip()
        if ptxt.endswith("-") and cf.y0 - pf.y1 <= 0.9 * sz:  # 줄 끝에서 나뉜 낱말('STATU-/TORY')
            out[-1].extend(cur[0])
            continue
        ctxt = "".join(sp["text"] for l in cur[0] for sp in l["spans"]).strip()
        # 1.6.6: 줄 바로 왼쪽에 범례 표시(작은 채운 네모)가 있으면 새 항목 — 범례 'Eastern … Asia (excl China and Japan)' 다음 줄
        # 'Japan'이 앞 항목에 붙어, 번역문 '일본'이 윗줄 끝에 가고 일본 표시 옆은 비었다(2026-12-09 제조업 보고서 그림 2.8)
        mk = rot == 0 and any(m.x1 <= cf.x0 + 1 and m.x1 >= cf.x0 - 2.5 * sz and cf.y0 - 1 <= (m.y0 + m.y1) / 2 <= cf.y1 + 1
                              for m in (marks or []))
        brk = (cf.y0 - pf.y1 > 0.9 * sz or mk
               or ctxt[:1] in _BULLETS  # 글머리 기호로 시작하는 줄은 새 항목
               or (ptxt.endswith(":") and not w[:1].islower())  # 소제목('Changes in current assets and liabilities:') 아래 항목
               or (ctxt.endswith(":") and mate(prev) and not mate(cur))  # 옆 칸 글이 붙은 행 다음의 소제목
               or (sp is not None and sc is not None and sp != sc)
               or (cf.x0 >= pf.x0 - 0.5 * sz and pf.width + 0.3 * sz + fw <= 0.92 * W)
               or (short(prev) and short(cur) and (w[:1].isupper() or w[:1].isdigit() or w[:1] == "(")
                   and ptxt.split()[-1].lower() not in _JOIN)
               or (not w[:1].islower() and mate(cur) and (
                   (pf.width < 0.92 * W and mate(prev)) or (pf.width < 0.8 * W and not mate(prev))))
               or (cf.width < pf.width - sz and abs(cf.x0 - pf.x0) > 0.5 * sz and abs(cf.x1 - pf.x1) > 0.5 * sz
                   and abs((cf.x0 + cf.x1) - (pf.x0 + pf.x1)) > sz)
               or (not w[:1].islower() and mate(cur) and not mate(prev) and cf.width < 0.5 * pf.width
                   and abs((cf.x0 + cf.x1) - (pf.x0 + pf.x1)) > sz))
        if brk:
            out.append([])
        out[-1].extend(cur[0])
    return out


def _split_rules(lines, rules) -> list[list[dict]]:
    """1.7.16: 표 칸 묶음 안에서 위아래 줄 사이에 가로 괘선이 지나가면 다른 행 — 마지막 두 행('D …やや乏しい．'·'E …されていない．')이
    한 칸으로 묶여 번역문이 한 덩어리로 흘렀다(2026-12-11 일본어 논문 표 1)."""
    if len(lines) < 2 or not rules:
        return [lines]
    ls = sorted(lines, key=lambda l: pymupdf.Rect(l["bbox"]).y0)
    out, cur = [], [ls[0]]
    for a, b in zip(ls, ls[1:]):
        ra, rb = pymupdf.Rect(a["bbox"]), pymupdf.Rect(b["bbox"])
        x0, x1 = max(ra.x0, rb.x0), min(ra.x1, rb.x1)
        cut = x1 > x0 and rb.y0 > ra.y1 - 1 and any(ra.y1 - 1.5 <= (t.y0 + t.y1) / 2 <= rb.y0 + 1.5 and t.x0 <= x0 + 1 and t.x1 >= x1 - 1
                                                    for t in rules)
        if cut:
            out.append(cur)
            cur = [b]
        else:
            cur.append(b)
    out.append(cur)
    return out


def _table_clusters(lines) -> list[list[dict]]:
    """표 영역의 줄을 칸 단위로 묶는다 — 읽는 방향 범위가 겹치고 줄 간격이 가까우면 같은 칸."""
    parts = [p for l in lines for p in _split_line(l) if any(sp["text"].strip() for sp in p["spans"])]
    parts.sort(key=lambda p: (_frame(p["bbox"], _line_rot(p)).y0, _frame(p["bbox"], _line_rot(p)).x0))
    # 1.6.1: 같은 높이의 옆 칸(행 짝). 위아래로 붙은 두 줄이 저마다 숫자 칸을 옆에 두고 있으면 서로 다른 행이다
    # — 재무제표의 항목 이름 열('Products' / 'Services' / 'Total net sales')이 한 칸으로 묶여, 번역문이 한 문단으로
    # 다시 흘러 숫자 행과 어긋났다(2026-12-09 공개 예제 10-K). 스캔 쪽의 1.5.5 규칙과 같은 생각.
    fr = [_frame(p["bbox"], _line_rot(p)) for p in parts]
    txt = ["".join(sp["text"] for sp in p["spans"]).strip() for p in parts]
    mates: list[list[int]] = []
    for i, p in enumerate(parts):
        a, sz = fr[i], max(sp["size"] for sp in p["spans"])
        cy = (a.y0 + a.y1) / 2
        mates.append([j for j, o in enumerate(fr) if j != i and _line_rot(parts[j]) == _line_rot(p)
                      and o.y0 - 0.2 * sz <= cy <= o.y1 + 0.2 * sz and (o.x0 - a.x1 > 0.8 * sz or a.x0 - o.x1 > 0.8 * sz)])

    def num_mate(i):
        return any(txt[j] and not re.search(r"[A-Za-z가-힣]{2,}", txt[j]) and re.search(r"\d", txt[j]) for j in mates[i])

    clusters: list[list[dict]] = []
    cidx: list[list[int]] = []
    boxes: list[pymupdf.Rect] = []
    for k, p in enumerate(parts):
        rot = _line_rot(p)
        f = fr[k]
        size = max(sp["size"] for sp in p["spans"])
        hit = None
        for i in range(len(clusters) - 1, -1, -1):
            if _line_rot(clusters[i][0]) != rot:
                continue
            c = boxes[i]
            ov = min(c.x1, f.x1) - max(c.x0, f.x0)
            if ov > 0 and -0.3 * size < f.y0 - c.y1 < 0.6 * size:
                if num_mate(k) and num_mate(cidx[i][-1]):
                    continue
                hit = i
                break
        if hit is None:
            clusters.append([p])
            cidx.append([k])
            boxes.append(f)
        else:
            clusters[hit].append(p)
            cidx[hit].append(k)
            boxes[hit] |= f
    # 글 칸끼리 짝인 목록 표(약어 | 정의): 줄 대부분이 옆 칸의 줄과 짝이고, 줄 끝이 들쭉날쭉하면(문단처럼 칸 폭을 채운 줄이
    # 드묾) 줄마다 다른 행으로 나눈다. 짝이 없는 줄(정의가 다음 줄로 넘어간 것)은 윗줄에 붙인다.
    out: list[list[dict]] = []
    for cl, ix in zip(clusters, cidx):
        n = len(cl)
        if n < 4 or sum(1 for i in ix if mates[i]) < 0.8 * n:
            out.append(cl)
            continue
        x1 = max(fr[i].x1 for i in ix)
        w = x1 - min(fr[i].x0 for i in ix)
        full = sum(1 for i in ix[:-1] if fr[i].x1 >= x1 - 0.1 * w)
        if full >= 0.3 * (n - 1):
            out.append(cl)
            continue
        cur: list[dict] = []
        for p, i in zip(cl, ix):
            if cur and mates[i]:
                out.append(cur)
                cur = []
            cur.append(p)
        if cur:
            out.append(cur)
    return out


def extract(data: bytes, ocr: dict | None = None) -> dict:
    """쪽마다 글 덩어리를 꺼낸다. 덩어리 = PyMuPDF 글 블록(대개 문단·제목·캡션 하나), 표는 칸 하나.

    ocr(선택): {"scan": 엔진, "figures": 엔진 | None, "caller": 호출자, "max_pages": N} — 글자 없는 쪽과 그림 속 글자를
    웹 읽기 서버의 글자 인식으로 꺼내 덩어리에 더한다(tl/ocrx.py)."""
    doc = open_doc(data)
    segs, pages, scanned = [], [], []
    fig_jobs = []
    fig_pages: dict[str, set] = {}
    for pno, page in enumerate(doc):
        d = page.get_text("dict")
        pr = page.rect
        area = pr.width * pr.height
        pages.append({"no": pno + 1, "w": round(pr.width, 2), "h": round(pr.height, 2), "rotation": page.rotation})
        infos = [i for i in page.get_image_info(hashes=True) if pymupdf.Rect(i["bbox"]).get_area() > 0.02 * area]
        img_rects = [pymupdf.Rect(i["bbox"]) for i in infos]
        blocks = _drop_ornaments([b for b in d["blocks"] if b.get("type") == 0])
        _fix_metrics(blocks)
        blocks = _join_paras(_rebuild_lines(_absorb_math(_rebuild_lines(blocks))))
        all_lines = [l for b in blocks for l in b["lines"] if any(sp["text"].strip() for sp in l["spans"])]
        # 1.6.5: 스캔 그림 위에 보이지 않는 글자 층(이전 글자 인식 결과)만 있는 쪽은 스캔 쪽으로 다룬다 — 그 글자 층을 번역해
        # 넣으면 그림 속 원래 글자를 지우지 못해 번역문과 원문 그림이 겹쳤다(2026-12-09 1099-B 서식). 글자 층은 품질도 낮다.
        if all_lines and img_rects and max(r.get_area() for r in img_rects) > 0.6 * area:
            vis = sum(len(sp["text"].strip()) for l in all_lines for sp in l["spans"] if sp.get("alpha", 255) != 0)
            tot = sum(len(sp["text"].strip()) for l in all_lines for sp in l["spans"])
            if tot and vis < 0.05 * tot:
                all_lines, blocks = [], []
        if not all_lines and img_rects:
            scanned.append(pno + 1)
        elif all_lines:
            for i, r in zip(infos, img_rects):  # 글이 있는 쪽의 그림(도식·차트) — 쪽 넓이의 4% 이상
                if r.get_area() > 0.04 * area:
                    rd = r * page.rotation_matrix
                    rd.normalize()
                    dg = (i.get("digest") or b"").hex()
                    fig_jobs.append((pno, rd, dg))
                    if dg:
                        fig_pages.setdefault(dg, set()).add(pno)
        n = 0
        tab_blocks = [b for b in blocks if _table_like(b, page.cropbox)]
        # 표 영역: 서로 붙은 표 블록끼리 묶은 사각형(쪽 전체를 하나로 합치지 않는다 — 머리말·꼬리말이 끼면 쪽 전체가 표가 됨)
        regions: list[list] = []  # [rot, Rect, [blocks]]
        for b in tab_blocks:
            rot = Counter(_line_rot(l) for l in b["lines"]).most_common(1)[0][0]
            bb = pymupdf.Rect(b["bbox"])
            hit = next((g for g in regions if g[0] == rot and (g[1] + (-24, -24, 24, 24)).intersects(bb)), None)
            if hit:
                hit[1] |= bb
                hit[2].append(b)
            else:
                regions.append([rot, pymupdf.Rect(bb), [b]])
        # 표 영역 안에 있는 다른 블록(한 칸의 줄만 든 블록)도 같은 표로 묶는다
        for b in blocks:
            if b in tab_blocks or not b.get("lines"):
                continue
            rot = Counter(_line_rot(l) for l in b["lines"]).most_common(1)[0][0]
            bb = pymupdf.Rect(b["bbox"])
            for g in regions:
                if g[0] == rot and bb.get_area() > 0 and (bb & g[1]).get_area() > 0.6 * bb.get_area():
                    g[2].append(b)
                    tab_blocks.append(b)
                    break
        allparts = [p for b in blocks for l in b.get("lines", []) for p in _split_line(l)]
        dw = _drawings(page) if blocks else {"thin": [], "vert": [], "marks": [], "shapes": []}
        hl = _hlines(page) if regions else []
        for rot, reg, gblocks in regions:
            pool = [l for b in gblocks for l in b["lines"] if _line_rot(l) == rot]
            for cl0 in _table_clusters(pool):
                for cl in [c for part in _split_rules(cl0, hl) for c in _row_items(part, allparts, dw["marks"])]:
                    seg = _make_seg(cl, f"p{pno + 1}-{n + 1}", pno, "table", img_rects)
                    if seg:
                        seg["region"] = [round(v, 2) for v in reg]
                        n += 1
                        segs.append(seg)
        for b in blocks:
            if b in tab_blocks:
                continue
            for ls in _row_items(b["lines"], allparts, dw["marks"]):
                seg = _make_seg(ls, f"p{pno + 1}-{n + 1}", pno, "body", img_rects)
                if seg:
                    n += 1
                    segs.append(seg)
        _decorations(dw, [x for x in segs if x["page"] == pno + 1])
        _in_shapes(dw, [x for x in segs if x["page"] == pno + 1])
        _cap_center(img_rects, [x for x in segs if x["page"] == pno + 1])
    # 제목 추정: 본문 크기 중앙값보다 1.25배 이상 큰 덩어리
    wc = Counter()
    for sg in segs:
        if sg["kind"] == "body":
            wc[sg["size"]] += sg["chars"]
    med = wc.most_common(1)[0][0] if wc else 10
    for s in segs:
        if s["kind"] == "body" and s["size"] >= 1.2 * med and s["chars"] < 200 and s.get("nlines", 1) <= 3:
            s["kind"] = "heading"
    _col_align(segs)
    for x in segs:
        x.pop("_lb", None)
    _mark_repeats(segs, len(pages))
    # 여러 쪽(3쪽 이상)에 같은 그림이 되풀이되면 바탕·로고 같은 틀이라 글자 인식하지 않는다(1.5.1, 2026-12-05):
    # 65쪽 발표 자료에서 쪽마다 깔린 바탕 그림 때문에 인식 작업이 381건이 돼 한 번에 끝나지 않았다.
    fig_skip = sum(1 for _, _, dg in fig_jobs if dg and len(fig_pages.get(dg, ())) >= FIG_REPEAT)
    fig_jobs = [(pno, rd) for pno, rd, dg in fig_jobs if not (dg and len(fig_pages.get(dg, ())) >= FIG_REPEAT)]
    # 다른 그림 안에 거의 다 들어가는 그림(겹친 층·마스크)은 큰 쪽만 인식한다(1.5.4)
    kept = []
    for pno, rd in sorted(fig_jobs, key=lambda j: (j[0], -j[1].get_area())):
        if any(q == pno and (rd & r).get_area() > 0.9 * rd.get_area() for q, r in kept if rd.intersects(r)):
            continue
        kept.append((pno, rd))
    fig_jobs = sorted(kept, key=lambda j: (j[0], j[1].y0, j[1].x0))
    ocr_info, left = [], []
    if ocr:
        from . import ocrx
        if ocrx.configured():
            cap = int(ocr.get("max_pages") or OCR_CAP)
            jobs = [(p - 1, None, "scan_text", False, ocr.get("scan") or "auto") for p in scanned]
            if ocr.get("figures"):
                jobs += [(pno, rd, "figure_text", True, ocr["figures"]) for pno, rd in fig_jobs]
            left = jobs[cap:]
            more, ocr_info = ocrx.run(doc, jobs[:cap], caller=ocr.get("caller") or "")
            segs += more
            segs.sort(key=lambda x: (x["page"], 0 if not x.get("ocr") else 1))
        else:
            ocr_info = [{"error": "글자 인식 서버 설정(OCR_KEY)이 없어 스캔 쪽·그림 글자를 꺼내지 않음"}]
    return {"pages": pages, "segments": segs, "scanned_pages": scanned, "body_size": med,
            "ocr": ocr_info, "ocr_not_done_pages": sorted({j[0] + 1 for j in left}), "figures": len(fig_jobs),
            "figures_skipped": fig_skip, "ocr_left_jobs": _jobs_out(left)}


OCR_CAP = 120    # 한 번에 인식하는 쪽·그림 수(나머지는 같은 upload_id로 다시 열면 이어서 — ocr_more)
FIG_REPEAT = 3   # 같은 그림이 이 쪽 수 이상 되풀이되면 틀(바탕·로고)로 본다


def _jobs_out(jobs):
    return [[j[0], ([round(v, 2) for v in j[1]] if j[1] is not None else None), j[2], bool(j[3]), j[4]] for j in jobs]


def ocr_more(data: bytes, jobs: list, segs: list, caller: str = "", cap: int = OCR_CAP):
    """앞서 다 하지 못한 글자 인식을 이어서 한다(1.5.1). jobs = extract가 남긴 ocr_left_jobs.
    돌려줌: (새 덩어리를 더한 전체 덩어리, 이번 인식 요약, 아직 남은 작업)."""
    from . import ocrx
    doc = open_doc(data)
    now = [(j[0], (pymupdf.Rect(j[1]) if j[1] else None), j[2], j[3], j[4]) for j in jobs[:cap]]
    start = {}
    for s in segs:  # 같은 쪽에 이미 있는 인식 덩어리 번호 뒤로 이어 붙인다(id 겹침 방지)
        m = re.match(r"p(\d+)-o(\d+)$", s.get("id") or "")
        if m:
            start[int(m.group(1)) - 1] = max(start.get(int(m.group(1)) - 1, 0), int(m.group(2)) + 1)
    more, info = ocrx.run(doc, now, caller=caller, start=start)
    out = list(segs) + more
    out.sort(key=lambda x: (x["page"], 0 if not x.get("ocr") else 1))
    return out, info, jobs[cap:]


def _mark_repeats(segs, npages):
    """여러 쪽에 되풀이되는 머리말·꼬리말(같은 글, 비슷한 위치)."""
    if npages < 3:
        return
    key = Counter((re.sub(r"\d+", "#", plain(s["text"])), round(s["bbox"][1] / 20)) for s in segs)
    for s in segs:
        if key[(re.sub(r"\d+", "#", plain(s["text"])), round(s["bbox"][1] / 20))] >= max(3, npages // 2):
            s["kind"] = "header_footer"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", plain(s)).strip()


def _unframe(f, rot) -> pymupdf.Rect:
    X0, Y0, X1, Y1 = f
    if rot == 90:
        return pymupdf.Rect(Y0, -X1, Y1, -X0)
    if rot == 270:
        return pymupdf.Rect(-Y1, X0, -Y0, X1)
    if rot == 180:
        return pymupdf.Rect(-X1, -Y1, -X0, -Y0)
    return pymupdf.Rect(X0, Y0, X1, Y1)


def _hlines(page) -> list:
    """1.7.16: 쪽의 가로 괘선(표 행 구분선 포함 — _drawings의 thin은 세로선에 닿은 상자 변을 빼므로 따로 모음)."""
    out = []
    try:
        drs = page.get_drawings()
    except Exception:  # noqa: BLE001
        return out
    for dr in drs:
        for it in dr.get("items", []):
            if it[0] == "l" and abs(it[1].y - it[2].y) < 0.5 and abs(it[1].x - it[2].x) >= 6:
                y = (it[1].y + it[2].y) / 2
                out.append(pymupdf.Rect(min(it[1].x, it[2].x), y - 0.3, max(it[1].x, it[2].x), y + 0.3))
            elif it[0] == "re":
                r = pymupdf.Rect(it[1])
                if r.height <= 1.6 and r.width >= 6:
                    out.append(r)
    return out


def _vlines(page) -> list:
    """1.7.15: 쪽의 세로 괘선(x, 위, 아래) — 표 칸 번역문 자리를 칸 세로선 앞까지로 막는 데 쓴다."""
    out = []
    try:
        drs = page.get_drawings()
    except Exception:  # noqa: BLE001
        return out
    for dr in drs:
        for it in dr.get("items", []):
            if it[0] == "l" and abs(it[1].x - it[2].x) < 0.5 and abs(it[1].y - it[2].y) >= 4:
                out.append(((it[1].x + it[2].x) / 2, min(it[1].y, it[2].y), max(it[1].y, it[2].y)))
            elif it[0] == "re":
                r = pymupdf.Rect(it[1])
                if r.width <= 1.6 and r.height >= 4:
                    out.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
    return out


def _room(seg, segs_on_page, page_rect, imgs=(), vlines=()) -> pymupdf.Rect:
    """번역문이 들어갈 자리(글 방향 기준). 아래로는 바로 아래 덩어리 앞까지, 한 줄짜리 왼쪽 정렬 글과
    표 칸은 오른쪽으로 옆 덩어리(없으면 글 영역·표 끝) 앞까지 늘린다."""
    if seg.get("ocr", {}).get("room"):  # 그림 속 글: 도형 안쪽(또는 비어 있는 만큼 넓힌 글 상자)
        return pymupdf.Rect(seg["ocr"]["room"])
    if seg.get("ocr"):  # 인식한 글자 자리(스캔 쪽) — 바탕색으로 덮은 칸 안에서만(조금 넓혀 글자 끝이 남지 않게)
        r = pymupdf.Rect(seg["bbox"])
        return pymupdf.Rect(r.x0 - 1.5, r.y0 - 1, r.x1 + 1.5, r.y1 + 1.5)
    rot = seg.get("rot", 0)
    r = _frame(seg["bbox"], rot)
    same = [o for o in segs_on_page if o is not seg and o.get("rot", 0) == rot and not o.get("ocr")]
    fr = [(o, _frame(o["bbox"], rot)) for o in same]
    bound = _frame(page_rect, rot)
    if seg.get("region"):
        reg = _frame(seg["region"], rot)
        bottom, right = reg.y1 - 1, reg.x1 - 1
        regr = pymupdf.Rect(seg["region"])
        fr = [(o, f) for o, f in fr if pymupdf.Rect(o["bbox"]).intersects(regr)]
    else:
        bottom = bound.y1 - 20
        right = max([f.x1 for _, f in fr] + [r.x1])
    nb = None  # 바로 아래 덩어리의 윗변
    # 1.6.4: 아래 덩어리가 이 덩어리 끝보다 조금 위에서 시작하면(문단 사이 상자가 글자 높이 때문에 몇 pt 겹침) '아래'로 보지 않아
    # 자리가 쪽 아래 끝까지 늘어나고, 번역문이 다음 문단 위로 흘렀다(2026-12-09 논문 s13195-022-00973-1 2·4·6·7·9쪽).
    # 줄 높이의 0.6배 안쪽에서 시작하는 덩어리도 아래 덩어리로 본다(자리는 자기 상자보다 줄이지 않음).
    # 아래 덩어리가 이 상자 끝보다 위에서 시작하면(첨자·내림 글자로 상자 아래가 부풀어 있음) 자리 끝을 그 덩어리 바로 위로 줄인다.
    near = max(1.0, 0.6 * seg.get("size", 10))
    cap = None
    for _, f in fr:
        if f.y0 > r.y0 + 0.5 * r.height and f.y0 < r.y1 - 1 and min(f.x1, r.x1) - max(f.x0, r.x0) > 2:
            cap = min(cap if cap is not None else f.y0, f.y0)
        if f.y0 >= r.y1 - near and f.y0 > r.y0 + 0.5 * r.height and min(f.x1, r.x1) - max(f.x0, r.x0) > 2:
            bottom = min(bottom, f.y0 - (1 if seg.get("region") else 2))
        if f.y0 > (r.y0 + r.y1) / 2 and min(f.x1, r.x1) - max(f.x0, r.x0) > 2:  # 줄 상자가 살짝 겹쳐도 아래 줄로 본다
            nb = f.y0 if nb is None else min(nb, f.y0)
    # 1.7.2: 아래가 그림이면 그림 윗변 앞까지만 — 글 덩어리만 보고 아래로 늘려 번역문이 길면 그림 위로 흘렀다(2026-12-10 중국어 논문
    # 4·16·18쪽: 단 끝 문단 아래 그림 2·12·15). 글 덩어리 사이에 끼인 그림은 '바로 아래 덩어리'로 잡히지 않았다
    for g in imgs:
        f = _frame(g, rot)
        if f.y0 >= r.y1 - near and f.y0 > r.y0 + 0.5 * r.height and min(f.x1, r.x1) - max(f.x0, r.x0) > 2:
            bottom = min(bottom, f.y0 - 2)
    x1 = r.x1 + 1
    if seg.get("region") or (seg.get("lh") is None and seg.get("align") == "left"):
        for _, f in fr:
            if f.x0 >= r.x1 - 1 and min(f.y1, r.y1) - max(f.y0, r.y0) > 1:
                right = min(right, f.x0 - 4)
        # 1.7.15: 표 칸은 오른쪽 칸 세로선 앞까지만 — 옆 칸 글('9명') 앞까지 늘려 번역문이 칸 세로선을 넘었는데 점검(칸 넘침)은 늘린
        # 자리 기준이라 잡지 못했다(2026-12-11 일본어 논문 표 1 '해석' 칸)
        if seg.get("region") and rot == 0 and seg.get("lh") is not None:  # 여러 줄 칸만(한 줄 숫자 칸은 줄이 바뀌어 더 나빠짐)
            cy = (r.y0 + r.y1) / 2
            for vx, vy0, vy1 in vlines:
                if r.x1 - 1 <= vx < right and vy0 - 1 <= cy <= vy1 + 1:
                    right = min(right, vx - 1.5)
        x1 = max(x1, right)
    x0 = r.x0
    # 1.6.5: 오른쪽·가운데 맞춤 한 줄 표 칸은 칸 오른쪽 끝(가운데)을 지키고 왼쪽(양쪽)으로 넓힌다 — 칸 영역 오른쪽 끝까지 넓히면
    # 맞춤 기준이 옮겨져 번역문이 다른 열로 밀린다
    # 1.6.6: 표 밖 한 줄 글(머리칸·세로 이름표)도 같은 방식 — 왼쪽(양쪽) 한계는 칸 영역 또는 쪽 여백, 같은 줄 옆 글 앞까지
    if seg.get("lh") is None and seg.get("align") in ("right", "center"):
        left = reg.x0 + 1 if seg.get("region") else bound.x0 + 10
        rlim = reg.x1 - 1 if seg.get("region") else bound.x1 - 10
        for _, f in fr:
            if min(f.y1, r.y1) - max(f.y0, r.y0) > 1:
                if f.x1 <= r.x0 + 1:
                    left = max(left, f.x1 + 4)
                elif f.x0 >= r.x1 - 1:
                    rlim = min(rlim, f.x0 - 4)
        if seg["align"] == "right":
            x0, x1 = min(r.x0, left), r.x1 + 1
        else:
            e = max(0.0, min(r.x0 - left, rlim - r.x1))
            x0, x1 = r.x0 - e, r.x1 + e
    if seg.get("shape") and rot == 0:  # 도형 가운데 글(_in_shapes)
        x0, x1 = seg["shape"][0], seg["shape"][1]
    y1 = max(r.y1, bottom) if seg.get("kind") != "header_footer" else r.y1 + 0.3 * seg["size"]
    if cap is not None:
        y1 = min(y1, cap - 0.5)
    if seg.get("lh") is None:
        y1 = max(y1, r.y0 + seg["size"] * 1.3)
        # 1.6.5: 한 줄 글의 최소 높이(글자 1.3배)가 바로 아래 덩어리를 넘으면 그 앞까지만 — 줄 간격이 촘촘한 서식에서 번역문이
        # 아래 줄과 겹쳤다(2026-12-09 보험 증명서 '보험 개시일'/'(MM/DD/YYYY)'). 다만 줄 상자(글자 1.22배)만큼은 남긴다 — 이보다
        # 줄이면 줄 간격이 촘촘한 표에서 한 줄 글이 작게 줄었다(2026-12-09 재무상태표 '보통주·주식발행초과금' 줄)
        if nb is not None:
            y1 = max(r.y1, min(y1, max(nb, r.y0 + seg["size"] * 1.22)))
    return _unframe(pymupdf.Rect(x0, r.y0, x1, y1), rot)


CSS_BASE = """
@font-face {font-family: tl; src: url(NotoSansKR-Regular.ttf);}
@font-face {font-family: tl; src: url(NotoSansKR-Bold.ttf); font-weight: bold;}
* {font-family: tl; margin: 0; padding: 0;}
p {margin: 0;}
"""


def _long_token(text: str, size: float) -> float:
    """띄어쓰기로 나뉜 낱말 중 가장 넓은 것의 대략 폭(pt) — 라틴 글자 0.55, 그 밖 1.0 글자 크기."""
    w = 0.0
    for tok in text.split():
        w = max(w, sum(0.55 if ord(c) < 0x2E80 else 1.0 for c in tok) * size)
    return w


def _css(s, size: float | None = None) -> str:
    lh = min(max(s.get("lh") or 1.2, 1.15), 1.9)
    return CSS_BASE + (
        f"p {{font-size:{round(size or s['size'], 2)}pt; line-height:{lh}; color:{s['color']}; text-align:{s['align']};"
        f"{'font-weight:bold;' if s['bold'] else ''}{'font-style:italic;' if s['italic'] else ''}"
        f"{'text-decoration:' + s['deco'] + ';' if s.get('deco') else ''}"
        f"{'text-indent:' + str(s['indent']) + 'pt;' if s.get('indent') else ''}}}")


def _code_label(t: str) -> bool:
    """1.8.5: 한두 글자 기호(행렬 행 기호 'D'·'G', 'II', 'a)')는 번역하지 않으면 이웃 크기에 맞춰 다시 쓰지 않는다 —
    다시 쓰면 원래 그림 글꼴과 달라지고 작아졌다(2026-12-12 답변 비교 40 — 행 기호 D·G·I·E)."""
    p = re.sub(r"[\s()\[\].,:;\-–]", "", plain(t or ""))
    return 0 < len(p) <= 3 and not re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]", p)


def plan(doc, segs: list[dict], tr: dict[str, str], target_lang: str = "ko", all_text: bool = False) -> dict:
    """쪽마다 넣을 글과 자리. all_text=True면 번역이 없거나 원문과 같은 덩어리도 원문으로 넣는다(Word·PPT용)."""
    keep_words = target_lang.lower().startswith("ko")
    by_page: dict[int, list] = {}
    for s in segs:
        by_page.setdefault(s["page"], []).append(s)
    out = {}
    for pno, page in enumerate(doc):
        items = by_page.get(pno + 1, [])
        rows = []
        pa = abs(page.rect) or 1.0
        try:
            imgs = [tuple(i["bbox"]) for i in page.get_image_info() if abs(pymupdf.Rect(i["bbox"]) & page.rect) > 0.01 * pa]
        except Exception:
            imgs = []
        vl = _vlines(page) if any(s.get("region") for s in items) else []
        for s in items:
            t = tr.get(s["id"])
            changed = t is not None and _norm(t) != _norm(s["text"])
            if not changed and not all_text:
                if s.get("kind") == "figure_text" and s.get("ocr", {}).get("room") and not _code_label(s["text"]):
                    # 1.4.0: 번역이 원문과 같은 그림 글('PI3K → Akt')도 후보로 — 이웃 글상자가 함께 줄어들면 같은 크기로 다시 써서
                    # 그것만 원래 크기로 남아 커 보이지 않게(fit_ocr이 쓸지 정한다)
                    rows.append({"seg": s, "room": _room(s, items, page.cropbox, imgs, vl), "css": _css(s), "changed": False, "same": True,
                                 "html": to_html(s["text"], s.get("colors", {}), False, s["color"])})
                continue
            body = to_html(t if changed else s["text"], s.get("colors", {}), keep_words and changed, s["color"])
            room = _room(s, items, page.cropbox, imgs, vl)
            if changed and s.get("base") is not None and not s.get("ocr") and not s.get("rot", 0):
                # 1.6.6: 한글 글꼴은 글 상자 안에서 기준선이 원문(라틴 글꼴)보다 낮게 놓여, 표 행에서 번역문이 행 아래쪽에 붙어
                # 보였다(Apple 현금흐름표 — 원문은 위아래 여백이 같음). 첫 줄 기준선을 원문 기준선에 맞추도록 자리 윗변을 올린다.
                # 상자 안 한글 기준선 = (줄 간격/2 + 0.4) × 글자 크기(Noto Sans KR, 실측)
                lhc = min(max(s.get("lh") or 1.2, 1.15), 1.9)
                dy = s["base"] - (lhc / 2 + 0.4) * s["size"]
                if dy < -0.3:
                    top = room.y0 + max(dy, -0.45 * s["size"])
                    sb = pymupdf.Rect(s["bbox"])
                    for o in items:  # 바로 위 덩어리 글자와 닿지 않게(줄 간격이 촘촘한 서식 — 보험 증명서 '담당자/이름:')
                        ob = o["bbox"]
                        if o is not s and ob[3] <= sb.y0 + 0.5 * sb.height and min(ob[2], sb.x1) - max(ob[0], sb.x0) > 1:
                            top = max(top, min(room.y0, ob[3] - 0.1 * s["size"]))
                    room = pymupdf.Rect(room.x0, top, room.x1, room.y1)
            if changed and keep_words and s.get("align") == "justify" and _long_token(plain(t), s["size"]) > 0.4 * room.width:
                # 1.7.12: 한국어는 낱말을 줄 끝에서 쪼개지 않게 묶는데, 'Mamba[72]·Mamba-2[89]'처럼 띄어쓰기 없는 긴 영문 묶음이
                # 다음 줄로 넘어가면 앞 줄이 양쪽 맞춤으로 크게 벌어졌다(2026-12-11 영어 논문 7쪽 '벌점을    더하는    것과').
                # 글 배치기는 띄어쓰기에서만 줄을 바꾸므로(폭 없는 띄어쓰기도 빈칸으로 그려짐 — 실측) 그런 덩어리는 왼쪽 맞춤으로 둔다.
                # 1.7.14: 기준 30%→40% — 좁은 단(약 23글자)에서는 7음절 한국어 낱말도 30%를 넘어 보통 문단까지 왼쪽 맞춤이 됐다
                s = dict(s, align="left")
            wide = None
            if vl and s.get("region") and s.get("lh") is not None:  # 1.7.17: 세로선 앞으로 줄인 자리에 안 들어가면 넓은 자리로 다시 쓴다
                w0 = _room(s, items, page.cropbox, imgs)
                if w0.x1 > room.x1 + 0.5:
                    wide = pymupdf.Rect(room.x0, room.y0, w0.x1, room.y1)
            rows.append({"seg": s, "room": room, "html": body, "css": _css(s), "changed": changed, "wide": wide})
        if not all_text:  # PDF: 번역하지 않은 인식 글은 보이지 않는 글자 층으로(그림은 그대로, 찾기·복사만 되게)
            for s in items:
                if s.get("ocr") and not (s["id"] in tr and _norm(tr[s["id"]]) != _norm(s["text"])):
                    rows.append({"seg": s, "room": pymupdf.Rect(s["bbox"]), "html": "", "css": "", "changed": False, "hidden": True})
        out[pno] = rows
    return out


def measure(doc, pl: dict) -> None:
    """각 자리에 글이 들어갈 때의 축소 비율·넘침을 잰다(빈 쪽에 그려 보고 버림)."""
    arch = font_archive(pl)
    scratch = pymupdf.open()
    for pno, rows in pl.items():
        cb = doc[pno].cropbox
        pg = scratch.new_page(width=cb.width, height=cb.height)
        for r in rows:
            spare, scale = pg.insert_htmlbox(r["room"], r["html"], css=r["css"], archive=arch, scale_low=0.5,
                                             rotate=r["seg"].get("rot", 0))
            r["spare"], r["scale"] = spare, scale


def fit_text(doc, pl: dict, arch) -> None:
    """1.7.11: 본문·제목 글자 크기를 문서 전체에서 맞춘다. 덩어리마다 자리에 맞춰 따로 줄어들어, 번역문이 원문보다 긴 문서
    (중국어·일본어→한국어)에서 문단마다 글자 크기가 0.6~1.0배로 들쭉날쭉했다(2026-12-11 사용자 지적 — '작았다가 커져서 정리가 안 된
    문서처럼 보임'). 같은 종류·같은 원래 크기 묶음마다 필요한 축소 비율의 중앙값을 기준으로 삼아, 그보다 덜 줄어든 덩어리도 그
    크기로 맞춘다(기준보다 더 줄여야 들어가는 덩어리만 더 작게). 인식 글·돌린 글·표 칸은 따로(fit_ocr·칸마다)."""
    scratch = pymupdf.open()
    rs = []
    for pno, rows in pl.items():
        cb = doc[pno].cropbox
        pg = scratch.new_page(width=cb.width, height=cb.height)
        for r in rows:
            sg = r["seg"]
            if r.get("hidden") or not r.get("changed") or sg.get("ocr") or sg.get("rot", 0) or sg["kind"] not in ("body", "heading"):
                continue
            spare, sc = pg.insert_htmlbox(r["room"], r["html"], css=r["css"], archive=arch, scale_low=0.5)
            if spare < 0:
                continue
            r["_sc"] = sc
            rs.append((pno, r))
    groups: dict = {}
    for pno, r in rs:
        groups.setdefault((r["seg"]["kind"], round(r["seg"]["size"] * 2) / 2), []).append((pno, r))
    for g in groups.values():
        if len(g) < 3:
            continue
        sc = sorted(r["_sc"] for _, r in g)
        target = sc[int(0.3 * (len(sc) - 1))]  # 아래쪽 30% — 더 많은 덩어리가 같은 크기로 모이게(중앙값이면 절반이 제각각 더 작음)
        if target >= 0.97:
            continue
        for pno, r in g:
            if r["_sc"] > target + 0.01:
                r["css"] = _css(r["seg"], r["seg"]["size"] * target)
    for _, r in rs:
        r.pop("_sc", None)


def fit_ocr(doc, pl: dict, arch) -> None:
    """그림 속 글: ① 같은 크기 글끼리 줄이는 비율을 맞추고(도형마다 글자 크기가 들쭉날쭉하지 않게)
    ② 도형 안 글은 위아래 가운데로 옮긴다. 결과는 row의 css·room·scale·spare에 반영."""
    scratch = pymupdf.open()
    for pno, rows in pl.items():
        # 1.5.7: 자리(room)를 따로 잡지 않은 인식 글(스캔 본문 문단)도 함께 맞춘다 — 한 문단이 줄 묶음 여러 개로 나뉜 스캔 쪽에서
        # 묶음마다 따로 줄어 글자 크기가 0.4~0.96배로 들쭉날쭉했다(한→영처럼 번역문이 길어질 때).
        rs = [r for r in rows if not r.get("hidden") and r["seg"].get("ocr")]
        if not rs:
            continue
        cb = doc[pno].cropbox
        pg = scratch.new_page(width=cb.width, height=cb.height)

        def put(r, size):
            css = _css(r["seg"], size)
            return css, pg.insert_htmlbox(r["room"], r["html"], css=css, archive=arch, scale_low=0.4,
                                          rotate=r["seg"].get("rot", 0))

        for r in rs:
            r["css"], (r["spare"], r["scale"]) = put(r, None)
        groups: dict = {}
        for r in rs:
            groups.setdefault((r["seg"]["kind"], r["seg"]["size"]), []).append(r)
        drop = set()
        targets: dict = {}
        for g in sorted(groups.values(), key=lambda g: -g[0]["seg"]["size"]):
            ok = sorted(r["scale"] for r in g if r["spare"] >= 0 and not r.get("same"))
            if not ok or len([r for r in g if not r.get("same")]) + (1 if any(r.get("same") for r in g) else 0) < 2:
                drop |= {id(r) for r in g if r.get("same")}
                continue
            target = max(ok[0], 0.85 * ok[len(ok) // 2])  # 한두 칸만 유난히 좁으면 그 칸만 더 줄인다
            # 1.5.7: 원래 더 큰 글 묶음(3개 이상 — 본문)이 줄어든 크기보다 더 크게 남지 않게 한다(작은 글씨 단이 본문보다 커지는 역전 방지)
            cap = min((sz2 * t2 for (k2, sz2), t2 in targets.items() if k2 == g[0]["seg"]["kind"] and sz2 > g[0]["seg"]["size"]), default=None)
            if cap is not None and g[0]["seg"]["size"] * target > cap:
                target = cap / g[0]["seg"]["size"]
            if len(g) >= 3:
                targets[(g[0]["seg"]["kind"], g[0]["seg"]["size"])] = target
            for r in g:
                if r.get("same"):
                    if target >= 0.9:  # 이웃이 거의 안 줄었으면 원래 그림 글 그대로
                        drop.add(id(r))
                        continue
                    r["css"], (r["spare"], sc) = put(r, r["seg"]["size"] * target)
                    r["scale"] = target * sc
                    r["changed"] = True  # 그림에서 지우고 같은 크기로 다시 쓴다
                elif r["scale"] > target + 0.01:
                    r["css"], (r["spare"], sc) = put(r, r["seg"]["size"] * target)
                    r["scale"] = target * sc
        kept = {r["seg"]["id"] for r in rs if r.get("same") and id(r) not in drop}
        rows[:] = [r for r in rows if id(r) not in drop and not (r.get("hidden") and r["seg"]["id"] in kept)]
        rs = [r for r in rs if id(r) not in drop]
        _row_sizes(doc[pno], rs, put)
        for r in rs:
            if r["seg"]["ocr"].get("valign") == "middle" and r["spare"] > 0.5:
                rm = pymupdf.Rect(r["room"])
                r["room"] = pymupdf.Rect(rm.x0, rm.y0 + r["spare"] / 2, rm.x1, rm.y1)


def _row_sizes(page, rs, put) -> None:
    """1.8.0: 그림 속 글을 같은 줄의 나란한 글(눈금 이름·범례)과 같은 크기로 맞춘다 — 줄이기만 하고 키우지는 않는다.
    인식 상자 높이로 크기를 잡아 '2022年'이 옆 눈금('2024년')보다 크게 들어가 서로 맞닿았다(2026-12-12 중국어 논문 그림 1).
    줄에 쪽의 글자(번역된 글)가 있으면 그 크기를, 인식 글뿐이면 가장 작은 크기(중앙값의 70% 아래로는 내려가지 않음)를 기준으로."""
    # 짧은 한 줄 글(눈금·범례·값 이름표)만 — 흐름도의 나란한 상자처럼 제목과 본문 크기가 원래 다른 글은 맞추지 않는다
    figs = [r for r in rs if r["seg"]["kind"] == "figure_text" and not r["seg"].get("rot", 0)
            and "\n" not in r["seg"]["text"] and len(plain(r["seg"]["text"])) <= 24]
    if len(figs) < 1:
        return
    try:
        spans = [(pymupdf.Rect(sp["bbox"]), sp["size"], sp["text"]) for b in page.get_text("dict")["blocks"] for ln in b.get("lines", [])
                 if not ln.get("dir") or abs(ln["dir"][1]) < 0.1 for sp in ln["spans"] if sp["text"].strip()]
    except Exception:
        spans = []
    items = []  # (상자, 크기, row 또는 None(쪽 글자))
    for r in figs:
        items.append((pymupdf.Rect(r["seg"]["bbox"]), r["seg"]["size"] * (r.get("scale") or 1.0), r))
    fb = [x[0] for x in items]
    for ob, ssz, stx in spans:
        if len(stx.strip()) > 24:
            continue
        if any(abs(ob & b) > 0.3 * max(1.0, abs(ob)) for b in fb):  # 인식 글 아래 숨은 글자 층·같은 자리 글은 빼고
            continue
        items.append((ob, ssz, None))
    n = len(items)
    par = list(range(n))

    def find(k):
        while par[k] != k:
            par[k] = par[par[k]]
            k = par[k]
        return k
    for i in range(n):
        bi, si, _ = items[i]
        for j in range(i + 1, n):
            bj, sj, _ = items[j]
            sz = max(si, sj)
            if abs((bi.y0 + bi.y1) / 2 - (bj.y0 + bj.y1) / 2) < 0.35 * sz and max(bj.x0 - bi.x1, bi.x0 - bj.x1) < 8 * sz \
                    and min(si, sj) > 0.66 * sz:
                par[find(i)] = find(j)
    groups: dict = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(items[k])
    for g in groups.values():
        rows = [x for x in g if x[2] is not None and x[2].get("changed")]
        if len(g) < 2 or not rows:
            continue
        native = sorted(x[1] for x in g if x[2] is None)
        if native:
            target = native[len(native) // 2]
        else:
            ss = sorted(x[1] for x in g)
            med = ss[len(ss) // 2]
            target = ss[0] if ss[0] >= 0.7 * med else med
        for _, sz, r in rows:
            if sz > 1.08 * target:
                r["css"], (r["spare"], sc) = put(r, target)
                r["scale"] = target / r["seg"]["size"] * sc


def clean_images(doc, segs: list[dict], ids: set | None = None) -> set:
    """인식한 글자를 그림에서 지운다 — 글자 화소만 둘레 바탕색으로(선·도형 테두리는 남김). 지운 덩어리 id를 돌려준다.
    쪽에 똑바로 놓인 그림만(돌리거나 뒤집은 그림은 지우지 못해 덮개로 대신)."""
    from . import figtext
    by_page: dict[int, list] = {}
    for s in segs:
        if s.get("ocr", {}).get("lines") and (ids is None or s["id"] in ids):
            by_page.setdefault(s["page"] - 1, []).append(s)
    arrays, done = {}, set()
    for pno, ss in by_page.items():
        page = doc[pno]
        imgs = []
        for i in page.get_image_info(xrefs=True):
            t = i.get("transform") or (0, 1, 1, 0, 0, 0)
            if i.get("xref") and t[0] > 0 and t[3] > 0 and abs(t[1]) < 1e-6 and abs(t[2]) < 1e-6:
                imgs.append(i)
        for s in ss:
            vt = s.get("rot", 0) % 180 == 90
            lines = [pymupdf.Rect(b) for b in s["ocr"]["lines"]]
            u = pymupdf.Rect(lines[0])
            for b in lines[1:]:
                u |= b
            img = next((i for i in imgs if (pymupdf.Rect(i["bbox"]) & u).get_area() >= 0.9 * u.get_area()), None)
            if not img:
                continue
            x = img["xref"]
            if x not in arrays:
                try:
                    arrays[x] = figtext.to_array(pymupdf.Pixmap(doc, x))
                except Exception:  # noqa: BLE001
                    arrays[x] = None
            a = arrays[x]
            if a is None:
                continue
            bb = pymupdf.Rect(img["bbox"])
            kx, ky = a.shape[1] / bb.width, a.shape[0] / bb.height
            # 1.6.7: 같은 그림에 걸친 다른 덩어리의 줄 상자(배열 좌표) — 지울 때 이웃 글자를 도형으로 착각해 남기지 않게
            allb = [((r.x0 - bb.x0) * kx, (r.y0 - bb.y0) * ky, (r.x1 - bb.x0) * kx, (r.y1 - bb.y0) * ky)
                    for o in ss for r in (pymupdf.Rect(q) for q in o["ocr"]["lines"]) if (r & bb).get_area() > 0]
            for b in ([] if s["ocr"].get("engine") == "patch" else lines):  # 1.7.18 덧쓰기는 칸 안쪽 전체만 지운다(둘레를 넓혀 테두리를 지우지 않게)
                box = ((b.x0 - bb.x0) * kx, (b.y0 - bb.y0) * ky, (b.x1 - bb.x0) * kx, (b.y1 - bb.y0) * ky)
                # 둘레 폭은 글자 높이 기준 — 세로로 돌린 줄은 상자 높이가 줄 길이라 짧은 변을 쓴다(1.4.0: 머리칸 짙은 바탕이 흰색으로 지워지던 문제)
                vt = s.get("rot", 0) % 180 == 90
                figtext.erase(a, box, pad=0.35 * ((box[2] - box[0]) if vt else (box[3] - box[1])), vert=vt,
                              others=[o for o in allb if o != box])
            # 1.6.5: 도형(테두리 상자) 안의 글이면 도형 안쪽 전체를 지운다 — 글자 인식이 낱말로 읽지 못한 글머리 기호(•)·점이
            # 남아 번역문과 겹쳤다(2026-12-09 임상 논문 흐름도). 안쪽(room)은 테두리 안으로 들여 잡은 영역이라 테두리는 남는다.
            # 네모 도형이면 테두리 바로 안쪽(4화소 들여)까지, 아니면 글 자리(room)를 지운다.
            if s["ocr"].get("box") and s["ocr"].get("room") and not vt:
                if s["ocr"].get("shape"):
                    rm = pymupdf.Rect(s["ocr"]["shape"]) & bb
                    ins = 4
                else:
                    rm = pymupdf.Rect(s["ocr"]["room"]) & bb
                    ins = 1
                if not rm.is_empty:
                    # 1.7.3: 바탕색은 도형 안쪽에서(inner) — 둘레까지 넓혀 재면 도형 밖 흰 바탕이 잡혀, 색칠한 도형 안이 흰색으로 지워지고
                    # 도형 색 가로줄만 남았다(2026-12-10 영어 논문 그림 5 분홍·파랑·노랑 상자)
                    figtext.erase(a, ((rm.x0 - bb.x0) * kx + ins, (rm.y0 - bb.y0) * ky + ins,
                                      (rm.x1 - bb.x0) * kx - ins, (rm.y1 - bb.y0) * ky - ins), pad=0, inner=True,
                                  text_h=(s["size"] * 1.6 * ky if s["ocr"].get("engine") == "patch"
                                          else 1.3 * ky * max([s["size"]] + [q.height for q in lines])))
                    # 1.7.23: 모든 칸에서 글자 높이 기준(인식 줄 가운데 가장 큰 높이) — 칸 높이로 재면 칸이 클 때 칸 안의 막대·눈금선을
                    # '짧은 선'으로 보아 지웠다(2026-12-12 임상 논문 그림 2). 본문 크기로만 재면 더 큰 첫 줄 글자의 세로 획이 선으로 남았다
            done.add(s["id"])
            arrays.setdefault("_dirty", set()).add(x)
    for x in arrays.get("_dirty", set()):  # 그림 흐름을 제자리에서 바꾼다(replace_image는 같은 그림을 두 벌 남겨 파일이 커짐)
        a = arrays[x]
        dct = "DCTDecode" in (doc.xref_get_key(x, "Filter")[1] or "")
        if dct:  # 원본이 JPEG면 JPEG로(PNG로 바꾸면 2~3배 커짐)
            doc.update_stream(x, figtext.to_pixmap(a).tobytes("jpeg", jpg_quality=92), compress=False)
            doc.xref_set_key(x, "Filter", "/DCTDecode")
        else:
            doc.update_stream(x, np.ascontiguousarray(a, dtype=np.uint8).tobytes(), compress=True)
        doc.xref_set_key(x, "DecodeParms", "null")
        doc.xref_set_key(x, "Decode", "null")
        doc.xref_set_key(x, "ColorSpace", "/DeviceRGB")
        doc.xref_set_key(x, "BitsPerComponent", "8")
        doc.xref_set_key(x, "Width", str(a.shape[1]))
        doc.xref_set_key(x, "Height", str(a.shape[0]))
    return done


def font_archive(pl: dict, extra: str = "") -> pymupdf.Archive:
    """쓰는 글자만 남긴 글꼴로 — 원본 글꼴(6MB)을 넣는 횟수만큼 메모리가 늘어 함수가 죽는 것을 막는다."""
    import tempfile
    from fontTools import subset
    chars = set("0123456789 .,-–—()[]%" + extra)
    for rows in pl.values():
        for r in rows:
            chars.update(plain(r["html"]) if not r.get("hidden") else plain(r["seg"]["text"]))
    d = tempfile.mkdtemp(prefix="tlfont")
    for name in ("NotoSansKR-Regular.ttf", "NotoSansKR-Bold.ttf"):
        opt = subset.Options()
        # 1.3.3(2026-12-04): "*"(모든 기능)이면 Noto Sans KR의 locl·calt 등이 숫자·라틴 글자를 대체 글리프로 바꿔, PDF에서 복사·검색하면
        # 'GLP-1'이 'GLP-ʖ'처럼 깨졌다(화면은 정상). 한글 조합·자간에 필요한 것만 남긴다
        opt.layout_features = ["ccmp", "ljmo", "vjmo", "tjmo", "kern", "mark"]
        opt.name_IDs = ["*"]
        opt.notdef_outline = True
        f = subset.load_font(os.path.join(FONT_DIR, name), opt)
        sub = subset.Subsetter(opt)
        sub.populate(text="".join(chars))
        sub.subset(f)
        subset.save_font(f, os.path.join(d, name), opt)
    arch = pymupdf.Archive(d)
    arch.tl_dir = d
    return arch


def _draw_label(page, text: str, arch) -> bool:
    """1.7.0: 쪽 표시(예: '〔원문 7쪽〕')를 글이 없는 여백(위 오른쪽 → 아래 오른쪽 → 위 왼쪽 → 아래 왼쪽)에 작게 쓴다.
    번역하는 쪽이 첫 덩어리 앞에 붙여 넣으면 머리말 글과 겹치거나 제목 줄이 밀렸다(2026-12-10 중국어 논문 머리말 'Vol. 30…')."""
    w, h = page.rect.width, page.rect.height
    used = [pymupdf.Rect(b[:4]) for b in page.get_text("blocks")] + [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    tw = 7.5 * 0.62 * len(text) + 6
    for r, al in ((pymupdf.Rect(w - 12 - tw, 6, w - 12, 17), "right"), (pymupdf.Rect(w - 12 - tw, h - 17, w - 12, h - 6), "right"),
                  (pymupdf.Rect(12, 6, 12 + tw, 17), "left"), (pymupdf.Rect(12, h - 17, 12 + tw, h - 6), "left")):
        if any((r & u).get_area() > 0 for u in used):
            continue
        page.insert_htmlbox(r, f"<p>{esc(text)}</p>", css=CSS_BASE + f"p{{font-size:7.5pt;color:#2E5A88;text-align:{al};}}", archive=arch)
        return True
    page.insert_htmlbox(pymupdf.Rect(w - 12 - tw, 2, w - 12, 12), f"<p>{esc(text)}</p>",
                        css=CSS_BASE + "p{font-size:7pt;color:#2E5A88;text-align:right;}", archive=arch)
    return False


def build(data: bytes, segs: list[dict], tr: dict[str, str], target_lang: str = "ko",
          labels: dict[int, str] | None = None) -> tuple[bytes, dict]:
    """번역문을 원문 자리에 넣은 PDF와 점검 결과. labels = {쪽 번호(0부터): 쪽 표시 글}."""
    doc = open_doc(data)
    pl = plan(doc, segs, tr, target_lang)
    arch = font_archive(pl, "".join((labels or {}).values()))
    fit_ocr(doc, pl, arch)
    fit_text(doc, pl, arch)
    cleaned = clean_images(doc, segs, {r["seg"]["id"] for rows in pl.values() for r in rows if r.get("changed") and r["seg"].get("ocr")})
    report = {"placed": 0, "shrunk": [], "overflow": [], "overlap": []}
    for pno, page in enumerate(doc):
        used: list[tuple[str, pymupdf.Rect]] = []  # 1.6.3: 이 쪽에 실제로 쓴 글 자리 — 덩어리끼리 겹치면 점검에 알린다
        rows = pl.get(pno) or []
        if not rows:
            continue
        # 1.6.5: 지울 자리는 위아래로 글자 크기의 0.2배씩 좁힌다 — 줄 간격이 촘촘한 서식에서는 줄 상자끼리 겹쳐, 번역한 줄을 지우다
        # 바로 아래 번역하지 않은 줄('(A/C, No, Ext):')의 글자까지 지워졌다(2026-12-09 보험 증명서)
        rects = [pymupdf.Rect(r["seg"]["bbox"]) + (0.3, min(0.2 * r["seg"]["size"], 0.25 * pymupdf.Rect(r["seg"]["bbox"]).height),
                                                   -0.3, -min(0.2 * r["seg"]["size"], 0.25 * pymupdf.Rect(r["seg"]["bbox"]).height))
                 for r in rows if not r["seg"].get("ocr")]
        if rects:
            for rc in rects:
                page.add_redact_annot(rc, fill=False)
            for ln in list(page.get_links()):
                if any(pymupdf.Rect(ln["from"]).intersects(rc) for rc in rects):
                    page.delete_link(ln)
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                                  text=pymupdf.PDF_REDACT_TEXT_REMOVE)
        deco = [pymupdf.Rect(d) + (-0.5, -0.5, 0.5, 0.5) for r in rows if r.get("changed") for d in r["seg"].get("deco_rects") or []]
        if deco:  # 밑줄·취소선 선은 지우고 글자 꾸밈으로 다시 그린다(_decorations)
            for rc in deco:
                page.add_redact_annot(rc, fill=False)
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                                  text=pymupdf.PDF_REDACT_TEXT_NONE)
            # 1.6.6: 굵은 선(획 2pt — Uber 머리글 밑줄)은 위 방식으로 지워지지 않았다('닿은 선 지우기'는 쪽 바탕 네모까지 지움).
            # 남은 선은 선 바로 위·아래의 바탕색으로 덮는다
            for rc in deco:
                try:
                    band = (rc + (0, -2.5, 0, 2.5)) & page.rect
                    pix = page.get_pixmap(clip=band, dpi=72, alpha=False)
                    if pix.width < 1 or pix.height < 3:
                        continue
                    xs = range(0, pix.width, max(1, pix.width // 8))
                    cols = [pix.pixel(x, 0) for x in xs] + [pix.pixel(x, pix.height - 1) for x in xs]
                    c = Counter(cols).most_common(1)[0][0]
                    line = [pix.pixel(x, pix.height // 2) for x in xs]
                    if sum(1 for v in line if max(abs(a - b) for a, b in zip(v, c)) > 40) < 0.5 * len(line):
                        continue  # 선이 이미 지워짐
                    page.draw_rect(rc + (-0.8, -0.9, 0.8, 0.9), color=None, fill=tuple(v / 255 for v in c[:3]), overlay=True)
                except Exception:  # noqa: BLE001
                    pass
        for r in rows:
            s = r["seg"]
            if r.get("hidden"):  # 번역 안 한 인식 글: 보이지 않는 글자 층
                fs = max(3.0, s["size"] * 0.9)
                for _ in range(6):  # 칸에 다 들어갈 때까지 글자를 줄인다(넘치면 아무것도 쓰지 않으므로)
                    try:
                        rc = page.insert_textbox(r["room"], plain(s["text"]), fontsize=fs, fontname="tlh",
                                                 fontfile=os.path.join(arch.tl_dir, "NotoSansKR-Regular.ttf"), render_mode=3)
                    except Exception:  # noqa: BLE001
                        break
                    if rc >= 0:
                        break
                    fs *= 0.8
                continue
            if s.get("ocr") and s["id"] not in cleaned:  # 그림에서 지우지 못한 글자: 바탕색으로 덮는다
                rc = (pymupdf.Rect(s["bbox"]) + (-0.6, -0.5, 0.6, 0.6)) & page.cropbox  # 둘레 선을 덮지 않게 조금만 넓힘
                page.draw_rect(rc, color=None, fill=_rgb(s["ocr"]["bg"]), overlay=True)
            if r.get("wide") is not None:  # 1.7.17: 먼저 칸 세로선 안에 맞춰 보고, 띄어쓰기 없는 긴 글처럼 안 들어가면 넓은 자리로
                tmp = pymupdf.open()
                tp = tmp.new_page(width=page.rect.width, height=page.rect.height)
                sp0, _ = tp.insert_htmlbox(r["room"], r["html"], css=r["css"], archive=arch, scale_low=0.5)
                tmp.close()
                if sp0 < 0:
                    r["room"] = r["wide"]
            spare, scale = page.insert_htmlbox(r["room"], r["html"], css=r["css"], archive=arch,
                                               scale_low=0.4 if s.get("ocr") else 0.5, rotate=r["seg"].get("rot", 0))
            if spare < 0 and not s.get("ocr"):
                # 1.7.17: 넘치면 아무것도 쓰지 않아 칸이 비었다(원문은 이미 지움) — 더 줄여서라도 쓰고 넘침으로 알린다
                spare, scale = page.insert_htmlbox(r["room"], r["html"], css=r["css"], archive=arch,
                                                   scale_low=0.25, rotate=r["seg"].get("rot", 0))
            if spare < 0 and s.get("ocr"):
                # 1.4.0: 인식한 글은 원래 글자를 이미 지웠으므로 넘친다고 비워 두면 그 자리가 빈칸이 된다 — 얼마든 줄여서라도 쓴다
                spare, scale = page.insert_htmlbox(r["room"], r["html"], css=r["css"], archive=arch,
                                                   scale_low=0, rotate=r["seg"].get("rot", 0))
            report["placed"] += 1
            if not plain(r["html"]).strip():  # 1.7.19: 일부러 비운 덩어리(덧쓰기로 대신함)는 자리·겹침 점검에 넣지 않는다
                continue
            room = pymupdf.Rect(r["room"])
            if not r["seg"].get("rot") and spare > 0:
                room.y1 = max(room.y0 + 1, room.y1 - spare)
            for oid, orc in used:
                ia = (room & orc)
                if not ia.is_empty and ia.get_area() > 0.2 * min(room.get_area(), orc.get_area()):
                    report["overlap"].append([oid, s["id"]])
            used.append((s["id"], room))
            if spare < 0:
                report["overflow"].append(r["seg"]["id"])
            elif scale < 0.97:
                report["shrunk"].append({"id": r["seg"]["id"], "scale": round(scale, 2)})
    for pno, lab in (labels or {}).items():
        if lab and 0 <= pno < len(doc):
            _draw_label(doc[pno], lab, arch)
    report["same_as_source"] = sum(1 for s in segs if s["id"] in tr and _norm(tr[s["id"]]) == _norm(s["text"]))
    doc.subset_fonts()
    return doc.tobytes(garbage=4, deflate=True), report


def page_backgrounds(data: bytes, dpi: int = 150, segs: list[dict] | None = None) -> list[bytes]:
    """쪽마다 글자를 모두 지운 그림(선·도형·사진은 남김) — Word·PPT 바탕용. 인식한 글자 자리(스캔·그림)는 바탕색으로 덮는다."""
    doc = open_doc(data)
    covers: dict[int, list] = {}
    for s in segs or []:
        if s.get("ocr"):
            covers.setdefault(s["page"] - 1, []).append(s)
    out = []
    for pno, page in enumerate(doc):
        if any(b.get("type") == 0 for b in page.get_text("dict")["blocks"]):
            for b in page.get_text("dict")["blocks"]:
                if b.get("type") == 0:
                    page.add_redact_annot(pymupdf.Rect(b["bbox"]), fill=False)
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                                  text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    cleaned = clean_images(doc, [s for ss in covers.values() for s in ss])
    for pno, page in enumerate(doc):
        for s in covers.get(pno, []):
            if s["id"] in cleaned:
                continue
            rc = (pymupdf.Rect(s["bbox"]) + (-0.6, -0.5, 0.6, 0.6)) & page.cropbox
            page.draw_rect(rc, color=None, fill=_rgb(s["ocr"]["bg"]), overlay=True)
        out.append(page.get_pixmap(dpi=dpi).tobytes("png"))
    return out
