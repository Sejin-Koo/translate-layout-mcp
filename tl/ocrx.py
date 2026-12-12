"""스캔 쪽·그림 속 글자 — 웹 읽기 서버(web-reader-mcp)의 ocr_layout 도구로 글자와 위치를 받아 덩어리로 만든다.

글자 인식은 이 서버에 두지 않는다(계정·에이전트가 같은 인식을 쓰도록 웹 읽기 서버 한 곳에 둠 — 2026-12-04 결정).
환경변수: OCR_URL(웹 읽기 서버 MCP 주소), OCR_KEY(그 서버 게이트키 — 중계 서버 내부 키). 호출자는 X-Relay-Caller로 'tl-<이 서버 호출자>'를 보낸다.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import ssl
import statistics
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pymupdf

from . import figtext

OCR_URL = os.environ.get("OCR_URL", "https://web-reader-mcp-five.vercel.app/api/mcp")
OCR_KEY = os.environ.get("OCR_KEY", "")
DPI = 200
LETTER = re.compile(r"[A-Za-zÀ-ɏͰ-ϿЀ-ӿ가-힣぀-ヿ一-鿿]")
_CTX = None
BOLD_RATIO = 1.18
DEBUG_STROKE = None  # 개발용


def configured() -> bool:
    return bool(OCR_KEY)


def _ctx():
    global _CTX
    if _CTX is None:
        ca = os.path.expanduser("~/.ccr/ca-bundle.crt")
        _CTX = ssl.create_default_context(cafile=ca) if os.path.exists(ca) else ssl.create_default_context()
    return _CTX


def call_ocr(png: bytes, engine: str = "auto", sparse: bool = False, langs=None, caller: str = "") -> dict:
    args = {"image_base64": base64.b64encode(png).decode(), "engine": engine, "sparse": sparse}
    if langs:
        args["langs"] = langs
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "ocr_layout", "arguments": args}}
    req = urllib.request.Request(f"{OCR_URL}?k={OCR_KEY}", data=json.dumps(msg).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Accept": "application/json",
                                          "X-Relay-Caller": ("tl-" + (caller or "none"))[:64]})
    with urllib.request.urlopen(req, timeout=110, context=_ctx()) as r:
        res = json.loads(r.read())
    res = res.get("result") or {}
    if res.get("isError"):
        raise RuntimeError((res.get("content") or [{}])[0].get("text", "글자 인식 오류"))
    return res.get("structuredContent") or {}


def _hex(rgb):
    return "#%02X%02X%02X" % tuple(int(max(0, min(255, c))) for c in rgb[:3])


def _colors(pix: pymupdf.Pixmap, box) -> tuple[str, str]:
    """상자 둘레(바탕색)와 상자 안에서 바탕과 가장 먼 화소들(글자색)을 견본으로 고른다."""
    x0, y0, x1, y1 = [int(v) for v in box]
    W, H = pix.width, pix.height
    x0, y0, x1, y1 = max(0, x0 - 3), max(0, y0 - 3), min(W - 1, x1 + 3), min(H - 1, y1 + 3)
    border = []
    for i in range(12):
        t = i / 11
        x = int(x0 + (x1 - x0) * t)
        y = int(y0 + (y1 - y0) * t)
        for p in ((x, y0), (x, y1), (x0, y), (x1, y)):
            border.append(pix.pixel(*p)[:3])
    bg = tuple(statistics.median(c[k] for c in border) for k in range(3))
    inner = []
    for i in range(1, 40):
        for j in range(1, 12):
            x = int(x0 + (x1 - x0) * i / 40)
            y = int(y0 + (y1 - y0) * j / 12)
            inner.append(pix.pixel(x, y)[:3])
    dist = lambda c: sum((c[k] - bg[k]) ** 2 for k in range(3))
    inner.sort(key=dist, reverse=True)
    top = inner[:max(3, len(inner) // 25)]
    fg = tuple(statistics.median(c[k] for c in top) for k in range(3))
    if dist(fg) < 1500:  # 글자가 거의 안 보이면 검정
        fg = (0, 0, 0) if sum(bg) > 380 else (255, 255, 255)
    return _hex(bg), _hex(fg)


def _split_columns(lines):
    """한 줄로 읽힌 글이 단 사이를 건너뛰면(낱말 사이가 글자 높이보다 넓게 벌어짐) 나눈다 — 2단 스캔에서 구글이 좌우 단을 한 줄로 묶는 경우.
    기준(1.3.1, 2026-12-04): 0.6×글자 높이였을 때 양쪽 맞춤 한글 본문의 넓은 낱말 사이(0.6~0.9배)까지 잘라 한 문장이 여러 덩어리로 나뉨
    (한국어 스캔 2쪽에서 구글 줄 12·8개). 1.0배로 넓히면 같은 시험 3쪽(한국어 2·영어 1)에서 단 합침 0, 쪼갠 줄 0~1개."""
    out = []
    for l in lines:
        ws = [w for w in (l.get("words") or []) if w.get("bbox")]
        if len(ws) < 2:
            out.append(l)
            continue
        ws.sort(key=lambda w: w["bbox"]["x0"])
        h = statistics.median(w["bbox"]["y1"] - w["bbox"]["y0"] for w in ws) or 1
        gaps = [ws[i + 1]["bbox"]["x0"] - ws[i]["bbox"]["x1"] for i in range(len(ws) - 1)]
        cut = max(1.0 * h, 2.5 * max(1, statistics.median(gaps)))  # 양쪽 맞춤 본문의 낱말 사이는 글자 높이의 0.9배까지(2026-12-04 실측), 단 사이는 1.5배 이상
        chunks, cur = [], [ws[0]]
        for w in ws[1:]:
            if w["bbox"]["x0"] - cur[-1]["bbox"]["x1"] > cut:
                chunks.append(cur)
                cur = []
            cur.append(w)
        chunks.append(cur)
        if len(chunks) == 1:
            out.append(l)
            continue
        for ci, c in enumerate(chunks):
            bb = {"x0": min(w["bbox"]["x0"] for w in c), "y0": min(w["bbox"]["y0"] for w in c),
                  "x1": max(w["bbox"]["x1"] for w in c), "y1": max(w["bbox"]["y1"] for w in c)}
            out.append({"bbox": bb, "text": "".join(w["text"] + (" " if w.get("sp", True) else "") for w in c).strip(), "conf": round(statistics.mean(w.get("conf") or 0 for w in c)),
                        "para": f"{l.get('para')}.{ci}", "words": c})
    return out


# 1.6.7: 줄 앞의 세로 막대 글머리(|·▌ 등)는 글이 아니라 그림이다 — 인식이 낱말 '|'로 읽으면 번역문에 '|'가 글자로 다시 찍히고
# 원래 굵은 막대는 지워져 가늘고 흐린 막대로 바뀌었다(2026-12-10 센서 카탈로그). 첫 낱말이 막대 꼴이면 줄에서 떼어 그림에 남긴다.
_BAR = set("|¦│┃▌▍▎▏ㅣ")


def _strip_bar(l):
    """가로쓰기 좌표의 줄(l)에서 맨 앞 세로 막대 낱말을 뗀다. 떼지 않으면 그대로 돌려준다."""
    ws = sorted((w for w in (l.get("words") or []) if w.get("bbox")), key=lambda w: w["bbox"]["x0"])
    if len(ws) < 2:
        return l
    w0, w1 = ws[0], ws[1]
    t = (w0.get("text") or "").strip()
    b = w0["bbox"]
    h = max(1.0, b["y1"] - b["y0"])
    if not (t in _BAR or (t in ("I", "l", "1") and (w0.get("conf") or 100) < 60)):
        return l
    if (b["x1"] - b["x0"]) > 0.6 * h or (w1["bbox"]["x0"] - b["x1"]) < 0.15 * h or not LETTER.search(w1.get("text") or ""):
        return l
    txt = (l.get("text") or "").lstrip()
    if not txt.startswith(t):
        return l
    o = dict(l)
    o["_bar"] = True  # 막대가 붙은 줄은 새 항목의 첫 줄 — 윗줄 덩어리에 잇지 않는다(_group)
    o["words"] = ws[1:]
    o["text"] = txt[len(t):].lstrip()
    o["bbox"] = {"x0": min(w["bbox"]["x0"] for w in ws[1:]), "y0": min(w["bbox"]["y0"] for w in ws[1:]),
                 "x1": max(w["bbox"]["x1"] for w in ws[1:]), "y1": max(w["bbox"]["y1"] for w in ws[1:])}
    return o


# ---- 글 방향(1.4.0, 2026-12-04): 구글 인식이 준 줄 방향 rot(0·90·180·270)대로 '가로쓰기 좌표'로 돌려 묶고, 다시 그림 좌표로 되돌린다
# (pdfx._frame/_unframe과 같은 변환 — 읽는 방향 = x, 줄이 쌓이는 방향 = y). 그 전에는 쪽 안에서 90° 돌린 표의 세로 글을 가로 상자로 다뤄
# 번역문이 들어가지 못하고, 지운 자리만 남아 표가 통째로 비었다(스캔 표 시험).
def _fbox(b, rot):
    x0, y0, x1, y1 = b["x0"], b["y0"], b["x1"], b["y1"]
    if rot == 90:
        return {"x0": -y1, "y0": x0, "x1": -y0, "y1": x1}
    if rot == 270:
        return {"x0": y0, "y0": -x1, "x1": y1, "y1": -x0}
    if rot == 180:
        return {"x0": -x1, "y0": -y1, "x1": -x0, "y1": -y0}
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1}


def _ubox(f, rot):
    X0, Y0, X1, Y1 = f["x0"], f["y0"], f["x1"], f["y1"]
    if rot == 90:
        return {"x0": Y0, "y0": -X1, "x1": Y1, "y1": -X0}
    if rot == 270:
        return {"x0": -Y1, "y0": X0, "x1": -Y0, "y1": X1}
    if rot == 180:
        return {"x0": -X1, "y0": -Y1, "x1": -X0, "y1": -Y0}
    return {"x0": X0, "y0": Y0, "x1": X1, "y1": Y1}


def _to_frame(l, rot):
    o = dict(l)
    o["bbox"] = _fbox(l["bbox"], rot)
    o["words"] = [dict(w, bbox=_fbox(w["bbox"], rot)) for w in (l.get("words") or []) if w.get("bbox")]
    return o


def _outlier(gaps, k, lh=0.0):
    """줄 안 k번째 낱말 사이가 다른 사이들보다 확연히 넓은가(나머지 중앙값의 2배 초과). 사이가 하나뿐이면 참.
    구글은 쉼표·괄호와 한국어 조사('원저자|와')를 따로 낱말로 떼어 사이가 0~5화소인 것이 많아, 그런 사이(줄 높이의 15% 미만)는
    중앙값에서 뺀다 — 빼지 않으면 보통 띄어쓰기가 '벌어진 틈'으로 잡혀 본문 줄이 잘렸다(1.4.0)."""
    rest = sorted(g for i, g in enumerate(gaps) if i != k and g >= 0.15 * lh)
    return not rest or gaps[k] > 2.0 * max(1.0, rest[len(rest) // 2])


def _crossed(pool, pws, l, bx0, bx1) -> bool:
    """[bx0, bx1] 사이(자르려는 틈)를 바로 위아래 줄(줄 높이 2.5배 안)의 낱말이 가로지르는가 — 본문(양쪽 맞춤·제목)에서는
    이웃 줄의 낱말이 그 틈을 덮고, 표의 열 사이는 위아래로 비어 있다(1.4.0: 본문 줄이 둘로 잘리던 것을 막음)."""
    b = l["bbox"]
    lh = b["y1"] - b["y0"]
    yc = (b["y0"] + b["y1"]) / 2
    e = 0.1 * lh
    for o, wl in zip(pool, pws):
        if o is l:
            continue
        ob = o["bbox"]
        if abs((ob["y0"] + ob["y1"]) / 2 - yc) > 2.5 * lh or ob["x1"] <= bx0 or ob["x0"] >= bx1:
            continue
        # 표 제목처럼 이 줄보다 훨씬 넓게 뻗은 줄은 이웃 줄로 보지 않는다(같은 글 묶음의 이웃 줄은 가로 범위가 엇비슷하다)
        if min(ob["x1"], b["x1"]) - max(ob["x0"], b["x0"]) < 0.5 * (ob["x1"] - ob["x0"]):
            continue
        # 오른쪽 열 시작과 거의 같은 곳(줄 높이 절반 안)에서 시작하는 낱말은 같은 열의 시작이라 가로지름이 아니다
        if any(w["bbox"]["x0"] < bx1 - 0.5 * lh and w["bbox"]["x1"] > bx0 + e for w in wl):
            return True
    return False


def _split_gutters(lines, support=None):
    """표 열 경계(1.4.0): 한 줄 안의 낱말 사이가 벌어진 곳이 다른 줄들의 '열 시작'과 같은 x에 있으면 열 경계로 보고 자른다.
    열 시작 = 줄 안에서 앞 낱말과 글자 높이의 0.8배 넘게 떨어진 낱말, 또는 같은 높이의 왼쪽에 다른 줄이 있는 줄의 첫 낱말
    (표의 둘째 열부터는 왼쪽 칸이 있고, 본문 줄의 첫 낱말은 왼쪽이 비어 있다). 그 전에는 좁은 열 사이(글자 높이 이하)를
    한 줄로 읽어 '1차 결과+참고문헌'처럼 이웃 칸이 한 덩어리가 됐다."""
    if len(lines) < 4:
        return lines
    hs = sorted(w["bbox"]["y1"] - w["bbox"]["y0"] for l in lines for w in (l.get("words") or []) if w.get("bbox"))
    if not hs:
        return lines
    h = hs[len(hs) // 2] or 1
    ws = [sorted((w for w in (l.get("words") or []) if w.get("bbox")), key=lambda w: w["bbox"]["x0"]) for l in lines]
    # 열 시작은 숫자뿐인 줄(표의 N·금액 칸 — 번역 대상이 아니라 lines에는 없음)까지 넣어서 찾는다(support)
    pool = list(lines) + [l for l in (support or []) if all(l is not x for x in lines)]
    pws = [sorted((w for w in (l.get("words") or []) if w.get("bbox")), key=lambda w: w["bbox"]["x0"]) for l in pool]
    starts = []  # (x, y 가운데, 줄 번호)
    for i, (l, wl) in enumerate(zip(pool, pws)):
        if not wl:
            continue
        b = l["bbox"]
        left = any(j != i and min(b["y1"], o["bbox"]["y1"]) - max(b["y0"], o["bbox"]["y0"]) > 0.5 * (b["y1"] - b["y0"])
                   and o["bbox"]["x1"] < wl[0]["bbox"]["x0"] for j, o in enumerate(pool))
        if left:
            starts.append((wl[0]["bbox"]["x0"], (b["y0"] + b["y1"]) / 2, i))
        gl = [wl[k]["bbox"]["x0"] - wl[k - 1]["bbox"]["x1"] for k in range(1, len(wl))]
        for k in range(1, len(wl)):
            if gl[k - 1] > 0.8 * h and _outlier(gl, k - 1, b["y1"] - b["y0"]):
                starts.append((wl[k]["bbox"]["x0"], (b["y0"] + b["y1"]) / 2, i))
    out = []
    for i, (l, wl) in enumerate(zip(lines, ws)):
        if len(wl) < 2:
            out.append(l)
            continue
        yc = (l["bbox"]["y0"] + l["bbox"]["y1"]) / 2
        gl = [wl[k]["bbox"]["x0"] - wl[k - 1]["bbox"]["x1"] for k in range(1, len(wl))]
        chunks, cur = [], [wl[0]]
        for k in range(1, len(wl)):
            x = wl[k]["bbox"]["x0"]
            gap = gl[k - 1]
            if gap <= 0.4 * h or not _outlier(gl, k - 1, l["bbox"]["y1"] - l["bbox"]["y0"]):  # 양쪽 맞춤 본문처럼 낱말 사이가 고르게 넓은 줄은 자르지 않는다
                cur.append(wl[k])
                continue
            sup = {j for (sx, sy, j) in starts if j != i and abs(sx - x) <= 0.6 * h and abs(sy - yc) <= 30 * h}
            if len(sup) >= 2 and not _crossed(pool, pws, l, wl[k - 1]["bbox"]["x1"], x):
                chunks.append(cur)
                cur = []
            cur.append(wl[k])
        chunks.append(cur)
        if len(chunks) == 1:
            out.append(l)
            continue
        for ci, c in enumerate(chunks):
            bb = {"x0": min(w["bbox"]["x0"] for w in c), "y0": min(w["bbox"]["y0"] for w in c),
                  "x1": max(w["bbox"]["x1"] for w in c), "y1": max(w["bbox"]["y1"] for w in c)}
            out.append(dict(l, bbox=bb, words=c, para=f"{l.get('para')}.g{ci}",
                            text="".join(w["text"] + (" " if w.get("sp", True) else "") for w in c).strip(),
                            conf=round(statistics.mean(w.get("conf") or 0 for w in c))))
    return out


def _cont(upl, lowl) -> bool:
    """아랫줄이 윗줄에 이어지는 줄로 보이는가 — 칸 안에서 줄이 바뀌면 윗줄이 대개 더 길다. 윗줄이 아랫줄 폭의 절반도 안 되면
    ('편집' 아래 'Bettina Platt,', 제목 아래 본문) 항목 이름·제목으로 보고 잇지 않는다. 다만 아랫줄 첫 낱말이 길어 윗줄에
    들어갈 수 없었던 경우('GLP-1R (selective);' 아래 'circumventricular-organ-mediated …')는 이어지는 줄이다."""
    up, low = upl["bbox"], lowl["bbox"]
    uw, lw = up["x1"] - up["x0"], low["x1"] - low["x0"]
    if uw >= 0.5 * lw:
        return True
    ws = sorted((w for w in (lowl.get("words") or []) if w.get("bbox")), key=lambda w: w["bbox"]["x0"])
    if not ws:
        return False
    fw = ws[0]["bbox"]["x1"] - ws[0]["bbox"]["x0"]
    for a, b in zip(ws, ws[1:]):  # 붙어 있는 조각(하이픈·괄호로 갈린 낱말)은 한 낱말로
        if b["bbox"]["x0"] - a["bbox"]["x1"] > 0.15 * (low["y1"] - low["y0"]):
            break
        fw = b["bbox"]["x1"] - ws[0]["bbox"]["x0"]
    return uw + 0.3 * (up["y1"] - up["y0"]) + fw > 0.97 * lw


def _gap_cap(upl, lowl) -> float:
    """좁은 칸에서 위아래 두 줄을 한 칸으로 볼 줄 사이 한도(글자 높이 배수). 보통 0.75. 괄호가 줄을 넘어 이어지면
    ('MOST-ABLE (oral' / 'semaglutide)', 'Exenatide-PD' / '(exenatide)') 같은 칸이 확실하므로 1.0까지(1.5.6) —
    한도만 1.0으로 넓히면 줄 간격이 넓은 표에서 다른 행의 칸이 합쳐졌다(시험 6쪽에서 6칸)."""
    u, lo = upl["text"].strip(), lowl["text"].strip()
    if u.count("(") > u.count(")") or (lo.startswith("(") and lo.endswith(")")):
        return 1.0
    return 0.75


SCAN_BOLD = 1.2


def _mark_bold(segs) -> None:
    """스캔 글의 굵기(1.5.7): 같은 쪽·같은 크기(±15%) 글 5개 이상 가운데 획 두께가 아래 사분위(보통 글씨)의 1.2배 이상이면 굵게.
    크기가 같은 글끼리만 견준다 — 획 두께÷줄 높이를 쪽 전체와 견주면 굵은 행과 보통 행이 겹쳤다. 견줄 글이 없는 제목은 판정하지 않는다.
    채점(원문 글꼴이 있는 재무표 3쪽, 88덩어리 중 굵은 글 29): 맞게 굵게 21, 잘못 굵게 0, 놓침 8."""
    rows = [s for s in segs if s.get("_tk")]
    for s in rows:
        grp = sorted(o["_tk"] for o in rows if abs(o["size"] - s["size"]) <= 0.15 * s["size"])
        if len(grp) >= 5 and s["_tk"] >= SCAN_BOLD * grp[len(grp) // 4]:
            s["bold"] = True
    _style_bold(segs)
    for s in segs:
        s.pop("_tk", None)


def _row_mate(l, sup):
    """이 줄과 같은 높이의 오른쪽에 있는 숫자뿐인 줄(표의 같은 행 숫자 칸) — 없으면 None."""
    b = l["bbox"]
    for s in sup or []:
        sb = s["bbox"]
        if sb["x0"] >= b["x1"] and b["y0"] <= (sb["y0"] + sb["y1"]) / 2 <= b["y1"]:
            return s
    return None


def _rows_apart(upl, lowl, sup) -> bool:
    """두 줄이 표의 서로 다른 행인가 — 각 줄 오른쪽에 저마다 다른 숫자 칸이 있다(1.5.5, 2026-12-05).
    행 사이에 선이 없는 재무표의 항목 이름('현금 등*' / '매출채권' / '재고자산' …)이 왼쪽이 맞고 줄 간격이 일정해 한 문단으로 묶였다."""
    if not sup:
        return False
    a, c = _row_mate(upl, sup), _row_mate(lowl, sup)
    return a is not None and c is not None and a is not c


def _group(lines, sparse, wf=None, sup=None):
    """줄 → 덩어리: 같은 문단 번호이고 위아래로 붙어 있으며 가로로 겹치는 줄끼리.
    1.4.0: 표 칸처럼 좁은 줄은 문단 번호가 달라도 바로 아래에 왼쪽을 맞춰 붙어 있으면(줄 사이 글자 높이의 0.75배 미만) 같은 칸으로 묶는다
    — 구글은 칸 안의 두 줄('MOST-ABLE (경구' / '세마글루타이드)')을 다른 문단으로 주는 일이 많다."""
    out = []
    for l in lines:
        b = l["bbox"]
        h = b["y1"] - b["y0"]
        hit = None
        for g in ([] if l.get("_bar") else reversed(out)):
            gb = g["box"]
            last = g["lines"][-1]["bbox"]
            ov = min(gb[2], b["x1"]) - max(gb[0], b["x0"])
            gap = b["y0"] - last["y1"]
            if _rows_apart(g["lines"][-1], l, sup):
                continue
            if g["para"] == l.get("para") and ov > 0 and -0.3 * h < gap < (0.9 if sparse else 1.2) * h:
                hit = g
                break
            narrow = wf and max(gb[2] - gb[0], b["x1"] - b["x0"]) < 0.4 * wf
            if (not sparse and narrow and ov > 0 and abs(b["x0"] - last["x0"]) < 0.6 * h
                    and -0.3 * h < gap < _gap_cap(g["lines"][-1], l) * h and _cont(g["lines"][-1], l)):
                hit = g
                break
        if hit is None:
            out.append({"para": l.get("para"), "lines": [l], "box": [b["x0"], b["y0"], b["x1"], b["y1"]]})
        else:
            hit["lines"].append(l)
            gb = hit["box"]
            hit["box"] = [min(gb[0], b["x0"]), min(gb[1], b["y0"]), max(gb[2], b["x1"]), max(gb[3], b["y1"])]
    if sparse or not wf:
        return out
    # 1.4.0: 표 칸의 둘째 줄이 다른 문단 번호로 먼저 처리돼 따로 남은 경우 — 위아래로 바로 붙고 왼쪽이 맞는 좁은 덩어리끼리 합친다
    merged = True
    while merged:
        merged = False
        out.sort(key=lambda g: (g["box"][1], g["box"][0]))
        for a in out:
            for b in out:
                if a is b or min(b["lines"], key=lambda l: l["bbox"]["y0"]).get("_bar"):
                    continue
                A, B = a["box"], b["box"]
                h = min(l["bbox"]["y1"] - l["bbox"]["y0"] for l in a["lines"] + b["lines"])
                gap = B[1] - A[3]
                if (max(A[2] - A[0], B[2] - B[0]) < 0.4 * wf and min(A[2], B[2]) - max(A[0], B[0]) > 0
                        and abs(A[0] - B[0]) < 0.6 * h
                        and -0.3 * h < gap < _gap_cap(max(a["lines"], key=lambda l: l["bbox"]["y1"]),
                                                      min(b["lines"], key=lambda l: l["bbox"]["y0"])) * h
                        and not _rows_apart(max(a["lines"], key=lambda l: l["bbox"]["y1"]),
                                            min(b["lines"], key=lambda l: l["bbox"]["y0"]), sup)
                        and _cont(max(a["lines"], key=lambda l: l["bbox"]["y1"]),
                                  min(b["lines"], key=lambda l: l["bbox"]["y0"]))):
                    a["lines"] += b["lines"]
                    a["box"] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])]
                    out.remove(b)
                    merged = True
                    break
            if merged:
                break
    return out


_DESC = re.compile(r"[gjpqyQ,;()\[\]{}|@$]")
_ASC = re.compile(r"[A-Z0-9bdfhklt/&→%#!?]")
_HANGUL = re.compile(r"[가-힣]")


_BOX = re.compile("[☐☑☒□■▢]")


def _em(text: str, h: float) -> float:
    """인식 줄 상자 높이(글자 잉크 높이) → 글자 크기(em). 내림자(g·p·y·괄호)·올림자(대문자·b·d·숫자) 유무로 잉크가 em의 몇 배인지 다르다."""
    if _HANGUL.search(text):
        return h / 0.9
    if _BOX.search(text):  # 1.6.5: 서식 확인란(☐)은 글자보다 높아 줄 상자가 커진다 — 1099-B '☐ Corrected'가 14pt로 재였다(본래 7pt)
        return h / 1.15
    d, a = bool(_DESC.search(text)), bool(_ASC.search(text))
    if d and a:
        return h / 0.98
    if a:
        return h / 0.75
    if d:
        return h / 0.78
    return h / 0.56


def _join(texts):
    """도형 안 줄을 한 문장으로 — 줄 끝 하이픈(Anti-neuro- / inflammatory)은 붙여 쓴다."""
    out = ""
    for t in texts:
        t = t.strip()
        if not out:
            out = t
        elif out.endswith("-") and t[:1].isalpha():
            out += t
        else:
            out += " " + t
    return out


_BUL = "•◦▪‣∙●⚫♦◆◇■□▸►➢➤✓✔○"
# 1.7.24: 줄 앞 항목 표시 — 글머리 기호, 대시, 로마 숫자·숫자·영문자 번호. 인식기는 ♦를 '+'·'⚫'로 읽는다(임상 논문 흐름도)
_MARK = re.compile(r"^(?:[" + _BUL + r"](?:\s|$)|\+\s|[-–—]\s?(?=\S)|\(\s?(?:[ivxIVX]{1,4}|\d{1,2}|[a-z])\s?\)\s?|(?:[ivxIVX]{1,4}|\d{1,2}|[a-z])[.)]\s)")
_OPEN_END = re.compile(r"(?:[,;:/&+-]|\b(?:and|or|of|the|with|to|for|in|on|at|by|from|as|a|an))\s*$", re.I)  # 줄이 이어지는 끝('functional and')
_GLYPH = re.compile(r"^(?:[" + _BUL + r"]|\+)\s*")


def _fig_list(it):
    """도형 안 글이 목록이면 항목마다 줄을 나눈 글을, 아니면 None.
    1.6.5: 인식기는 글머리(•)를 따로 떨어진 작은 글로 주는데, 위아래 순서로만 늘어놓으면 '(n = 83) •'처럼 항목 뒤에 붙거나 빠졌다
    (2026-12-09 임상 논문 흐름도 '제외' 상자). 글머리 높이를 줄에 맞춰 붙이고, 글머리가 빠진 줄도 같은 들여쓰기면 항목으로 본다.
    1.7.24: 대시('-recruitment rate')·로마 숫자('(i) Age …')·숫자 번호 줄과 '+'·'⚫'로 읽힌 글머리도 항목으로 보아 줄을 지킨다 —
    한 문단으로 이어져 번역문의 선정 기준 (i)~(v)·결과변수 목록이 뭉쳤다(2026-12-12 임상 논문 그림 1). 항목 표시가 없는 제목 줄
    ('Inclusion Criteria', 'Analysed at 1 year …')은 제 줄에 두되 글머리를 붙이지 않는다.
    소문자로 시작하는 표시 없는 줄은 앞 항목이 이어진 것('Completed information' / 'session (n = 207)')."""
    bul = [x for x in it if x["l"]["text"].strip() and all(ch in _BUL + " " for ch in x["l"]["text"].strip())]
    rest = [x for x in it if x not in bul]
    if not rest:
        return None
    hs = sorted(x["box"][3] - x["box"][1] for x in rest)
    h = hs[len(hs) // 2] or 1
    rows = []
    for x in sorted(rest, key=lambda x: (x["box"][1] + x["box"][3]) / 2):
        cy = (x["box"][1] + x["box"][3]) / 2
        if rows and abs(cy - rows[-1]["cy"]) < 0.5 * h:
            rows[-1]["it"].append(x)
        else:
            rows.append({"cy": cy, "it": [x]})
    if len(rows) < 2:
        return None
    for r in rows:
        r["it"].sort(key=lambda x: x["box"][0])
        r["x0"] = r["it"][0]["box"][0]
        t = " ".join(x["l"]["text"].strip() for x in r["it"])
        r["sep"] = any(abs((b["box"][1] + b["box"][3]) / 2 - r["cy"]) < 0.6 * h and b["box"][2] <= r["x0"] + 0.3 * h for b in bul)
        r["glyph"] = bool(_GLYPH.match(t)) and not t.startswith("+") or (t.startswith("+ ") and len(t) > 3)
        r["mark"] = bool(_MARK.match(t))
        r["t"] = _GLYPH.sub("", t) if r["glyph"] else t
    if not bul and sum(1 for r in rows if r["mark"]) < 2 and not any(r["glyph"] for r in rows):
        return None
    # 글머리를 따로 받은 줄의 글 시작 위치 — 글머리를 놓친 같은 들여쓰기 줄도 항목으로(1.6.5). 글머리가 줄 글에 붙어 온 줄은 그 위치가
    # 글머리 자리라 제목 줄과 같으므로 기준에 넣지 않는다
    col = [r["x0"] for r in rows if r["sep"]]
    col = sorted(col)[len(col) // 2] if col else None
    out, mx, prev = [], None, None  # mx: 바로 앞 항목 줄의 왼쪽 끝 — 그보다 들여 시작하고 줄 사이가 붙은 표시 없는 줄은 앞 항목이 줄을 넘긴 것('QoL scores'). 한 줄 띄운 줄은 글머리를 못 읽은 새 항목('Continue on …')
    for r in rows:
        bullet = r["sep"] or r["glyph"] or (col is not None and not r["mark"] and abs(r["x0"] - col) < 0.6 * h and not r["t"][:1].islower())
        gap = min(x["box"][1] for x in r["it"]) - prev if prev is not None else None
        prev = max(x["box"][3] for x in r["it"])
        if not bullet and not r["mark"] and out and (r["t"][:1].islower()
                                                     or (gap is not None and gap < 0.8 * h
                                                         and ((mx is not None and r["x0"] > mx + 0.25 * h) or _OPEN_END.search(out[-1])))):
            out[-1] += " " + r["t"]
            continue
        mx = r["x0"] if (bullet or r["mark"]) else None
        if bullet:
            out.append("• " + r["t"])
        else:
            out.append(r["t"])
    return "\n".join(out)


def _same_box(p, q) -> bool:
    """두 줄에서 찾은 도형이 같은 도형인지 — 광선이 닿은 자리가 몇 화소씩 달라도 겹침이 크면 같다."""
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
    a1 = (p[2] - p[0]) * (p[3] - p[1])
    a2 = (q[2] - q[0]) * (q[3] - q[1])
    return ix > 0.8 * min(a1, a2)


def _is_wall(a, bg, xa, xb, ya, yb) -> bool:
    return bool(_walls(a, bg, xa, xb, ya, yb))


def _walls(a, bg, xa, xb, ya, yb) -> list:
    """[xa, xb) 틈에 도형 테두리(세로 벽)가 서 있는가 — 글자 띠 [ya, yb)의 60% 넘게 찬 세로 화소열이고(둥근 모서리 상자는 곧은 부분이 띠보다 짧다), 틈 안에서 그 양옆에
    빈 화소열(20% 이하)이 있으며, 그 화소 덩어리가 띠 높이의 1.4배 넘게 위아래로 이어질 때(상자 윗변·아랫변까지 닿는 테두리).
    인식 상자가 글자를 조금 덜 감싸 틈에 들어온 글자 획(M의 세로획)은 옆이 비어 있지 않거나 띠 안에서 끝난다."""
    H, W = a.shape[:2]
    xa, xb, ya, yb = max(0, int(xa)), min(W, int(xb)), max(0, int(ya)), min(H, int(yb))
    if xb - xa < 3 or yb - ya < 3:
        return []
    fr = (np.abs(a[ya:yb, xa:xb].astype(float) - bg).sum(axis=-1) > 120).mean(axis=0)
    cand = [c for c in np.flatnonzero(fr >= 0.6) if (fr[:c] <= 0.2).any() and (fr[c + 1:] <= 0.2).any()]
    if not cand:
        return []
    bh = yb - ya
    ra, rb = max(0, int(ya - 1.5 * bh)), min(H, int(yb + 1.5 * bh))
    ca, cb = max(0, xa - 2), min(W, xb + 2)
    lab = figtext._labels(np.abs(a[ra:rb, ca:cb].astype(float) - bg).sum(axis=-1) > 120)
    out = []  # 벽인 화소열의 x(배열 좌표)
    for c in cand:
        for i in set(np.unique(lab[ya - ra:yb - ra, c + xa - ca])) - {0}:
            rr = np.flatnonzero((lab == i).any(axis=1))
            if rr.max() - rr.min() + 1 > 1.4 * bh:
                out.append(xa + int(c))
                break
    return out


def _rescan_box(a, sub, x0, x1, c):
    """글 줄들(sub)을 감싸는 상자를 화소로 다시 찾는다 — 줄 묶음 바깥에서 위·아래·왼쪽·오른쪽으로 나가며 처음 만나는 테두리.
    [x0, x1]은 벽에서 자른 가로 범위, c는 잘못 찾은 큰 네모(찾지 못한 쪽의 대신 값). 돌려주는 값은 테두리 안쪽(3화소 들임)."""
    H, W = a.shape[:2]
    bg = sub[0]["bg"]
    ux0 = min(x["box"][0] for x in sub); uy0 = min(x["box"][1] for x in sub)
    ux1 = max(x["box"][2] for x in sub); uy1 = max(x["box"][3] for x in sub)
    yc = int((uy0 + uy1) / 2)

    def far(y, xx):
        return float(np.abs(a[y, xx].astype(float) - bg).sum()) > 120

    def run(start, stop, step, fixed, horiz):
        k = int(start)
        while (k >= stop) if step < 0 else (k <= stop):
            if 0 <= k < (W if horiz else H) and (far(fixed, k) if horiz else far(k, fixed)):
                return k
            k += step
        return None
    lft = run(ux0 - 1, max(0, x0 - 4), -1, yc, True)
    rgt = run(ux1 + 1, min(W - 1, x1 + 4), 1, yc, True)
    tops, bots = [], []
    for fx in (0.25, 0.5, 0.75):
        xx = int(ux0 + fx * (ux1 - ux0))
        t = run(uy0 - 1, max(0, c[1] - 0.5 * (uy1 - uy0)), -1, xx, False)
        b = run(uy1 + 1, min(H - 1, c[3] + 0.5 * (uy1 - uy0)), 1, xx, False)
        if t is not None:
            tops.append(t)
        if b is not None:
            bots.append(b)
    L = (lft if lft is not None else x0) + 3
    R = (rgt if rgt is not None else x1) - 3
    T = (max(tops) if tops else c[1]) + 3  # 가장 안쪽(글에 가까운) 테두리
    B = (min(bots) if bots else c[3]) - 3
    if R - L < 4 or B - T < 4:
        return (x0, c[1], x1, c[3], c[4])
    return (L, T, R, B, c[4])


def _wall_split(a, lines, fx, fy):
    """1.7.3: 낱말 사이에 도형 테두리(세로 벽)가 서 있으면 그 자리에서 줄을 나눈다. 인식기는 나란히 붙은 두 상자의 글을
    한 줄로 읽기도 해('Automatic optimization' 상자 + 오른쪽 'AutoPrompt; RLPrompt; …' 상자), 두 상자를 덮는 한 덩어리가 되어
    번역문이 두 상자와 테두리 위에 걸쳐 쓰였다(2026-12-10 영어 논문 그림 5). 벽 = 두 낱말이 함께 차지한 글자 띠의 80% 넘게 찬 세로 화소열 — 틈 안에서 양옆이 비어 있고, 위아래로 띠 높이의 1.4배 넘게 이어지는 덩어리(상자 테두리)여야 한다."""
    H, W = a.shape[:2]
    out = []
    for l in lines:
        ws = sorted((w for w in (l.get("words") or []) if w.get("bbox")), key=lambda w: w["bbox"]["x0"])
        if len(ws) < 2:
            out.append(l)
            continue
        b = l["bbox"]
        y0, y1 = b["y0"] * fy, b["y1"] * fy
        h = max(1.0, y1 - y0)
        if (b["x1"] - b["x0"]) * fx < 1.5 * h:  # 세로로 쓴 줄은 건너뛴다
            out.append(l)
            continue
        bg = figtext.ring_bg(a, (b["x0"] * fx, y0, b["x1"] * fx, y1))
        chunks, cur = [], [ws[0]]
        for p, q in zip(ws, ws[1:]):
            xa, xb = int(np.floor(p["bbox"]["x1"] * fx)), int(np.ceil(q["bbox"]["x0"] * fx))
            # 두 낱말이 함께 차지한 높이(글자 띠)만 본다 — 줄 상자는 위아래로 넓고, 둥근 상자 테두리는 모서리가 굽어 띠 안쪽만 곧다
            ya = max(0, int(round(max(p["bbox"]["y0"], q["bbox"]["y0"]) * fy)))
            yb = min(H, int(round(min(p["bbox"]["y1"], q["bbox"]["y1"]) * fy)))
            wall = _is_wall(a, bg, xa, xb, ya, yb)
            if wall:
                chunks.append(cur)
                cur = []
            cur.append(q)
        chunks.append(cur)
        if len(chunks) == 1:
            out.append(l)
            continue
        for ci, c in enumerate(chunks):
            bb = {"x0": min(w["bbox"]["x0"] for w in c), "y0": min(w["bbox"]["y0"] for w in c),
                  "x1": max(w["bbox"]["x1"] for w in c), "y1": max(w["bbox"]["y1"] for w in c)}
            out.append(dict(l, bbox=bb, words=c, para=f"{l.get('para')}.w{ci}",
                            text="".join(w["text"] + (" " if w.get("sp", True) else "") for w in c).strip(),
                            conf=round(statistics.mean(w.get("conf") or 0 for w in c))))
    return out


DEBUG_CONT = None


def _thin_lines(m: np.ndarray, axis: int, th: float) -> np.ndarray:
    """1.7.23: 칸을 가로지르는 '가는' 선 줄만(연속 두께 th 이하) — 굵은 막대(색칠한 기간 막대)는 선이 아니라 내용이다."""
    full = m.mean(axis=1 - axis) > 0.6 if m.size else np.zeros(0, bool)
    out = np.zeros(full.shape, bool)
    i, n = 0, len(full)
    while i < n:
        if full[i]:
            j = i
            while j < n and full[j]:
                j += 1
            if j - i <= th:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _cont_check(a, groups) -> None:
    """1.7.23: 찾은 도형 안의 잉크 85% 이상이 그 덩어리 글 줄 자리(둘레 포함)에 있어야 글 상자로 본다. 아니면 도형을 버린다(도형 없는 글로 묶음).
    번역문을 넣을 때 도형 안쪽을 통째로 지우므로, 세로 눈금선·막대 끝이 우연히 네 변을 이룬 큰 네모를 글 상자로 잡으면 그 안의
    막대·눈금·체크 표시가 함께 지워졌다(2026-12-12 영어 임상 논문 그림 2 일정표 — 'months' 한 낱말이 오른쪽 막대 영역 전체를,
    '6 weeks ✓'가 표 머리칸과 아래 체크 칸을 지움)."""
    H, W = a.shape[:2]
    for g in list(groups):
        c = g.get("cont")
        if not c or g.get("checked"):
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in c[:4]]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 4 or y1 - y0 < 3:
            continue
        it = g["items"]
        lh = statistics.median(x["box"][3] - x["box"][1] for x in it)
        th = max(3.0, 0.25 * lh)
        if c[4] != "rect":  # 둥근 도형이라고 본 것 안에서 줄 사이가 크게 떨어졌으면(표 머리칸 글과 아래 칸 체크 표시) 도형이 아니다
            ys = sorted(it, key=lambda x: x["box"][1])
            if any(q["box"][1] - p["box"][3] > 2.5 * lh for p, q in zip(ys, ys[1:])):
                groups.remove(g)
                for x in it:
                    x["cont"] = None
                continue
        bg = np.asarray(it[0]["bg"], float)
        sub = np.abs(a[y0:y1, x0:x1, :3].astype(float) - bg).sum(axis=-1) > 60
        if not sub.size:
            continue
        if c[4] != "rect":  # 원·둥근 도형은 타원 안쪽(반지름 90%)만 본다 — 네 귀퉁이는 도형 밖
            yy, xx = np.ogrid[:sub.shape[0], :sub.shape[1]]
            ry, rx = max(1.0, sub.shape[0] / 2), max(1.0, sub.shape[1] / 2)
            sub &= ((yy + 0.5 - ry) / ry) ** 2 + ((xx + 0.5 - rx) / rx) ** 2 <= 0.81
        e = max(2, int(th))  # 테두리 바로 안쪽 띠는 보지 않는다(테두리 번짐)
        sub[:e, :] = False
        sub[-e:, :] = False
        sub[:, :e] = False
        sub[:, -e:] = False
        sub[_thin_lines(sub, 0, th), :] = False
        sub[:, _thin_lines(sub, 1, th)] = False
        tot = int(sub.sum())
        if tot < 20:
            continue
        cov = np.zeros(sub.shape, bool)
        for x in it:
            b = x["box"]
            h = max(2.0, b[3] - b[1])
            ya, yb = max(0, int(b[1] - 0.5 * h) - y0), max(0, int(np.ceil(b[3] + 0.5 * h)) - y0)
            xa, xb = max(0, int(b[0] - 1.5 * h) - x0), max(0, int(np.ceil(b[2] + 1.5 * h)) - x0)
            cov[ya:yb, xa:xb] = True
        if DEBUG_CONT is not None:
            DEBUG_CONT.append(([round(v) for v in c[:4]], c[4], tot, int((sub & cov).sum()), [x["l"]["text"][:20] for x in it]))
        if (sub & cov).sum() >= 0.85 * tot:
            continue
        groups.remove(g)
        for x in it:
            x["cont"] = None


def _box_merge(a, L, groups, W, H) -> None:
    """1.7.20: 그림 속 네모 칸(위아래 가로선·좌우 세로선)마다, 칸 안 글자 잉크의 대부분이 인식 줄 자리에 있으면 그 칸의 줄을 한 덩어리로
    묶고 칸 안쪽 전체를 도형으로 잡는다 — 번역문을 넣을 때 칸 안쪽을 통째로 지우므로 인식이 빠뜨린 글자('の' 등)가 남지 않는다.
    한 칸의 글이 두세 덩어리로 갈려 'による'·'される' 같은 원문 조각이 남았다(2026-12-12 일본어 논문 그림 1 — 34칸 중 10칸).
    칸 안에 인식 못 한 글이 많으면(범례의 '過剰結線'처럼) 묶지 않는다 — 통째로 지우면 그 글이 사라진다."""
    try:
        from . import rects as _rects
        gray = a[:, :, :3].astype(np.float32).mean(axis=2)
        dark = gray < 170
        for x0, y0, x1, y1 in _rects.find_rects(gray):
            if (x1 - x0) > 0.8 * W and (y1 - y0) > 0.8 * H:
                continue  # 그림 틀
            inside = [x for x in L if x0 <= (x["box"][0] + x["box"][2]) / 2 <= x1 and y0 <= (x["box"][1] + x["box"][3]) / 2 <= y1]
            if not inside:
                continue
            ids = {id(x) for x in inside}
            gs = [g for g in groups if any(id(i) in ids for i in g["items"])]
            if any(any(id(i) not in ids for i in g["items"]) for g in gs):
                continue  # 칸 밖 줄과 묶인 덩어리는 건드리지 않는다
            def _edge(xs, ys):  # 가장자리에서 안쪽으로 테두리 두께만큼(진한 화소가 끝나는 곳까지, 최대 12화소)
                k = 0
                for xx, yy in zip(xs, ys):
                    if 0 <= yy < H and 0 <= xx < W and dark[yy, xx]:
                        k += 1
                    else:
                        break
                return k + 1
            mx, my = (x0 + x1) // 2, (y0 + y1) // 2
            ix0 = x0 + _edge(range(x0, x0 + 12), [my] * 12)
            ix1 = x1 - _edge(range(x1 - 1, x1 - 13, -1), [my] * 12)
            iy0 = y0 + _edge([mx] * 12, range(y0, y0 + 12))
            iy1 = y1 - _edge([mx] * 12, range(y1 - 1, y1 - 13, -1))
            if ix1 - ix0 < 4 or iy1 - iy0 < 3:
                continue
            sub = dark[iy0:iy1, ix0:ix1].copy()
            sub[sub.mean(axis=1) > 0.6, :] = False  # 칸을 가로지르는 선
            sub[:, sub.mean(axis=0) > 0.6] = False
            tot = int(sub.sum())
            if tot == 0:
                continue
            cov = np.zeros(sub.shape, bool)
            base = np.zeros(sub.shape, bool)
            for x in inside:
                b = x["box"]
                h = max(2.0, b[3] - b[1])
                m = 0.35 * h
                ya, yb = max(0, int(b[1] - m) - iy0), max(0, int(np.ceil(b[3] + m)) - iy0)
                xa, xb = max(0, int(b[0] - m) - ix0), max(0, int(np.ceil(b[2] + m)) - ix0)
                base[ya:yb, xa:xb] = True
                # 같은 줄 높이에서 인식이 빠뜨린 글자(글자 높이만큼 잉크가 찬 세로줄)가 이어지면 그 줄의 글로 본다 — 선(한두 화소)은 아니다
                band = sub[max(0, int(b[1]) - iy0):max(0, int(np.ceil(b[3])) - iy0), :]
                if band.size:
                    tc = band.sum(axis=0) >= max(2, 0.2 * h)
                    gap = int(1.2 * h)
                    for step, start in ((1, xb), (-1, xa - 1)):
                        xx, miss, last = start, 0, None
                        while 0 <= xx < sub.shape[1] and miss <= gap:
                            if tc[xx]:
                                last, miss = xx, 0
                            else:
                                miss += 1
                            xx += step
                        if last is not None:
                            lo, hi = (xb, last + 1) if step == 1 else (last, xa)
                            cov[ya:yb, lo:hi] = True
                cov[ya:yb, xa:xb] = True
            if (sub & cov).sum() < 0.8 * tot:
                continue
            got = (sub & base).sum()
            partial = (sub & cov).sum() - got > 0.15 * tot  # 인식이 칸 글의 일부만 읽음
            for g in gs:
                groups.remove(g)
            c = (ix0, iy0, ix1, iy1, "rect")
            for x in inside:
                x["cont"] = c
            groups.append({"cont": c, "items": inside, "partial": bool(partial)})
    except Exception:  # noqa: BLE001
        return


def _figure_segments(page, pno, layout, clip, pix, kind, lines, start_n):
    """그림 속 글자 → 덩어리. 같은 도형(테두리 상자·원) 안의 줄은 한 덩어리로 묶고 도형 안쪽 전체를 자리로 쓴다."""
    a = figtext.to_array(pix)
    Wl = layout.get("width") or pix.width
    Hl = layout.get("height") or pix.height
    fx, fy = pix.width / Wl, pix.height / Hl
    sx, sy = clip.width / pix.width, clip.height / pix.height  # 화소 → pt
    der = page.derotation_matrix
    H, W = a.shape[:2]
    lines = _wall_split(a, lines, fx, fy)

    def to_page(b):
        r = pymupdf.Rect(clip.x0 + b[0] * sx, clip.y0 + b[1] * sy, clip.x0 + b[2] * sx, clip.y0 + b[3] * sy) * der
        r.normalize()
        return r

    L = []
    busy = np.zeros((H, W), bool)
    for l in lines:
        b = l["bbox"]
        box = (b["x0"] * fx, b["y0"] * fy, b["x1"] * fx, b["y1"] * fy)
        L.append({"l": l, "box": box})
        m = 0.3 * (box[3] - box[1])  # 글자 번짐·인식 상자 밖으로 나온 획까지(위아래로만 넉넉히 — 옆은 도형 테두리가 붙어 있을 수 있음)
        busy[max(0, int(box[1] - m)):int(np.ceil(box[3] + m)), max(0, int(box[0] - 1)):int(np.ceil(box[2] + 1))] = True
    for x in L:
        x["bg"] = figtext.ring_bg(a, x["box"])
        x["fg"] = figtext.fg_color(a, x["box"], x["bg"])
        x["ink"] = figtext.stroke(a, x["box"], x["bg"], x["fg"])
        x["cont"] = figtext.find_box(a, x["box"], x["bg"], busy)
    inks = sorted(x["ink"] for x in L)
    ink_med = inks[len(inks) // 2] if inks else 0
    groups = []
    for x in sorted(L, key=lambda x: (x["box"][1], x["box"][0])):
        c = x["cont"]
        if c:
            g = next((g for g in groups if g["cont"] and _same_box(g["cont"], c)), None)
            if g:
                g["items"].append(x)
                continue
            groups.append({"cont": c, "items": [x]})
    for x in L:  # 상자를 못 찾은 줄도 중심이 이미 찾은 도형 안에 있으면 그 도형으로
        if not x["cont"]:
            cx, cy = (x["box"][0] + x["box"][2]) / 2, (x["box"][1] + x["box"][3]) / 2
            for g in groups:
                c = g["cont"]
                if c[0] - 2 <= cx <= c[2] + 2 and c[1] - 2 <= cy <= c[3] + 2:
                    x["cont"] = c
                    g["items"].append(x)
                    break
    # 1.7.7: 한 도형으로 묶인 줄 가운데 같은 높이에서 세로 벽(도형 테두리)을 사이에 둔 줄이 있으면 도형을 잘못 찾은 것이다 —
    # 둥근 모서리·옅은 테두리를 광선이 지나쳐 나란히 붙은 두 상자를 감싸는 큰 네모를 도형으로 잡았고, 두 상자의 글이 한 덩어리가
    # 되고 도형 안쪽을 지울 때 가운데 테두리까지 지워졌다(2026-12-11 영어 논문 그림 5 'Automatic optimization'·'AutoPrompt; …').
    # 1.7.8: 그 네모를 벽 자리에서 잘라 상자마다 따로 묶는다(1.7.7은 묶음을 풀어 도형 없는 글로 두어, 번역문 자리가 옆 테두리까지 넓어지고 덮개가 상자 윗변·아랫변을 가렸다)
    for g in list(groups):
        it = sorted(g["items"], key=lambda x: x["box"][0])
        cuts = []  # (왼쪽 상자 오른쪽 끝, 오른쪽 상자 왼쪽 끝)
        for p in it:
            for q in it:
                pb, qb = p["box"], q["box"]
                if p is q or qb[0] < pb[2]:
                    continue
                if min(pb[3], qb[3]) - max(pb[1], qb[1]) > 0.5 * min(pb[3] - pb[1], qb[3] - qb[1]):
                    # 두 줄의 바탕색으로 각각 찾는다 — 왼쪽 상자 바탕(분홍)으로 보면 오른쪽 상자의 옅은 분홍 테두리가 바탕과 비슷해 안 보인다
                    yy = (max(pb[1], qb[1]), min(pb[3], qb[3]))
                    w = _walls(a, p["bg"], pb[2], qb[0], *yy) + _walls(a, q["bg"], pb[2], qb[0], *yy)
                    if w:
                        cuts.append((min(w), max(w)))
        if not cuts:
            continue
        # 큰 네모를 벽에서 잘라 상자마다 따로 — 가운데 테두리(두 벽 사이)는 어느 상자에도 넣지 않는다
        c = g["cont"]
        xs = [c[0]]
        for l0, r0 in sorted(set(cuts)):
            xs += [l0, r0]
        xs.append(c[2])
        groups.remove(g)
        for k in range(0, len(xs), 2):
            x0, x1 = xs[k], xs[k + 1]
            sub = [x for x in it if x0 <= (x["box"][0] + x["box"][2]) / 2 <= x1]
            if not sub:
                continue
            # 1.7.10: 잘못 찾은 네모의 위아래·바깥 가장자리는 믿을 수 없다(옆 상자 테두리에 걸쳐 있음 — 1.7.9처럼 일정하게 들이면
            # 위 상자 아랫변을 자기 윗변으로 잡아 자기 윗변이 지워졌다). 글 줄 가운데에서 위·아래·바깥으로 화소를 훑어 처음 만나는
            # 테두리(바탕과 크게 다른 화소)를 상자 가장자리로 다시 잡는다
            nc = _rescan_box(a, sub, x0, x1, c)
            for x in sub:
                x["cont"] = nc
            groups.append({"cont": nc, "items": sub})
    _cont_check(a, groups)
    _box_merge(a, L, groups, W, H)
    loose = [x for x in L if not x["cont"]]
    by_id = {id(x["l"]): x for x in loose}
    for g in _group([x["l"] for x in loose], True):
        groups.append({"cont": None, "items": [by_id[id(l)] for l in g["lines"]]})
    segs, n = [], start_n
    for g in groups:
        it = sorted(g["items"], key=lambda x: (x["box"][1], x["box"][0]))
        if not any(LETTER.search(x["l"]["text"]) for x in it):  # 숫자·기호뿐인 글(인용 번호 등)은 그대로 둔다
            continue
        ub = [min(x["box"][0] for x in it), min(x["box"][1] for x in it), max(x["box"][2] for x in it), max(x["box"][3] for x in it)]
        ems = sorted(_em(x["l"]["text"], (x["box"][3] - x["box"][1]) * sy) for x in it)
        size = max(4.0, ems[(len(ems) - 1) // 2])
        main = max(it, key=lambda x: (x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]))
        bold = ink_med > 0 and statistics.median(x["ink"] for x in it) > BOLD_RATIO * ink_med
        if DEBUG_STROKE is not None:
            DEBUG_STROKE.append((pno + 1, round(statistics.median(x["ink"] for x in it) / (ink_med or 1), 2), _join(x["l"]["text"] for x in it)[:40]))
        c = g["cont"]
        if c:
            cx0, cy0, cx1, cy1, shape = c
            if shape == "rect":
                pad = max(3.0, 0.07 * min(cx1 - cx0, cy1 - cy0))
                room = (cx0 + pad, cy0 + pad, cx1 - pad, cy1 - pad)
            else:
                room = (cx0, cy0, cx1, cy1)
            mid = (cx0 + cx1) / 2
            align = "center" if all(abs((x["box"][0] + x["box"][2]) / 2 - mid) < 0.12 * (cx1 - cx0) for x in it) else "left"
        else:
            w = ub[2] - ub[0]
            left, right = figtext.free_x(a, ub, main["bg"], busy, 0.6 * w)
            cxs = [(x["box"][0] + x["box"][2]) / 2 for x in it]
            if len(it) == 1:
                align = "left" if ub[0] < 0.06 * W else "center"
            else:
                align = "center" if max(cxs) - min(cxs) < 0.04 * W else "left"
            # 줄 간격까지 들어갈 높이(인식 상자는 잉크 높이라 그대로 쓰면 글이 작게 줄어든다) — 위아래 가운데를 지킨다
            need = len(it) * size / sy * 1.3
            cy = (ub[1] + ub[3]) / 2
            ya, yb = min(ub[1], cy - need / 2), max(ub[3], cy + need / 2)
            if len(it) > 1:  # 여러 줄 글은 원래 폭 그대로(번역문도 그 폭에서 줄을 바꿔 원래 모양을 지킨다)
                room = (ub[0], ya, ub[2], yb)
            elif align == "center":
                e = 0.8 * min(left, right)
                room = (ub[0] - e, ya, ub[2] + e, yb)
            else:
                room = (ub[0], ya, ub[2] + 0.8 * right, yb)
            room = (max(0, room[0]), max(0, room[1]), min(W, room[2]), min(H, room[3]))
        lst = _fig_list(it) if c else None
        if lst and align != "center":  # 1.7.24: 가운데 맞춘 목록(선정 기준 상자)은 가운데 그대로
            align = "left"
        frot = 0
        stacked = False
        if len(it) == 1 and not c:
            # 1.8.2: 세로로 놓인 한 줄(축 이름 'user'·'user cluster' 같은 90도 돌린 글, 행렬의 세로로 쌓은 기호 'ABCDEFGH')을
            # 가로 글로 보고 상자 높이로 크기를 잡아, 돌린 글은 작게 가로로 다시 쓰이고 쌓은 기호는 39pt가 됐다(2026-12-12 답변 비교 40).
            # 돌린 글은 방향을 붙이고 상자 폭(글자 높이)으로 크기를 잡는다. 쌓은 글은 폭으로 크기를 잡아 번역문도 한 글자씩 쌓이게 한다.
            bw, bh = ub[2] - ub[0], ub[3] - ub[1]
            t0 = it[0]["l"]["text"].strip()
            nch = len(re.sub(r"\s", "", t0))
            if bh > 2.2 * bw and nch >= 2:
                lr = int(it[0]["l"].get("rot") or 0) % 360
                ws = [w for w in (it[0]["l"].get("words") or []) if w.get("bbox")]
                cjk = bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]", t0))
                if lr in (90, 270):
                    frot = lr
                elif not cjk and bh / (nch * max(bw, 0.1)) < 1.3:
                    frot = 270 if len(ws) >= 2 and ws[0]["bbox"]["y0"] < ws[-1]["bbox"]["y0"] else 90
                size = max(4.0, _em(t0, bw * sx))
                if frot:
                    e = 0.25 * bh
                    room = (max(0, ub[0] - 0.3 * bw), max(0, ub[1] - e), min(W, ub[2] + 0.3 * bw), min(H, ub[3] + e))
                    align = "center"
                else:
                    stacked = True
                    room = (ub[0], ub[1], ub[2], ub[3])
                    align = "center"
        text = (lst or _join(x["l"]["text"] for x in it)).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        conf = round(statistics.mean(x["l"].get("conf") or 0 for x in it))
        n += 1
        segs.append({"id": f"p{pno + 1}-o{n}", "page": pno + 1, "kind": kind, "rot": ((frot + page.rotation) % 360) if frot else 0, "translate": True,
                     "bbox": [round(v, 2) for v in to_page(ub)], "size": size, "color": figtext.hexc(main["fg"]),
                     "bold": bool(bold), "italic": False, "lh": None, "align": align, "colors": {}, "text": text,
                     "chars": len(text),
                     "ocr": {"bg": figtext.hexc(main["bg"]), "conf": conf, "engine": layout.get("engine"),
                             "lines": [[round(v, 2) for v in to_page(x["box"])] for x in it],
                             "room": [round(v, 2) for v in to_page(room)], "box": bool(c), "valign": "middle" if c else "top",
                             # 1.7.6: 인식 낱말과 위치(쪽 좌표) — 덩어리 나누기·묶기를 점검할 때 doc_segments(detail=true)로 본다
                             "words": [[w.get("text", ""), [round(v, 1) for v in to_page((w["bbox"]["x0"] * fx, w["bbox"]["y0"] * fy,
                                                                                          w["bbox"]["x1"] * fx, w["bbox"]["y1"] * fy))]]
                                       for x in it for w in (x["l"].get("words") or []) if w.get("bbox")][:60],
                             **({"shape": [round(v, 2) for v in to_page(c[:4])]} if c and c[4] == "rect" else {})}})
        if stacked:  # 1.8.3: 쌓은 글은 자리(room)를 두지 않는다 — 번역하지 않으면 이웃 글 크기 맞추기에서 다시 쓰지 않고 그림 그대로 둔다
            segs[-1]["ocr"].pop("room", None)  # (자리가 있으면 '같은 글 다시 쓰기' 후보가 되어 지우고 작게 다시 써, 옆 열 번호까지 지워졌다)
        if g.get("partial"):  # 1.7.20: 인식이 칸 글의 일부만 읽음 — 번역할 때 원문 그림(doc_preview)으로 빠진 글을 채운다
            segs[-1]["ocr"]["partial"] = True
    # 크기: 대표 크기와 가까운 것만 맞춘다(제목처럼 확실히 큰 글은 그대로). 0.5pt 단위로
    if segs:
        sizes = sorted(x["size"] for x in segs for _ in range(max(1, x["chars"] // 10)))
        body = sizes[len(sizes) // 2]
        for x in segs:
            if 0.85 * body <= x["size"] <= 1.18 * body:
                x["size"] = body
        # 대표 크기에서 벗어난 글(제목 등)끼리도 엇비슷하면 큰 쪽으로 맞춘다(같은 급 제목이 0.5pt씩 달라지지 않게)
        others = sorted({x["size"] for x in segs if x["size"] != body}, reverse=True)
        for big in others:
            for x in segs:
                if x["size"] != body and big / 1.15 <= x["size"] < big:
                    x["size"] = big
        for x in segs:
            x["size"] = round(x["size"] * 2) / 2
    return segs


def segments_from(page, pno, layout, clip: pymupdf.Rect, pix: pymupdf.Pixmap, kind: str, sparse: bool, start_n: int):
    """인식 결과(픽셀) → 덩어리(쪽 좌표). clip은 그림을 그린 쪽 영역(표시 좌표)."""
    W = layout.get("width") or pix.width
    sx = clip.width / W
    sy = clip.height / (layout.get("height") or pix.height)
    if sparse:  # 숫자·기호뿐인 줄([13–15] 같은 인용 번호)도 도형 안 글의 일부로 함께 묶는다
        lines = _split_columns([_strip_bar(l) if int(l.get("rot") or 0) % 360 == 0 else l
                                for l in layout.get("lines") or [] if l.get("text", "").strip() and (l.get("conf") or 0) >= 40])
        return _figure_segments(page, pno, layout, clip, pix, kind, lines, start_n)
    allr = [l for l in layout.get("lines") or [] if l.get("text", "").strip() and (l.get("conf") or 0) >= 40]
    if layout.get("_az"):  # 1.6.0: Azure가 준 표 칸 영역으로 낱말을 칸마다 나눈다(구조는 Azure, 글자·위치는 구글)
        from . import azlayout
        allr = [l for l in azlayout.assign(allr, layout["_az"], pix.width / W) if l.get("text", "").strip()]
    raw = [l for l in allr if LETTER.search(l["text"])]
    segs, n = [], start_n
    der = page.derotation_matrix
    Hh = layout.get("height") or pix.height
    try:
        arr = figtext.to_array(pix)
    except Exception:  # noqa: BLE001
        arr = None
    for rot in sorted({int(l.get("rot") or 0) % 360 for l in raw}):
        fl = [_strip_bar(_to_frame(l, rot)) for l in raw if int(l.get("rot") or 0) % 360 == rot]
        sup = [_to_frame(l, rot) for l in allr if not LETTER.search(l["text"]) and int(l.get("rot") or 0) % 360 == rot]
        cl = [l for l in fl if l.get("cell")]  # 칸이 정해진 줄은 자체 나누기·잇기를 거치지 않는다
        fl = _split_gutters(_split_columns(_join_frags([l for l in fl if not l.get("cell")])), sup)
        fl.sort(key=lambda l: (str(l.get("para")), l["bbox"]["y0"]))
        fl += cl
        segs, n = _segs_rot(page, pno, layout, clip, pix, kind, fl, rot, segs, n, W, Hh, sx, sy, der, sup, arr)
    segs = _norm_sizes(segs, False)
    _mark_bold(segs)
    return segs


def _frame_view(a, rot, W, Hh):
    """쪽 그림 배열을 가로쓰기 좌표로 돌린 배열과, 가로쓰기 좌표(인식 좌표 단위) → 배열 칸 환산."""
    kx, ky = a.shape[1] / W, a.shape[0] / Hh
    if rot == 90:  # fx = -y, fy = x
        return np.rot90(a, -1), (lambda X, Y: ((X + Hh) * ky, Y * kx)), (ky, kx)
    if rot == 270:  # fx = y, fy = -x
        return np.rot90(a, 1), (lambda X, Y: (X * ky, (Y + W) * kx)), (ky, kx)
    if rot == 180:
        return np.rot90(a, 2), (lambda X, Y: ((X + W) * kx, (Y + Hh) * ky)), (kx, ky)
    return a, (lambda X, Y: (X * kx, Y * ky)), (kx, ky)


def _free_dir(af, box, bg, busy, cap, skip=0, down=False) -> int:
    """글 상자 오른쪽(down=True면 아래)으로 비어 있는 거리(배열 칸), cap까지. 표 칸 테두리는 연한 회색 1화소인 경우가 많아
    바탕과의 차이 36 넘는 화소가 그 줄(열)의 1/4 이상이면 막힌 것으로 본다(낱개 잡티는 무시). 다른 글 줄(busy)도 막음.
    skip = 글자 꼬리·번짐이라 건너뛸 칸(제 줄의 busy 여백 포함)."""
    v = np.swapaxes(af, 0, 1) if not down else af
    bz = busy.T if not down else busy
    x0, y0, x1, y1 = [int(round(t)) for t in ((box[1], box[0], box[3], box[2]) if not down else box)]
    Hf, Wf = v.shape[:2]
    cols = slice(max(0, x0), min(Wf, x1 + 1))
    st = y1 + 1 + int(skip)
    ys = np.arange(min(Hf, st), min(Hf, st + int(cap)))
    if not len(ys) or cols.start >= cols.stop:
        return 0
    blk = v[ys][:, cols].astype(float)
    far = np.abs(blk - bg).sum(axis=-1) > 36
    n = cols.stop - cols.start
    rows = (far.sum(axis=1) >= max(2, 0.25 * n)) | bz[ys][:, cols].any(axis=1)
    return int(skip) + (int(np.argmax(rows)) if rows.any() else len(ys))


def _join_frags(lines):
    """같은 줄에서 바짝 붙은 조각(글자 높이의 0.4배 이하 — 열 경계로 자를 만큼 벌어지지 않음)을 한 줄로 잇는다.
    인식 엔진이 표 칸 끝 낱말('trial')을 따로 떼어 내면 덩어리로 묶이지 않고 겹쳐 그려졌다(1.4.0)."""
    out = sorted(lines, key=lambda l: l["bbox"]["x0"])
    used = [False] * len(out)
    res = []
    for i, a in enumerate(out):
        if used[i]:
            continue
        cur = a
        while True:
            A = cur["bbox"]
            hit = None
            for j in range(i + 1, len(out)):
                if used[j]:
                    continue
                B = out[j]["bbox"]
                h = min(A["y1"] - A["y0"], B["y1"] - B["y0"])
                if B["x0"] > A["x1"] + 0.4 * max(A["y1"] - A["y0"], B["y1"] - B["y0"]):
                    break
                ov = min(A["y1"], B["y1"]) - max(A["y0"], B["y0"])
                if ov > 0.6 * h and -0.2 * h <= B["x0"] - A["x1"] <= 0.4 * h:
                    hit = j
                    break
            if hit is None:
                break
            b = out[hit]
            used[hit] = True
            B = b["bbox"]
            c = dict(cur)
            c["text"] = cur["text"].rstrip() + " " + b["text"].lstrip()
            c["bbox"] = {"x0": A["x0"], "y0": min(A["y0"], B["y0"]), "x1": max(A["x1"], B["x1"]), "y1": max(A["y1"], B["y1"])}
            c["words"] = (cur.get("words") or []) + (b.get("words") or [])
            cur = c
        res.append(cur)
    return res


def _attach_numbers(groups, sup, wf=None):
    """숫자·기호뿐인 줄(표 칸 끝줄 '2025' 등)이 덩어리 바로 아래에 왼쪽을 맞춰 붙어 있으면 그 덩어리에 넣는다 —
    따로 남으면 지우지도 옮기지도 않아 번역문 옆에 원문 숫자가 겹쳐 남는다(1.4.0)."""
    left = []
    for sl in sup:
        b = sl["bbox"]
        best = None
        hh = b["y1"] - b["y0"]
        col = [o for o in sup if o is not sl and (abs(o["bbox"]["x1"] - b["x1"]) < 0.5 * hh or abs(o["bbox"]["x0"] - b["x0"]) < 0.5 * hh)
               and (o["bbox"]["y0"] >= b["y1"] or o["bbox"]["y1"] <= b["y0"])]
        if len(col) >= 2:  # 숫자 열의 한 칸(재무표 금액)이다 — 머리칸('3Q말 '26') 아래 첫 금액이 머리칸에 붙던 것(1.5.5)
            left.append(sl)
            continue
        for g in groups:
            last = max(g["lines"], key=lambda l: l["bbox"]["y1"])
            lb = last["bbox"]
            h = max(b["y1"] - b["y0"], lb["y1"] - lb["y0"])  # 숫자는 꼬리가 없어 낮게 잰다 — 위 줄 높이로
            gap = b["y0"] - lb["y1"]
            narrow = wf and g["box"][2] - g["box"][0] < 0.4 * wf  # 표 칸은 줄 사이가 넓다
            if -0.3 * h < gap < (1.1 if narrow else 0.75) * h and abs(b["x0"] - lb["x0"]) < 0.6 * h:
                best = g
                break
        if best:
            best["lines"].append(sl)
            bx = best["box"]
            best["box"] = [min(bx[0], b["x0"]), min(bx[1], b["y0"]), max(bx[2], b["x1"]), max(bx[3], b["y1"])]
        else:
            left.append(sl)
    return left


def _segs_rot(page, pno, layout, clip, pix, kind, lines, rot, segs, n, W, Hh, sx, sy, der, sup=None, arr=None):
    """가로쓰기 좌표로 돌린 줄(lines)을 덩어리로 묶어 쪽 좌표 덩어리를 만든다(rot = 그림 안 글 방향)."""
    sparse = False
    Wf = Hh if rot in (90, 270) else W
    cells: dict = {}
    for l in lines:
        if l.get("cell"):
            cells.setdefault(l["cell"], []).append(l)
    for l in sup or []:  # 글이 있는 칸 안의 숫자뿐인 줄('2025' 끝줄 등)은 그 칸 글의 일부
        if l.get("cell") in cells:
            cells[l["cell"]].append(l)
    groups = _group([l for l in lines if not l.get("cell")], sparse, Wf, [l for l in (sup or []) if not l.get("cell")])
    rest = _attach_numbers(groups, [l for l in (sup or []) if not l.get("cell")], Wf)
    rest += [l for l in (sup or []) if l.get("cell") and l["cell"] not in cells]
    for cid, ls in cells.items():
        hh = sorted(l["bbox"]["y1"] - l["bbox"]["y0"] for l in ls)[len(ls) // 2] or 1
        ls.sort(key=lambda l: (round(((l["bbox"]["y0"] + l["bbox"]["y1"]) / 2) / (0.6 * hh)), l["bbox"]["x0"]))
        groups.append({"para": "az" + cid, "lines": ls, "cell": cid,
                       "box": [min(l["bbox"]["x0"] for l in ls), min(l["bbox"]["y0"] for l in ls),
                               max(l["bbox"]["x1"] for l in ls), max(l["bbox"]["y1"] for l in ls)]})
    # 1.4.0: 좁은 덩어리(표 칸)는 오른쪽·아래로 비어 있는 만큼 자리를 넓힌다 — 번역문이 길어도 칸 안에서 덜 줄어들게.
    # 글자는 그림에서 화소만 지우므로(clean_images) 빈 바탕 위에 써도 된다. 칸 테두리·옆 칸 글자 앞에서 멈춘다.
    view = None
    if arr is not None:
        try:
            af, to_idx, (fkx, fky) = _frame_view(arr, rot, W, Hh)
            busy = np.zeros(af.shape[:2], bool)
            for l in [l for g in groups for l in g["lines"]] + rest:
                b = l["bbox"]
                xa, ya = to_idx(b["x0"], b["y0"])
                xb, yb = to_idx(b["x1"], b["y1"])
                m = 0.3 * (yb - ya)
                busy[max(0, int(ya - m)):int(np.ceil(yb + m)), max(0, int(xa - 1)):int(np.ceil(xb + 1))] = True
            view = (af, to_idx, fkx, fky, busy)
        except Exception:  # noqa: BLE001
            view = None

    def _ln_rect(l):
        b = _ubox(l["bbox"], rot)
        r = pymupdf.Rect(clip.x0 + b["x0"] * sx, clip.y0 + b["y0"] * sy, clip.x0 + b["x1"] * sx, clip.y0 + b["y1"] * sy) * der
        r.normalize()
        return r
    ssz = sx if rot in (90, 270) else sy  # 가로쓰기 좌표의 '높이' 방향 축척
    for g in groups:
        if not g.get("cell"):
            g["lines"].sort(key=lambda l: l["bbox"]["y0"])
        if not any(LETTER.search(l["text"]) for l in g["lines"]):
            continue
        fb = g["box"]
        ub = _ubox({"x0": fb[0], "y0": fb[1], "x1": fb[2], "y1": fb[3]}, rot)
        bx = [ub["x0"], ub["y0"], ub["x1"], ub["y1"]]
        bg, fg = _colors(pix, [bx[0] * pix.width / W, bx[1] * pix.height / (layout.get("height") or pix.height),
                               bx[2] * pix.width / W, bx[3] * pix.height / (layout.get("height") or pix.height)])
        disp = pymupdf.Rect(clip.x0 + bx[0] * sx, clip.y0 + bx[1] * sy, clip.x0 + bx[2] * sx, clip.y0 + bx[3] * sy)
        r = disp * der
        r.normalize()
        # 1.4.1: 줄 상자 높이(잉크 높이)를 낱자 모양으로 em으로 바꿔 잰다(그림 속 글과 같은 _em). 전에는 높이 ÷ 1.25로 잡아
        # 원래 크기보다 20% 남짓 작게 들어갔다(같은 논문 원본 PDF 대조: 본문 9pt → 7pt, 표 7pt → 5.5~6pt, 제목 13.5pt → 10pt)
        hs = sorted(_em(l["text"], (l["bbox"]["y1"] - l["bbox"]["y0"]) * ssz) for l in g["lines"])
        size = round(max(4.0, hs[(len(hs) - 1) // 2]) * 2) / 2  # 1.6.5: 줄이 짝수면 작은 쪽 중앙값(큰 쪽은 확인란·괄호로 부푼 줄일 때가 많다)
        steps = [(g["lines"][i + 1]["bbox"]["y0"] - g["lines"][i]["bbox"]["y0"]) * ssz for i in range(len(g["lines"]) - 1)]
        lh = round(statistics.median(steps) / size, 2) if steps else None
        xs0 = [l["bbox"]["x0"] for l in g["lines"]]
        xs1 = [l["bbox"]["x1"] for l in g["lines"]]
        cx = [(a + b) / 2 for a, b in zip(xs0, xs1)]
        if sparse:  # 도식 상자 안 글은 대개 가운데 — 줄 가운데가 맞으면 가운데
            align = "center" if len(g["lines"]) == 1 or max(cx) - min(cx) < 0.03 * W else "left"
        else:
            ragged = max(xs0) - min(xs0) > 0.05 * Wf and max(xs1) - min(xs1) > 0.05 * Wf  # 양쪽 다 들쭉날쭉 + 가운데 맞음 = 가운데 정렬
            align = "center" if len(g["lines"]) >= 2 and ragged and max(cx) - min(cx) < 0.02 * Wf else "left"
        text = "\n".join(l["text"].strip() for l in g["lines"]) if sparse else " ".join(l["text"].strip() for l in g["lines"])
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        conf = round(statistics.mean(l.get("conf") or 0 for l in g["lines"]))
        room = None
        if view is not None and fb[2] - fb[0] < 0.4 * Wf:
            af, to_idx, fkx, fky, busy = view
            xa, ya = to_idx(fb[0], fb[1])
            xb, yb = to_idx(fb[2], fb[3])
            bgc = np.array([int(bg[i:i + 2], 16) for i in (1, 3, 5)], float)
            hpx = statistics.median((to_idx(0, l["bbox"]["y1"])[1] - to_idx(0, l["bbox"]["y0"])[1]) for l in g["lines"])
            right = _free_dir(af, (xa, ya, xb, yb), bgc, busy, 1.5 * (xb - xa) + 8 * hpx, skip=0.15 * hpx + 1)  # 1.5.6: 끝 글자 번짐에 막혀 0이 되던 칸, 짧은 항목 이름 칸
            down = _free_dir(af, (xa, ya, xb + 0.6 * right, yb), bgc, busy, 6 * hpx, skip=0.35 * hpx + 1, down=True)
            e_r = max(0.0, 0.75 * right - 0.3 * hpx)
            e_d = max(0.0, 0.8 * down - 0.4 * hpx)
            if e_r > 0.3 * hpx or e_d > 0.5 * hpx:
                rb = _ubox({"x0": fb[0], "y0": fb[1], "x1": fb[2] + e_r / fkx, "y1": fb[3] + e_d / fky}, rot)
                rr = pymupdf.Rect(clip.x0 + rb["x0"] * sx, clip.y0 + rb["y0"] * sy, clip.x0 + rb["x1"] * sx, clip.y0 + rb["y1"] * sy) * der
                rr.normalize()
                room = [round(v, 2) for v in rr]
        n += 1
        prot = (rot + page.rotation) % 360  # 쪽 좌표(돌리기 전) 기준 글 방향 — 쪽 자체가 /Rotate로 돌아간 스캔도 맞게
        segs.append({"id": f"p{pno + 1}-o{n}", "page": pno + 1, "kind": kind, "rot": prot, "translate": True,
                     "bbox": [round(v, 2) for v in r], "size": size, "color": fg, "bold": False, "italic": False,
                     "lh": lh if lh and 1.0 <= lh <= 2.5 else None, "align": align, "colors": {}, "text": text,
                     "chars": len(text), "ocr": {"bg": bg, "conf": conf, "engine": layout.get("engine"),
                                                 "lines": [[round(v, 2) for v in _ln_rect(l)] for l in g["lines"]]}})
        if arr is not None:
            try:
                kx, ky = arr.shape[1] / W, arr.shape[0] / Hh
                tk = figtext.thick(arr, (ub["x0"] * kx, ub["y0"] * ky, ub["x1"] * kx, ub["y1"] * ky))
                if tk:
                    segs[-1]["_tk"] = tk
            except Exception:  # noqa: BLE001
                pass
        if room:
            segs[-1]["ocr"]["room"] = room
            segs[-1]["ocr"]["valign"] = "top"
    return segs, n


def _chroma(h) -> int:
    try:
        v = [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    except (TypeError, ValueError):
        return 0
    return max(v) - min(v)


def _hue_d(a, b) -> float:
    """두 색의 색상(hue) 차이(도). 사진 스캔은 같은 빨강도 밝기가 크게 달라(#8E444E·#5E2329) 채널 차이로는 같은 색으로 묶이지 않는다."""
    import colorsys
    try:
        ha = colorsys.rgb_to_hsv(*(int(a[i:i + 2], 16) / 255 for i in (1, 3, 5)))[0] * 360
        hb = colorsys.rgb_to_hsv(*(int(b[i:i + 2], 16) / 255 for i in (1, 3, 5)))[0] * 360
    except (TypeError, ValueError):
        return 999.0
    d = abs(ha - hb) % 360
    return min(d, 360 - d)


def _same_ink(a, b, gray: int = 90) -> bool:
    """같은 글자색으로 볼까 — 둘 다 무채색이면 밝기(채널 차 합 gray 미만), 둘 다 유채색이면 색상 차 25도 미만. 섞이면 다른 색."""
    ca, cb = _chroma(a) >= 40, _chroma(b) >= 40
    if ca != cb:
        return False
    return _hue_d(a, b) < 25 if ca else _hexd(a, b) < gray


def _style_sizes(segs) -> set:
    """1.6.7: 색이 있는(회색·검정이 아닌) 한 줄짜리 글이 같은 색으로 둘 이상이면 제목류로 보고 그끼리 크기·굵기를 맞춘다.
    본문 크기 맞추기에서는 뺀다 — 같은 모양의 빨간 제목 넷 중 꼬리 글자(p) 있는 'Applications'만 본문 크기로 줄고 'Features'는
    크게 남아 제목 크기가 들쭉날쭉했다(2026-12-10 센서 카탈로그). 맞춘 덩어리의 id 집합을 돌려준다."""
    done: set = set()
    one = [x for x in segs if "\n" not in x["text"] and not x.get("lh") and _chroma(x.get("color")) >= 40]
    for x in one:
        if id(x) in done:
            continue
        grp = [y for y in one if id(y) not in done and y.get("rot", 0) == x.get("rot", 0) and _hue_d(y["color"], x["color"]) < 25]
        if len(grp) < 2:
            continue
        sz = sorted(y["size"] for y in grp)
        med = sz[len(sz) // 2]
        grp = [y for y in grp if 0.75 * med <= y["size"] <= 1.35 * med]
        if len(grp) < 2:
            continue
        for y in grp:
            y["size"] = med
            y["_sg"] = id(x)  # 굵기는 _mark_bold 뒤에 무리 안 다수결로 맞춘다(_style_bold)
            done.add(id(y))
    return done


def _style_bold(segs) -> None:
    groups: dict = {}
    for x in segs:
        if "_sg" in x:
            groups.setdefault(x.pop("_sg"), []).append(x)
    # 제목류 무리(색 무리)는 크기가 달라 _mark_bold가 견주지 못한다 — 획 두께÷글자 크기를 쪽 전체의 아래 사분위와 견준다
    rs = sorted(o["_tk"] / o["size"] for o in segs if o.get("_tk") and o.get("size"))
    base = rs[len(rs) // 4] if len(rs) >= 5 else 0
    for key, grp in groups.items():
        tk = sorted(y["_tk"] / y["size"] for y in grp if y.get("_tk") and y.get("size"))
        if not isinstance(key, tuple) and base and tk:
            bold = tk[len(tk) // 2] >= SCAN_BOLD * base
        else:
            bold = sum(1 for y in grp if y.get("bold")) * 2 >= len(grp)
        for y in grp:
            y["bold"] = bold


def _norm_sizes(segs, sparse):
    # 한 줄짜리 덩어리는 줄 상자 높이(괄호·밑으로 내린 글자 포함)로 크기를 재 들쭉날쭉하다 → 본문 크기와 비슷하면 본문 크기로 맞춘다
    # 1.4.0: 방향(돌린 표 등)마다 따로 맞추고, 여러 줄 덩어리도 본문과 아주 가까우면 맞춘다 — 표 칸마다 글자 크기가 달라 보이던 문제.
    #        아래 꼬리 없는 낱말 하나("Exenatide")는 본문의 2/3로 재지므로 한 줄짜리 하한을 0.65로 넓힘
    if sparse:  # 그림 안 글자도 상자마다 크기가 들쭉날쭉해지지 않게 — 그림의 대표 크기에 가까우면 맞춘다
        if segs:
            sizes = sorted(x["size"] for x in segs)
            body = sizes[len(sizes) // 2]
            for x in segs:
                if 0.7 * body <= x["size"] <= 1.4 * body:
                    x["size"] = body
        return segs
    styled = _style_sizes(segs)
    for r in {x.get("rot", 0) for x in segs}:
        grp = [x for x in segs if x.get("rot", 0) == r]
        multi = sorted(x["size"] for x in grp if "\n" in x["text"] or x["lh"])
        if not multi:
            continue
        body = multi[len(multi) // 2]
        for x in grp:
            if id(x) in styled:
                continue
            one = not x["lh"] or x["lh"] > 1.9  # 줄 간격이 글자 크기의 1.9배 넘게 재이면 크기를 작게 잰 것(표 칸 — 글자 상자가 낮음)
            if (one and 0.65 * body <= x["size"] <= 1.35 * body) or (not one and 0.85 * body <= x["size"] <= 1.18 * body):
                x["size"] = body
        _row_sizes(grp, r)
        _col_sizes(grp, r)
    return segs


def _hexd(a, b) -> int:
    try:
        return sum(abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) for i in (1, 3, 5))
    except (TypeError, ValueError):
        return 999


def _row_sizes(grp, rot):
    """표의 한 행(같은 높이에 나란히 놓인 같은 색 칸 셋 이상)은 글자 크기를 행의 중앙값으로 맞춘다 — 괄호·아래 꼬리가 있는
    한 줄짜리 머리칸('Trial (agent)')만 크게 재여 다른 칸보다 커 보이던 문제(1.4.0)."""
    ax = (1, 3) if rot % 180 == 0 else (0, 2)
    cells = [x for x in grp if not x["lh"] or x["lh"] > 1.9]
    seen = set()
    for x in cells:
        if id(x) in seen:
            continue
        a0, a1 = x["bbox"][ax[0]], x["bbox"][ax[1]]
        band = [y for y in cells if id(y) not in seen and _hexd(y["color"], x["color"]) < 90
                and _hexd(y["ocr"]["bg"], x["ocr"]["bg"]) < 60
                and min(a1, y["bbox"][ax[1]]) - max(a0, y["bbox"][ax[0]]) > 0.5 * min(a1 - a0, y["bbox"][ax[1]] - y["bbox"][ax[0]])]
        if len(band) < 3:
            continue
        sz = sorted(y["size"] for y in band)
        med = sz[len(sz) // 2]
        for y in band:
            seen.add(id(y))
            if 0.6 * med <= y["size"] <= 1.6 * med:
                y["size"] = med


def _col_sizes(grp, rot):
    """1.6.7: 왼쪽 끝을 맞춰 위아래로 이어 늘어선 같은 색 한 줄 글 셋 이상(표의 항목 이름 열, 글머리 목록)은 크기를 열의 중앙값으로,
    굵기는 다수결로 맞춘다 — 같은 열의 항목 이름이 꼬리 글자·괄호 유무에 따라 굵게/가늘게, 크게/작게 섞여 보였다(2026-12-10 센서 카탈로그 사양표).
    열은 위아래 사이가 글자 높이의 3배를 넘으면 끊는다(목록과 그 아래 표처럼 왼쪽 끝만 같은 다른 덩어리를 섞지 않게)."""
    if rot % 180:
        return
    cells = sorted((x for x in grp if "\n" not in x["text"]), key=lambda c: c["bbox"][1])
    seen = set()
    for x in cells:
        if id(x) in seen:
            continue
        h = x["bbox"][3] - x["bbox"][1]
        cand = [y for y in cells if id(y) not in seen and _same_ink(y["color"], x["color"], gray=130)
                and _hexd(y["ocr"]["bg"], x["ocr"]["bg"]) < 60
                and abs(y["bbox"][0] - x["bbox"][0]) < 0.6 * min(h, y["bbox"][3] - y["bbox"][1])]
        band = [x]
        for y in cand:
            if y is x or y["bbox"][1] < x["bbox"][1]:
                continue
            last = band[-1]
            lh = min(last["bbox"][3] - last["bbox"][1], y["bbox"][3] - y["bbox"][1])
            if y["bbox"][1] - last["bbox"][3] > 3 * lh:
                break
            band.append(y)
        if len(band) < 3:
            continue
        sz = sorted(y["size"] for y in band)
        med = sz[len(sz) // 2]
        for y in band:
            seen.add(id(y))
            if 0.6 * med <= y["size"] <= 1.6 * med:
                y["size"] = med
                y.setdefault("_sg", ("col", id(x)))


IMG_MAX = 3_000_000  # 웹 읽기 서버로 보내는 그림 바이트 상한 — base64(×1.33)+JSON이 Vercel 요청 상한 4.5MB 안에 들게


FIG_DPI_MAX = 400  # 1.7.15: 그림 속 글자 인식 해상도 상한


def _fig_dpi(page, clip) -> int:
    """1.7.15: 그림 속 글자는 그림 원래 해상도로(DPI~FIG_DPI_MAX) 그려 인식한다. 200dpi로 줄여 그리면 작은 글자(4pt 안팎 도식 노드 이름)가
    10화소 남짓으로 뭉개져, 516dpi 그림의 일본어 노드 33개 중 4개는 못 읽고 다수는 일부만 읽었다(2026-12-11 일본어 논문 그림 1 —
    읽은 글자만 지워져 번역문 옆에 원문 조각이 남음)."""
    best = 0.0
    try:
        for i in page.get_image_info():
            r = pymupdf.Rect(i["bbox"])
            if r.is_empty or not r.intersects(clip) or (r & clip).get_area() < 0.5 * min(r.get_area(), clip.get_area()):
                continue
            if r.width > 0 and i.get("width"):
                best = max(best, i["width"] / r.width * 72)
    except Exception:  # noqa: BLE001
        return DPI
    return int(min(FIG_DPI_MAX, max(DPI, best)))


def _render(page, clip, dpi=DPI):
    """쪽(또는 영역) 그림. PNG가 크면 JPEG 품질을 낮추고, 그래도 크면 해상도를 낮춘다.
    1.3.2(2026-12-04): 잡티가 많은 스캔 쪽은 JPEG 85에서도 3.5MB를 넘어 요청이 413으로 실패했다(시험 표 쪽) — 상한을 base64 기준으로 맞춤.
    돌려준 pix 크기로 좌표를 환산하므로 해상도를 낮춰도 위치는 맞다."""
    img = b""
    for d in sorted({dpi, min(dpi, 300), min(dpi, 200), 160, 130, 100}, reverse=True):
        pix = page.get_pixmap(dpi=d, clip=clip)
        img = pix.tobytes("png")
        if len(img) <= IMG_MAX:
            return pix, img
        for q in (85, 72, 60):
            img = pix.tobytes("jpeg", jpg_quality=q)
            if len(img) <= IMG_MAX:
                return pix, img
    return pix, img


def _strip_text(doc, pnos):
    """글자 층을 지운 사본(그림·선은 그대로). 그림 속 글자 인식용."""
    sdoc = pymupdf.open(stream=doc.tobytes(), filetype="pdf")
    for pno in pnos:
        page = sdoc[pno]
        n = 0
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            for l in b["lines"]:
                if any(sp["text"].strip() for sp in l["spans"]):
                    page.add_redact_annot(pymupdf.Rect(l["bbox"]), fill=False)
                    n += 1
        if n:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    return sdoc


# 표 칸 경계(Azure)를 한 번의 인식 실행에서 새로 부르는 시간 한도(초) — 넘으면 남은 쪽은 자체 묶기(함수 실행 시간 보호)
AZ_RUN_SEC = float(os.environ.get("AZ_RUN_SEC") or 60)


def run(doc, jobs, caller="", langs=None, workers=8, start=None):
    """jobs: [(pno, clip(표시 좌표) | None, kind, sparse, engine)] → (덩어리 목록, 쪽별 사용 엔진·오류)"""
    # 그림 속 글자는 쪽의 글자 층을 지운 사본에서 그림만 그려 인식한다(1.5.4, 2026-12-05). 그 전에는 그림 위에 얹힌 본문 글자(발표 자료의
    # 사진·바탕 위 글)까지 다시 읽어, 같은 글이 본문 덩어리와 그림 덩어리로 두 번 번역돼 겹쳐 찍혔다(65쪽 발표 자료 7·22쪽).
    sdoc = None
    fig_pages = sorted({j[0] for j in jobs if j[2] == "figure_text"})
    if fig_pages:
        try:
            sdoc = _strip_text(doc, fig_pages)
        except Exception:  # noqa: BLE001
            sdoc = None

    t_run = time.time()

    def one(job):
        pno, clip, kind, sparse, engine = job
        page = doc[pno]
        clip = clip or page.rect
        dpi = _fig_dpi(page, clip) if kind == "figure_text" else DPI
        pix, png = _render((sdoc[pno] if sdoc is not None and kind == "figure_text" else page), clip, dpi)
        try:
            lay = call_ocr(png, engine=engine, sparse=sparse, langs=langs, caller=caller)
        except Exception as e:  # noqa: BLE001
            return job, None, None, str(e)[:200]
        if kind == "scan_text" and not sparse:
            try:
                from . import azlayout
                if azlayout.configured() and time.time() - t_run < AZ_RUN_SEC and azlayout.table_like(lay.get("lines") or []):
                    cs = azlayout.cells(png, "image/png" if png[:4] == b"\x89PNG" else "image/jpeg")
                    if cs:
                        lay["_az"] = cs
            except Exception:  # noqa: BLE001
                pass
        return job, lay, pix, None

    out, info = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, jobs))
    counters: dict[int, int] = dict(start or {})
    seen: dict[int, list] = {}
    for (pno, clip, kind, sparse, engine), lay, pix, err in results:
        page = doc[pno]
        if err:
            info.append({"page": pno + 1, "kind": kind, "error": err})
            continue
        segs = segments_from(page, pno, lay, clip or page.rect, pix, kind, sparse, counters.get(pno, 0))
        counters[pno] = counters.get(pno, 0) + len(segs)
        if kind == "figure_text":  # 겹쳐 놓인 그림(마스크·겹친 층)에서 같은 자리의 글을 두 번 읽은 것은 하나만 남긴다(1.5.4)
            keep = []
            for sg in segs:
                r = pymupdf.Rect(sg["bbox"])
                dup = False
                for o in seen.setdefault(pno, []):
                    ia = (r & o).get_area() if r.intersects(o) else 0
                    if ia > 0.5 * min(r.get_area(), o.get_area()):
                        dup = True
                        break
                if not dup:
                    seen[pno].append(r)
                    keep.append(sg)
            segs = keep
        out += segs
        info.append({"page": pno + 1, "kind": kind, "engine": lay.get("engine"), "conf": lay.get("conf"), "segments": len(segs),
                     **({"table_cells": len(lay["_az"])} if lay.get("_az") else {})})
    return out, info
