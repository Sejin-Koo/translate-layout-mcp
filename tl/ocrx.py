"""스캔 쪽·그림 속 글자 — 웹 읽기 서버(web-reader-mcp)의 ocr_layout 도구로 글자와 위치를 받아 덩어리로 만든다.

글자 인식은 이 서버에 두지 않는다(계정·에이전트가 같은 인식을 쓰도록 웹 읽기 서버 한 곳에 둠 — 2026-12-04 결정).
환경변수: OCR_URL(웹 읽기 서버 MCP 주소), OCR_KEY(그 서버 게이트키 — 중계 서버 내부 키). 호출자는 X-Relay-Caller로 'tl-<이 서버 호출자>'를 보낸다.
"""
from __future__ import annotations

import base64
import json
import os
import re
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


def _group(lines, sparse):
    """줄 → 덩어리: 같은 문단 번호이고 위아래로 붙어 있으며 가로로 겹치는 줄끼리."""
    out = []
    for l in lines:
        b = l["bbox"]
        h = b["y1"] - b["y0"]
        hit = None
        for g in reversed(out):
            gb = g["box"]
            last = g["lines"][-1]["bbox"]
            ov = min(gb[2], b["x1"]) - max(gb[0], b["x0"])
            gap = b["y0"] - last["y1"]
            if g["para"] == l.get("para") and ov > 0 and -0.3 * h < gap < (0.9 if sparse else 1.2) * h:
                hit = g
                break
        if hit is None:
            out.append({"para": l.get("para"), "lines": [l], "box": [b["x0"], b["y0"], b["x1"], b["y1"]]})
        else:
            hit["lines"].append(l)
            gb = hit["box"]
            hit["box"] = [min(gb[0], b["x0"]), min(gb[1], b["y0"]), max(gb[2], b["x1"]), max(gb[3], b["y1"])]
    return out


_DESC = re.compile(r"[gjpqyQ,;()\[\]{}|@$]")
_ASC = re.compile(r"[A-Z0-9bdfhklt/&→%#!?]")
_HANGUL = re.compile(r"[가-힣]")


def _em(text: str, h: float) -> float:
    """인식 줄 상자 높이(글자 잉크 높이) → 글자 크기(em). 내림자(g·p·y·괄호)·올림자(대문자·b·d·숫자) 유무로 잉크가 em의 몇 배인지 다르다."""
    if _HANGUL.search(text):
        return h / 0.9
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


def _same_box(p, q) -> bool:
    """두 줄에서 찾은 도형이 같은 도형인지 — 광선이 닿은 자리가 몇 화소씩 달라도 겹침이 크면 같다."""
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
    a1 = (p[2] - p[0]) * (p[3] - p[1])
    a2 = (q[2] - q[0]) * (q[3] - q[1])
    return ix > 0.8 * min(a1, a2)


def _figure_segments(page, pno, layout, clip, pix, kind, lines, start_n):
    """그림 속 글자 → 덩어리. 같은 도형(테두리 상자·원) 안의 줄은 한 덩어리로 묶고 도형 안쪽 전체를 자리로 쓴다."""
    a = figtext.to_array(pix)
    Wl = layout.get("width") or pix.width
    Hl = layout.get("height") or pix.height
    fx, fy = pix.width / Wl, pix.height / Hl
    sx, sy = clip.width / pix.width, clip.height / pix.height  # 화소 → pt
    der = page.derotation_matrix
    H, W = a.shape[:2]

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
        text = _join(x["l"]["text"] for x in it).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        conf = round(statistics.mean(x["l"].get("conf") or 0 for x in it))
        n += 1
        segs.append({"id": f"p{pno + 1}-o{n}", "page": pno + 1, "kind": kind, "rot": 0, "translate": True,
                     "bbox": [round(v, 2) for v in to_page(ub)], "size": size, "color": figtext.hexc(main["fg"]),
                     "bold": bool(bold), "italic": False, "lh": None, "align": align, "colors": {}, "text": text,
                     "chars": len(text),
                     "ocr": {"bg": figtext.hexc(main["bg"]), "conf": conf, "engine": layout.get("engine"),
                             "lines": [[round(v, 2) for v in to_page(x["box"])] for x in it],
                             "room": [round(v, 2) for v in to_page(room)], "box": bool(c), "valign": "middle" if c else "top"}})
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
        lines = _split_columns([l for l in layout.get("lines") or [] if l.get("text", "").strip() and (l.get("conf") or 0) >= 40])
        return _figure_segments(page, pno, layout, clip, pix, kind, lines, start_n)
    lines = _split_columns([l for l in layout.get("lines") or [] if l.get("text") and LETTER.search(l["text"]) and (l.get("conf") or 0) >= 40])
    lines.sort(key=lambda l: (str(l.get("para")), l["bbox"]["y0"]))
    segs, n = [], start_n
    der = page.derotation_matrix

    def _ln_rect(l):
        b = l["bbox"]
        r = pymupdf.Rect(clip.x0 + b["x0"] * sx, clip.y0 + b["y0"] * sy, clip.x0 + b["x1"] * sx, clip.y0 + b["y1"] * sy) * der
        r.normalize()
        return r
    for g in _group(lines, sparse):
        bx = g["box"]
        bg, fg = _colors(pix, [bx[0] * pix.width / W, bx[1] * pix.height / (layout.get("height") or pix.height),
                               bx[2] * pix.width / W, bx[3] * pix.height / (layout.get("height") or pix.height)])
        disp = pymupdf.Rect(clip.x0 + bx[0] * sx, clip.y0 + bx[1] * sy, clip.x0 + bx[2] * sx, clip.y0 + bx[3] * sy)
        r = disp * der
        r.normalize()
        hs = sorted((l["bbox"]["y1"] - l["bbox"]["y0"]) * sy for l in g["lines"])
        lh_pt = hs[len(hs) // 2]
        size = round(max(4.0, lh_pt / 1.25) * 2) / 2
        steps = [(g["lines"][i + 1]["bbox"]["y0"] - g["lines"][i]["bbox"]["y0"]) * sy for i in range(len(g["lines"]) - 1)]
        lh = round(statistics.median(steps) / size, 2) if steps else None
        xs0 = [l["bbox"]["x0"] for l in g["lines"]]
        xs1 = [l["bbox"]["x1"] for l in g["lines"]]
        cx = [(a + b) / 2 for a, b in zip(xs0, xs1)]
        if sparse:  # 도식 상자 안 글은 대개 가운데 — 줄 가운데가 맞으면 가운데
            align = "center" if len(g["lines"]) == 1 or max(cx) - min(cx) < 0.03 * W else "left"
        else:
            ragged = max(xs0) - min(xs0) > 0.05 * W and max(xs1) - min(xs1) > 0.05 * W  # 양쪽 다 들쭉날쭉 + 가운데 맞음 = 가운데 정렬
            align = "center" if len(g["lines"]) >= 2 and ragged and max(cx) - min(cx) < 0.02 * W else "left"
        text = "\n".join(l["text"].strip() for l in g["lines"]) if sparse else " ".join(l["text"].strip() for l in g["lines"])
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        conf = round(statistics.mean(l.get("conf") or 0 for l in g["lines"]))
        n += 1
        segs.append({"id": f"p{pno + 1}-o{n}", "page": pno + 1, "kind": kind, "rot": 0, "translate": True,
                     "bbox": [round(v, 2) for v in r], "size": size, "color": fg, "bold": False, "italic": False,
                     "lh": lh if lh and 1.0 <= lh <= 2.5 else None, "align": align, "colors": {}, "text": text,
                     "chars": len(text), "ocr": {"bg": bg, "conf": conf, "engine": layout.get("engine"),
                                                 "lines": [[round(v, 2) for v in _ln_rect(l)] for l in g["lines"]]}})
    # 한 줄짜리 덩어리는 줄 상자 높이(괄호·밑으로 내린 글자 포함)로 크기를 재 들쭉날쭉하다 → 본문 크기와 비슷하면 본문 크기로 맞춘다
    multi = sorted(x["size"] for x in segs if "\n" in x["text"] or x["lh"])
    if multi and not sparse:
        body = multi[len(multi) // 2]
        for x in segs:
            if not x["lh"] and 0.75 * body <= x["size"] <= 1.35 * body:
                x["size"] = body
    elif sparse and segs:  # 그림 안 글자도 상자마다 크기가 들쭉날쭉해지지 않게 — 그림의 대표 크기에 가까우면 맞춘다
        sizes = sorted(x["size"] for x in segs)
        body = sizes[len(sizes) // 2]
        for x in segs:
            if 0.7 * body <= x["size"] <= 1.4 * body:
                x["size"] = body
    return segs


IMG_MAX = 3_000_000  # 웹 읽기 서버로 보내는 그림 바이트 상한 — base64(×1.33)+JSON이 Vercel 요청 상한 4.5MB 안에 들게


def _render(page, clip, dpi=DPI):
    """쪽(또는 영역) 그림. PNG가 크면 JPEG 품질을 낮추고, 그래도 크면 해상도를 낮춘다.
    1.3.2(2026-12-04): 잡티가 많은 스캔 쪽은 JPEG 85에서도 3.5MB를 넘어 요청이 413으로 실패했다(시험 표 쪽) — 상한을 base64 기준으로 맞춤.
    돌려준 pix 크기로 좌표를 환산하므로 해상도를 낮춰도 위치는 맞다."""
    img = b""
    for d in (dpi, 160, 130, 100):
        pix = page.get_pixmap(dpi=d, clip=clip)
        img = pix.tobytes("png")
        if len(img) <= IMG_MAX:
            return pix, img
        for q in (85, 72, 60):
            img = pix.tobytes("jpeg", jpg_quality=q)
            if len(img) <= IMG_MAX:
                return pix, img
    return pix, img


def run(doc, jobs, caller="", langs=None, workers=6):
    """jobs: [(pno, clip(표시 좌표) | None, kind, sparse, engine)] → (덩어리 목록, 쪽별 사용 엔진·오류)"""
    def one(job):
        pno, clip, kind, sparse, engine = job
        page = doc[pno]
        clip = clip or page.rect
        pix, png = _render(page, clip)
        try:
            lay = call_ocr(png, engine=engine, sparse=sparse, langs=langs, caller=caller)
        except Exception as e:  # noqa: BLE001
            return job, None, None, str(e)[:200]
        return job, lay, pix, None

    out, info = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, jobs))
    counters: dict[int, int] = {}
    for (pno, clip, kind, sparse, engine), lay, pix, err in results:
        page = doc[pno]
        if err:
            info.append({"page": pno + 1, "kind": kind, "error": err})
            continue
        segs = segments_from(page, pno, lay, clip or page.rect, pix, kind, sparse, counters.get(pno, 0))
        counters[pno] = counters.get(pno, 0) + len(segs)
        out += segs
        info.append({"page": pno + 1, "kind": kind, "engine": lay.get("engine"), "conf": lay.get("conf"), "segments": len(segs)})
    return out, info
