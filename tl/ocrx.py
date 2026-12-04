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

import pymupdf

OCR_URL = os.environ.get("OCR_URL", "https://web-reader-mcp-five.vercel.app/api/mcp")
OCR_KEY = os.environ.get("OCR_KEY", "")
DPI = 200
LETTER = re.compile(r"[A-Za-zÀ-ɏͰ-ϿЀ-ӿ가-힣぀-ヿ一-鿿]")
_CTX = None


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
    """한 줄로 읽힌 글이 단 사이를 건너뛰면(낱말 사이가 글자 높이의 2배 넘게 벌어짐) 나눈다 — 2단 스캔에서 구글이 좌우 단을 한 줄로 묶는 경우."""
    out = []
    for l in lines:
        ws = [w for w in (l.get("words") or []) if w.get("bbox")]
        if len(ws) < 2:
            out.append(l)
            continue
        ws.sort(key=lambda w: w["bbox"]["x0"])
        h = statistics.median(w["bbox"]["y1"] - w["bbox"]["y0"] for w in ws) or 1
        gaps = [ws[i + 1]["bbox"]["x0"] - ws[i]["bbox"]["x1"] for i in range(len(ws) - 1)]
        cut = max(0.6 * h, 2.5 * max(1, statistics.median(gaps)))  # 보통 낱말 사이는 글자 높이의 0.5배 미만(실측 99%)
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


def segments_from(page, pno, layout, clip: pymupdf.Rect, pix: pymupdf.Pixmap, kind: str, sparse: bool, start_n: int):
    """인식 결과(픽셀) → 덩어리(쪽 좌표). clip은 그림을 그린 쪽 영역(표시 좌표)."""
    W = layout.get("width") or pix.width
    sx = clip.width / W
    sy = clip.height / (layout.get("height") or pix.height)
    lines = _split_columns([l for l in layout.get("lines") or [] if l.get("text") and LETTER.search(l["text"]) and (l.get("conf") or 0) >= 40])
    lines.sort(key=lambda l: (str(l.get("para")), l["bbox"]["y0"]))
    segs, n = [], start_n
    der = page.derotation_matrix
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
                     "chars": len(text), "ocr": {"bg": bg, "conf": conf, "engine": layout.get("engine")}})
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


def _render(page, clip, dpi=DPI):
    pix = page.get_pixmap(dpi=dpi, clip=clip)
    png = pix.tobytes("png")
    if len(png) > 3_500_000:  # 사진 스캔은 JPEG로(전송 상한)
        png = pix.tobytes("jpeg", jpg_quality=85)
    return pix, png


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
