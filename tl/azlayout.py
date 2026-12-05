"""Azure Document Intelligence(Layout)로 스캔 쪽의 표 칸 경계를 받는다(1.6.0, 2026-12-06).

글자·낱말 위치는 구글 글자 인식 것을 그대로 쓰고, 여기서는 '어느 낱말이 어느 칸인가'를 가르는 칸 영역만 가져온다.
(Azure의 글자는 쓰지 않는다 — 돌린 표에서 칸 안 줄 순서가 뒤섞이고 숫자 옆 화살표를 숫자로 읽는 일이 있었다.)
자체 묶기 규칙은 여러 층 머리칸·합친 칸·줄 간격이 좁은 선 없는 표에서 틀렸다(어려운 표 8쪽: LlamaParse 칸 기준 212칸 중 169칸,
Azure는 209칸).

환경변수: AZURE_DI_KEY · AZURE_DI_ENDPOINT(없으면 꺼짐), AZ_TABLES=off(끄기), AZ_MONTH_LIMIT(월 쪽 수, 기본 450 — 무료 등급 500쪽),
AZ_WAIT_SEC(기본 25). 한 쪽 그림을 한 요청으로 보낸다(무료 등급은 요청당 2쪽·4MB).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

from . import store

API = "2024-11-30"


def configured() -> bool:
    return bool(os.environ.get("AZURE_DI_KEY") and os.environ.get("AZURE_DI_ENDPOINT")) and os.environ.get("AZ_TABLES", "").lower() != "off"


def _month() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=9)).strftime("%Y%m")


def used() -> int:
    try:
        return store.get_int(f"az:use:{_month()}")
    except Exception:  # noqa: BLE001
        return 0


def limit() -> int:
    return int(os.environ.get("AZ_MONTH_LIMIT") or 450)


def table_like(lines) -> bool:
    """표가 있어 보이는 쪽인가 — 같은 높이에 따로 떨어진 줄이 3개 이상인 행이 3개 이상이거나, 숫자뿐인 줄이 8개 이상."""
    ls = [l for l in lines if l.get("text", "").strip() and int(l.get("rot") or 0) % 180 == 0]
    if sum(1 for l in ls if not any(ch.isalpha() for ch in l["text"])) >= 8:
        return True
    rows, used_ = 0, set()
    ls.sort(key=lambda l: l["bbox"]["y0"])
    for i, l in enumerate(ls):
        if i in used_:
            continue
        yc = (l["bbox"]["y0"] + l["bbox"]["y1"]) / 2
        same = [j for j, o in enumerate(ls) if j not in used_ and o["bbox"]["y0"] <= yc <= o["bbox"]["y1"]]
        used_.update(same)
        if len(same) >= 3:
            rows += 1
    return rows >= 3


def cells(img: bytes, mime: str = "image/png") -> list[dict] | None:
    """쪽 그림 → [{"t": 표 번호, "r": 행, "c": 열, "rs": 행 합침, "cs": 열 합침, "box": [x0, y0, x1, y1](그림 화소)}].
    꺼져 있거나 월 한도를 넘었거나 실패하면 None(부르는 쪽은 자체 묶기로 처리)."""
    if not configured() or used() >= limit():
        return None
    key = os.environ["AZURE_DI_KEY"]
    url = os.environ["AZURE_DI_ENDPOINT"].rstrip("/") + f"/documentintelligence/documentModels/prebuilt-layout:analyze?api-version={API}"
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, data=img, method="POST", headers={
            "Ocp-Apim-Subscription-Key": key, "Content-Type": mime}), timeout=30)
        op = r.headers.get("Operation-Location")
        try:
            store.incr(f"az:use:{_month()}")
        except Exception:  # noqa: BLE001
            pass
        end = time.time() + float(os.environ.get("AZ_WAIT_SEC") or 25)
        res = None
        while time.time() < end:
            j = json.load(urllib.request.urlopen(urllib.request.Request(op, headers={"Ocp-Apim-Subscription-Key": key}), timeout=30))
            if j.get("status") == "succeeded":
                res = j.get("analyzeResult") or {}
                break
            if j.get("status") == "failed":
                return None
            time.sleep(1.0)
        if res is None:
            return None
    except Exception:  # noqa: BLE001
        return None
    out = []
    for ti, t in enumerate(res.get("tables") or []):
        for c in t.get("cells") or []:
            br = (c.get("boundingRegions") or [{}])[0].get("polygon") or []
            if len(br) < 8:
                continue
            xs, ys = br[0::2], br[1::2]
            out.append({"t": ti, "r": c.get("rowIndex", 0), "c": c.get("columnIndex", 0), "rs": c.get("rowSpan", 1),
                        "cs": c.get("columnSpan", 1), "box": [min(xs), min(ys), max(xs), max(ys)]})
    return out


def assign(lines: list[dict], cs: list[dict], k: float = 1.0) -> list[dict]:
    """줄을 낱말 단위로 칸에 배정해, 한 줄이 여러 칸에 걸치면 칸마다 조각으로 나눈다. 칸에 든 조각에는 "cell" = "표-행-열"을 붙인다.
    k = 칸 좌표(그림 화소) ÷ 줄 좌표(인식 좌표) 배율. 표 밖 줄은 그대로 둔다."""
    if not cs:
        return lines
    boxes = [(c, [v / k for v in c["box"]]) for c in cs]

    def find(b):
        x, y = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2
        best, ba = None, None
        for c, bx in boxes:
            if bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]:
                a = (bx[2] - bx[0]) * (bx[3] - bx[1])
                if ba is None or a < ba:  # 겹치면 작은 칸(합친 칸보다 낱칸)
                    best, ba = c, a
        return f'{best["t"]}-{best["r"]}-{best["c"]}' if best else None

    out = []
    for l in lines:
        ws = [w for w in (l.get("words") or []) if w.get("bbox")]
        if not ws:
            cid = find(l["bbox"])
            out.append(dict(l, cell=cid) if cid else l)
            continue
        runs = []
        for w in ws:
            cid = find(w["bbox"])
            if runs and runs[-1][0] == cid:
                runs[-1][1].append(w)
            else:
                runs.append([cid, [w]])
        if len(runs) == 1 and runs[0][0] is None:
            out.append(l)
            continue
        for cid, wl in runs:
            text = ""
            for i, w in enumerate(wl):
                text += w["text"] + (" " if w.get("sp", True) and i < len(wl) - 1 else "")
            fr = dict(l, text=text.strip(), words=wl,
                      bbox={"x0": min(w["bbox"]["x0"] for w in wl), "y0": min(w["bbox"]["y0"] for w in wl),
                            "x1": max(w["bbox"]["x1"] for w in wl), "y1": max(w["bbox"]["y1"] for w in wl)})
            if cid:
                fr["cell"] = cid
            else:
                fr.pop("cell", None)
            out.append(fr)
    return out
