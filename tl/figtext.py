"""그림·스캔 위 글자 다루기(numpy) — 바탕색·글자색·굵기 재기, 글을 둘러싼 상자 찾기, 원래 글자 화소만 지우기.

2026-12-04 사용자 지적(그림 번역본): 도형 외곽선이 가려짐, 한 도형 안 글자 크기가 제각각, 원본에 없는 바탕색이 칠해짐,
제목 글자가 작아짐. 원인은 ① 글자 자리를 둘레 견본의 중앙값 색으로 네모나게 덮어(상자 둘레선·테두리색이 섞임)
② 한 도형 안의 줄을 따로 덩어리로 만들어 줄마다 따로 줄이고 ③ 그림 안 크기를 모두 대표 크기로 맞춘 것.
대책: 글자 화소만 바탕색으로 지우고(선·테두리는 그대로), 도형 안 줄은 한 덩어리로 묶어 도형 안쪽 전체를 자리로 쓰며,
크기는 대표 크기와 가까울 때만 맞춘다.
"""
from __future__ import annotations

import numpy as np
import pymupdf

DEBUG = None  # 개발용: 목록을 넣으면 상자 찾기 기록을 남김


def to_array(pix: pymupdf.Pixmap) -> np.ndarray:
    """Pixmap → 높이×너비×3(uint8, 복사본)."""
    if pix.colorspace is None or pix.colorspace.n != 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride // pix.n if pix.stride else pix.width, pix.n)
    return np.array(a[:, :pix.width, :3])


def to_pixmap(a: np.ndarray) -> pymupdf.Pixmap:
    a = np.ascontiguousarray(a[:, :, :3], dtype=np.uint8)
    return pymupdf.Pixmap(pymupdf.csRGB, a.shape[1], a.shape[0], a.tobytes(), 0)


def _clip(a, x0, y0, x1, y1):
    H, W = a.shape[:2]
    return max(0, int(x0)), max(0, int(y0)), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))


def ring_bg(a: np.ndarray, box, gap: int = 2, width: int = 5, inner: bool = False) -> np.ndarray:
    """글 상자의 바탕색. 상자를 글자 높이의 절반만큼 넓힌 곳에서 가장 흔한 '실제 색'을 고른다 — 압축 그림은 글자 둘레가
    얼룩져 상자 안만 보면 바탕이 흐려지고(2026-12-04 실측: 지운 자리가 바탕보다 밝은 얼룩으로 남음), 바깥 띠만 보면 한쪽에 붙은
    도형 테두리 색이 잡힌다('Cell membrane' 아래 상자 테두리). 같은 색이 드물면(사진 스캔) 16단계로 묶은 최빈값의 중앙값. gap·width는 옛 호출 호환용."""
    x0, y0, x1, y1 = box
    e = 0.5 * max(1.0, min(y1 - y0, x1 - x0))  # 글자 높이 = 짧은 변(세로로 돌린 줄은 상자 높이가 줄 길이)
    if inner:  # 1.7.3: 도형 안쪽 전체를 지울 때는 도형 안의 색만 — 넓히면 도형 밖 흰 바탕이 잡혀 채운 도형이 흰색으로 지워졌다
        e = 0.0
    X0, Y0, X1, Y1 = _clip(a, x0 - e, y0 - e, x1 + e, y1 + e)
    px = a[Y0:Y1, X0:X1].reshape(-1, 3)
    if not len(px):
        return np.array([255, 255, 255], float)
    q = px.astype(np.int64)
    key = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
    vals, cnt = np.unique(key, return_counts=True)
    if cnt.max() >= 0.15 * len(px):
        k = vals[np.argmax(cnt)]
        return np.array([(k >> 16) & 255, (k >> 8) & 255, k & 255], float)
    q = (px >> 4).astype(np.int32)
    key = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    vals, cnt = np.unique(key, return_counts=True)
    return np.median(px[key == vals[np.argmax(cnt)]], axis=0)


def fg_color(a: np.ndarray, box, bg) -> np.ndarray:
    x0, y0, x1, y1 = _clip(a, *box)
    blk = a[y0:y1, x0:x1].reshape(-1, 3).astype(float)
    if not len(blk):
        return np.zeros(3)
    d = np.abs(blk - bg).sum(axis=1)
    if d.max() < 60:
        return np.zeros(3) if bg.sum() > 380 else np.full(3, 255.0)
    sel = blk[d >= 0.75 * d.max()]
    return np.median(sel, axis=0)


def text_mask(blk: np.ndarray, bg, fg, loose: bool = False) -> np.ndarray:
    """바탕→글자색 사이에 놓인 화소(글자와 그 번짐)만 참. 테두리처럼 다른 색 선은 거른다."""
    v = (np.asarray(fg, float) - np.asarray(bg, float))
    n2 = float((v * v).sum()) or 1.0
    p = blk.astype(float) - bg
    t = (p @ v) / n2
    perp = np.sqrt(np.maximum(0.0, (p * p).sum(axis=-1) - t * t * n2))
    tol = max(30.0, 0.25 * np.sqrt(n2))  # 색이 다른 도형 테두리(주황·초록 등)는 바탕→글자색 선에서 벗어나 걸러진다
    return (t > (0.02 if loose else 0.15)) & (perp < tol)


def ink(a: np.ndarray, box, bg, fg) -> float:
    """글자 화소 비율(굵은 글자는 획이 두꺼워 커진다)."""
    x0, y0, x1, y1 = _clip(a, *box)
    blk = a[y0:y1, x0:x1]
    if not blk.size:
        return 0.0
    v = np.asarray(fg, float) - bg
    n2 = float((v * v).sum()) or 1.0
    t = ((blk.astype(float) - bg) @ v) / n2
    return float((t > 0.5).mean())


def thick(a: np.ndarray, box) -> float:
    """글자 획의 평균 두께(화소) — 2 × 글자 넓이 ÷ 글자 둘레 화소 수. 글자 모양(가로획이 긴 한글 등)에 덜 흔들린다.
    글자와 바탕 대비가 약하거나 글자 화소가 적으면 0."""
    x0, y0, x1, y1 = _clip(a, *box)
    blk = a[y0:y1, x0:x1]
    if blk.shape[0] < 4 or blk.shape[1] < 4:
        return 0.0
    g = blk[:, :, :3].astype(float).mean(axis=2)
    bg, fg = float(np.median(g)), float(np.percentile(g, 2))
    if abs(bg - fg) < 40:
        return 0.0
    on = (g < (bg + fg) / 2) if fg < bg else (g > (bg + fg) / 2)
    n = int(on.sum())
    if n < 30:
        return 0.0
    p = np.pad(on, 1)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return 2.0 * n / max(1, n - int(inner.sum()))


def stroke(a: np.ndarray, box, bg, fg) -> float:
    """획 굵기 ÷ 글자 높이 — 가로로 이어진 글자 화소 길이의 중앙값. 굵은 글자는 1.4배 안팎 커진다."""
    x0, y0, x1, y1 = _clip(a, *box)
    blk = a[y0:y1, x0:x1]
    if blk.shape[0] < 4 or blk.shape[1] < 4:
        return 0.0
    v = np.asarray(fg, float) - bg
    n2 = float((v * v).sum()) or 1.0
    on = (((blk.astype(float) - bg) @ v) / n2) > 0.5
    pad = np.zeros((on.shape[0], 1), bool)
    e = np.diff(np.hstack([pad, on, pad]).astype(np.int8), axis=1)
    starts, ends = np.where(e == 1), np.where(e == -1)
    runs = ends[1] - starts[1]
    if len(runs) < 6:
        return 0.0
    return float(np.median(runs)) / blk.shape[0]


def _far(a_line: np.ndarray, bg, thr=50.0) -> np.ndarray:
    return np.abs(a_line.astype(float) - bg).sum(axis=-1) > thr


def find_box(a: np.ndarray, box, bg, busy: np.ndarray):
    """글을 둘러싼 도형(테두리 있는 상자·원)을 찾는다. 돌려주는 값: (x0, y0, x1, y1, 모양) 또는 None.

    글 상자 가장자리에서 왼·오른·위·아래로 광선을 쏴 바탕색과 크게 다른(다른 글자가 아닌) 첫 화소를 테두리로 본다.
    네 변이 곧게 이어지면 네모, 네 방향 모두 닿기만 하면 원(안쪽 70%만 씀)."""
    H, W = a.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    lim_x, lim_y = int(0.45 * W), int(0.45 * H)

    def hit_h(y, sign):
        y = min(H - 1, max(0, int(y)))
        if sign > 0:
            xs = np.arange(min(W, x1 + 1), min(W, x1 + 1 + lim_x))
        else:
            xs = np.arange(max(0, x0 - 1), max(-1, x0 - 1 - lim_x), -1)
        if not len(xs):
            return None
        f = _far(a[y, xs], bg) & ~busy[y, xs]
        i = np.argmax(f)
        return int(xs[i]) if f[i] else None

    def hit_v(x, sign):
        x = min(W - 1, max(0, int(x)))
        if sign > 0:
            ys = np.arange(min(H, y1 + 1), min(H, y1 + 1 + lim_y))
        else:
            ys = np.arange(max(0, y0 - 1), max(-1, y0 - 1 - lim_y), -1)
        if not len(ys):
            return None
        f = _far(a[ys, x], bg) & ~busy[ys, x]
        i = np.argmax(f)
        return int(ys[i]) if f[i] else None

    def med(vals):
        vals = [v for v in vals if v is not None]
        return int(np.median(vals)) if len(vals) >= 2 else None

    ys = [y0 + 0.3 * h, (y0 + y1) / 2, y1 - 0.3 * h]
    xs = [x0 + 0.2 * w, (x0 + x1) / 2, x1 - 0.2 * w]
    L, R = med([hit_h(y, -1) for y in ys]), med([hit_h(y, 1) for y in ys])
    T, B = med([hit_v(x, -1) for x in xs]), med([hit_v(x, 1) for x in xs])
    if DEBUG is not None:
        DEBUG.append({"box": [round(v) for v in box], "LRTB": (L, R, T, B)})
    if None in (L, R, T, B):
        return None
    bw, bh = R - L, B - T
    if bw < w or bh < h or bw * bh > 0.4 * W * H:
        return None

    def edge_frac(vals2d):
        return float(vals2d.max(axis=0).mean()) if vals2d.size else 0.0

    def row_far(y, xa, xb):
        ya, yb = max(0, y - 1), min(H, y + 2)
        return _far(a[ya:yb, xa:xb], bg)

    def col_far(x, ya, yb):
        xa, xb = max(0, x - 1), min(W, x + 2)
        return _far(a[ya:yb, xa:xb], bg).T

    ix0, ix1 = int(L + 0.12 * bw), int(R - 0.12 * bw)
    iy0, iy1 = int(T + 0.15 * bh), int(B - 0.15 * bh)
    sides = [edge_frac(row_far(T, ix0, ix1)), edge_frac(row_far(B, ix0, ix1)),
             edge_frac(col_far(L, iy0, iy1)), edge_frac(col_far(R, iy0, iy1))]
    # 네모 변 바로 안쪽은 바탕색이어야 한다(속이 찬 원은 맨 위 줄 바깥이 흰색이라 변처럼 보이므로 거른다)
    def near(blk):
        return float((~_far(blk, bg)).mean()) if blk.size else 0.0
    inner = [near(a[min(H - 1, T + 4), ix0:ix1]), near(a[max(0, B - 4), ix0:ix1]),
             near(a[iy0:iy1, min(W - 1, L + 4)]), near(a[iy0:iy1, max(0, R - 4)])]
    if DEBUG is not None:
        DEBUG[-1].update(sides=[round(v, 2) for v in sides], inner=[round(v, 2) for v in inner])
    if min(sides) >= 0.5 and min(inner) >= 0.6:
        return (L, T, R, B, "rect")
    # 원·둥근 도형: 네 방향 거리가 엇비슷하고 테두리 색이 같을 때만
    cols = [a[int((y0 + y1) / 2), L], a[int((y0 + y1) / 2), R], a[T, int((x0 + x1) / 2)], a[B, int((x0 + x1) / 2)]]
    spread = max(np.abs(c.astype(float) - cols[0]).sum() for c in cols)
    if spread < 120 and 0.6 < bw / max(1, bh) < 1.7:
        cx, cy = (L + R) / 2, (T + B) / 2
        return (int(cx - 0.36 * bw), int(cy - 0.36 * bh), int(cx + 0.36 * bw), int(cy + 0.36 * bh), "round")
    return None


def free_x(a: np.ndarray, box, bg, busy: np.ndarray, cap: float) -> tuple[int, int]:
    """글 상자 왼쪽·오른쪽으로 비어 있는(바탕색) 거리(화소), cap까지."""
    H, W = a.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    rows = slice(max(0, y0), min(H, y1 + 1))
    out = []
    for xs in (np.arange(max(0, x0 - 1), max(-1, x0 - 1 - int(cap)), -1), np.arange(min(W, x1 + 1), min(W, x1 + 1 + int(cap)))):
        if not len(xs):
            out.append(0)
            continue
        f = (_far(a[rows][:, xs], bg, 60) & ~busy[rows][:, xs]).any(axis=0)
        out.append(int(np.argmax(f)) if f.any() else len(xs))
    return out[0], out[1]


def _long_runs(mask: np.ndarray, axis: int, minlen: float, lo: int = -1, hi: int = 10 ** 9) -> np.ndarray:
    """axis 방향(0=세로, 1=가로)으로 minlen 화소 이상 이어지고, [lo, hi] 밖까지 뻗은 참 구간만 참
    (글자와 그 번짐으로 이어진 구간은 글 상자 안에서 끝나므로 걸러진다)."""
    mm = mask if axis == 0 else mask.T
    n, w = mm.shape
    out = np.zeros_like(mm)
    if n < minlen:
        return out if axis == 0 else out.T
    pad = np.zeros((1, w), bool)
    d = np.diff(np.vstack([pad, mm, pad]).astype(np.int8), axis=0)
    for c in np.where((mm.sum(axis=0) >= minlen))[0]:
        st = np.where(d[:, c] == 1)[0]
        en = np.where(d[:, c] == -1)[0]
        for a0, b0 in zip(st, en):
            if b0 - a0 >= minlen and (a0 < lo or b0 > hi):
                out[a0:b0, c] = True
    return out if axis == 0 else out.T


def _labels(mask: np.ndarray) -> np.ndarray:
    """8방향으로 이어진 참 화소 덩어리마다 번호(1부터, 거짓은 0). scipy 없이 행마다 이어진 구간을 이웃 행과 합친다."""
    h, w = mask.shape
    pad = np.zeros((h, 1), bool)
    d = np.diff(np.hstack([pad, mask, pad]).astype(np.int8), axis=1)
    runs = []  # (행, 시작, 끝(포함 안 함))
    row_runs = []
    for y in range(h):
        st = np.flatnonzero(d[y] == 1)
        en = np.flatnonzero(d[y] == -1)
        row_runs.append(list(range(len(runs), len(runs) + len(st))))
        runs.extend((y, int(a), int(b)) for a, b in zip(st, en))
    par = list(range(len(runs)))

    def find(k):
        while par[k] != k:
            par[k] = par[par[k]]
            k = par[k]
        return k
    for y in range(1, h):
        prev = row_runs[y - 1]
        if not prev:
            continue
        j = 0
        for k in row_runs[y]:
            _, a, b = runs[k]
            while j < len(prev) and runs[prev[j]][2] < a:  # 이전 행 구간 끝이 a-1보다 앞이면 건너뜀(대각선 이웃 포함)
                j += 1
            t = j
            while t < len(prev) and runs[prev[t]][1] <= b:
                ra, rb = find(k), find(prev[t])
                if ra != rb:
                    par[ra] = rb
                t += 1
    lab = np.zeros((h, w), np.int32)
    for k, (y, a, b) in enumerate(runs):
        lab[y, a:b] = find(k) + 1
    return lab


def _curves(big: np.ndarray, inner) -> np.ndarray:
    """1.7.3: 글 상자를 지나는 가늘고 긴 곡선·화살표(곧지 않아 '긴 선' 판정에 안 걸리는 것) — 지우지 않을 화소.
    글자 한 자 크기의 덩어리들과 견줘 2.5배 넘게 길고, 차지한 네모 넓이의 18% 미만만 칠해진(가는 곡선) 덩어리.
    기울어진 글(방사형 차트의 'ARC-AGI'·'Science', 세로로 돈 'Mathematical')은 인식 상자가 비스듬한 글을 감싸는 큰 네모라
    바로 옆 화살표 곡선이 상자 안에 들어와 통째로 지워졌다(2026-12-10 영어 논문 그림 6). inner=(y0, y1, x0, x1) 글 상자."""
    out = np.zeros(big.shape, bool)
    if big.size > 900_000 or not big.any():
        return out
    lab = _labels(big)
    y0, y1, x0, x1 = inner
    ids = np.unique(lab[y0:y1, x0:x1])
    ids = ids[ids > 0]
    if not len(ids):
        return out
    info = []
    for i in ids:
        ys, xs = np.nonzero(lab == i)
        info.append((i, int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()), len(ys)))
    sizes = sorted(max(b - a, d - c) + 1 for (_, a, b, c, d, n) in info if n >= 4)
    if len(sizes) < 3:
        return out
    g = sizes[len(sizes) // 2]
    for i, a, b, c, d, n in info:
        hh, ww = b - a + 1, d - c + 1
        if max(hh, ww) > 2.5 * g and n < 0.18 * hh * ww:
            out |= lab == i
    return out


def erase(a: np.ndarray, box, pad: float = 0.0, vert: bool | None = None, others=None, inner: bool = False, text_h: float | None = None) -> bool:
    """상자 안의 글자 화소만 둘레 바탕색으로 바꾼다(제자리 수정). 선·도형 테두리는 색이 다르거나 상자 밖까지 곧게 이어져 남는다.
    others: 같은 그림의 다른 글 줄 상자(배열 좌표) — 이웃 글자는 '밖에서 들어온 도형'으로 보지 않는다(1.6.7)."""
    x0, y0, x1, y1 = box
    # 1.4.0: 세로로 돌린 줄(상자가 가로보다 세로로 긺)은 짧은 변이 글자 높이이고, 줄 방향이 세로다
    if vert is None:
        vert = (y1 - y0) > 1.5 * (x1 - x0)
    h = max(1.0, (x1 - x0) if vert else (y1 - y0))
    if text_h:  # 1.7.19: 덧쓰기(칸 전체)는 칸 높이가 아니라 글자 높이로 '긴 선'을 가린다 — 칸이 크면 칸을 지나는 안내선이 짧다고 보아 지워졌다
        h = max(1.0, min(h, text_h))
    p = max(1.0, pad)
    bx = _clip(a, x0 - p, y0 - p, x1 + p, y1 + p)
    if bx[2] <= bx[0] or bx[3] <= bx[1]:
        return False
    bg = ring_bg(a, (x0, y0, x1, y1), inner=inner)
    fg = fg_color(a, bx, bg)
    blk = a[bx[1]:bx[3], bx[0]:bx[2]]
    core = text_mask(blk, bg, fg)
    halo = text_mask(blk, bg, fg, loose=True)
    grow = core.copy()  # 글자 둘레 번짐까지(글자 높이의 8%, 2~12화소)
    for _ in range(int(min(12, max(2, round(0.08 * h))))):
        g2 = grow.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            g2 |= np.roll(np.roll(grow, dy, 0), dx, 1)
        grow = g2
    dist = np.abs(blk.astype(float) - bg).sum(axis=-1)
    # 글자 바로 둘레의 번짐과 압축 얼룩(바탕보다 어두운 테두리 얼룩 포함). 압축 그림은 얼룩이 글자에서 꽤 멀리까지 번져
    # 글 상자(조금 넓힌) 안에서 바탕과 다른 화소는 모두 지운다 — 상자 밖으로 이어지는 선은 아래에서 지킨다
    m = core | (grow & halo) | (dist > 20)
    # 도형 테두리·구분선·눈금선: 글자 높이보다 길게 곧게 이어지는 선(세로 1.3배, 가로 3배 이상)은 지우지 않는다.
    # 글 상자 밖까지 넓혀 재야 상자 안에서 끊긴 선도 알아본다(2026-12-04 실측: 글이 상자 테두리에 걸친 칸에서 테두리가 끊김)
    ex = _clip(a, bx[0] - 1.5 * h, bx[1] - 1.5 * h, bx[2] + 1.5 * h, bx[3] + 1.5 * h)
    big = np.abs(a[ex[1]:ex[3], ex[0]:ex[2]].astype(float) - bg).sum(axis=-1) > 40
    oy, ox = bx[1] - ex[1], bx[0] - ex[0]
    q = 0.3 * h
    lv, lh = (3.0, 1.3) if vert else (1.3, 3.0)  # 줄 방향으로는 글자가 길게 이어지므로 더 긴 선만 선으로 본다
    keep = (_long_runs(big, 0, lv * h, int(oy - q), int(oy + (bx[3] - bx[1]) + q))
            | _long_runs(big, 1, lh * h, int(ox - q), int(ox + (bx[2] - bx[0]) + q)))
    k2 = keep.copy()  # 선 가장자리의 번진 화소까지
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        k2 |= np.roll(np.roll(keep, dy, 0), dx, 1)
    # 선 위에 겹친 진한 글자 화소는 지운다(선 색이 글자색과 다르면 선은 남고 글자 조각만 사라진다)
    v = np.asarray(fg, float) - bg
    strong = (((blk.astype(float) - bg) @ v) / (float((v * v).sum()) or 1.0)) > 0.5
    m &= ~(k2[oy:oy + m.shape[0], ox:ox + m.shape[1]] & ~(strong & core))
    # 1.6.7: 글 상자 안의 아주 옅은 글자 테두리(바탕과 채널 합 10~20 차이)도 지운다 — 남으면 번역문 옆에 영문 윤곽이 비쳐 보였다
    t2 = np.zeros(m.shape, bool)
    e = 0.3 * h  # 1.7.24: 0.15→0.3, 옅은 테두리 기준 10→4 — 줄 바탕 중앙값으로 채우므로 바탕 화소를 더 지워도 티가 안 난다
    t2[max(0, int(y0 - bx[1] - e)):max(0, int(np.ceil(y1 - bx[1] + e))), max(0, int(x0 - bx[0] - e)):max(0, int(np.ceil(x1 - bx[0] + e)))] = True
    m |= t2 & (dist > 4) & ~k2[oy:oy + m.shape[0], ox:ox + m.shape[1]]  # 긴 선(밑줄·표 선)은 남긴다
    # 1.6.7: 글 상자 밖에서 들어온 도형·기호는 지우지 않는다 — 넓힌 상자(bx) 바깥에서 이어져 들어오는 진한 화소 덩어리(둥근 테두리,
    # 글머리 막대, 이웃 글자)는 글 상자(box) 바깥쪽 부분을 남긴다. 둥근 이름표 테두리는 곧은 선이 아니고 사진 스캔에서는 기울어
    # 위 '긴 선' 판정에 걸리지 않아 위아래 테두리가 지워졌다(2026-12-10 센서 카탈로그 '특징'·'사양' 제목).
    # 글 상자 안의 화소는 그대로 지운다 — 표 선에 닿은 글자도 글자 부분은 사라진다.
    ox2, oy2 = bx[0] - ex[0], bx[1] - ex[1]
    d0 = (max(0, ox2 - 2), max(0, oy2 - 2), min(big.shape[1], ox2 + m.shape[1] + 2), min(big.shape[0], oy2 + m.shape[0] + 2))
    bd = big[d0[1]:d0[3], d0[0]:d0[2]].copy()
    for ob in others or ():  # 이웃 글 줄(조금 넓혀)은 지키지 않는다 — 촘촘한 표 머리칸에서 이웃 줄 글자가 남았다
        oe = 0.25 * max(1.0, min(ob[2] - ob[0], ob[3] - ob[1]))
        X0, Y0 = int(ob[0] - oe) - ex[0] - d0[0], int(ob[1] - oe) - ex[1] - d0[1]
        X1, Y1 = int(np.ceil(ob[2] + oe)) - ex[0] - d0[0], int(np.ceil(ob[3] + oe)) - ex[1] - d0[1]
        if X1 > 0 and Y1 > 0 and X0 < bd.shape[1] and Y0 < bd.shape[0]:
            bd[max(0, Y0):Y1, max(0, X0):X1] = False
    inner = np.zeros(bd.shape, bool)
    inner[oy2 - d0[1]:oy2 - d0[1] + m.shape[0], ox2 - d0[0]:ox2 - d0[0] + m.shape[1]] = True
    reach = bd & ~inner
    crossing = False  # 1.7.3: 상자 밖에서 들어와 글 상자 안까지 이어진 화소가 있는가(곡선 검사는 이때만 — 덩어리 번호 매기기가 느림)
    if reach.any():
        for _ in range(int(bd.shape[0] + bd.shape[1])):
            g = reach.copy()
            g[1:, :] |= reach[:-1, :]
            g[:-1, :] |= reach[1:, :]
            g[:, 1:] |= reach[:, :-1]
            g[:, :-1] |= reach[:, 1:]
            g[1:, 1:] |= reach[:-1, :-1]
            g[:-1, :-1] |= reach[1:, 1:]
            g[1:, :-1] |= reach[:-1, 1:]
            g[:-1, 1:] |= reach[1:, :-1]
            g &= bd
            if (g == reach).all():
                break
            reach = g
        rk = reach[oy2 - d0[1]:oy2 - d0[1] + m.shape[0], ox2 - d0[0]:ox2 - d0[0] + m.shape[1]]
        r2 = rk.copy()  # 테두리 가장자리의 번진 화소까지
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            r2 |= np.roll(np.roll(rk, dy, 0), dx, 1)
        tight = np.zeros(m.shape, bool)
        tx0, ty0 = int(round(x0 - bx[0])), int(round(y0 - bx[1]))
        tx1, ty1 = int(round(x1 - bx[0])), int(round(y1 - bx[1]))
        tight[max(0, ty0):max(0, ty1), max(0, tx0):max(0, tx1)] = True
        m &= ~(r2 & ~tight)
        crossing = bool((rk & tight).any())
    # 1.8.0: 범례 색 표시(동그라미·네모)처럼 글자색과 다른 색의 작은 덩어리는 남긴다 — 인식 상자가 범례 표시까지 덮으면
    # 바탕과 다른 화소를 모두 지워 표시가 사라졌다(2026-12-12 중국어 논문 그림 1: '目标检测/分割'·'场景描述/问答' 앞 노랑·하늘색 원).
    # 바탕→글자색 선에서 벗어난 색(text_mask가 거르는 색)이면서 글자 높이의 30% 넘게 뭉친 덩어리만 — 압축 얼룩·번짐은 작아서 지워진다.
    mk = _markers(blk, bg, fg, h)
    if mk is not None:
        m &= ~mk
    # 1.7.3: 글 상자를 지나는 가는 곡선·화살표는 남긴다(곧은 선은 위 '긴 선'이 지킨다)
    # 1.7.23: 곧은 선(테두리)은 빼고 본다 — 테두리에 닿은 글자가 테두리와 한 덩어리가 되어 '곡선'으로 남았다(칸 안쪽 지우기를
    # 글자 높이 기준으로 바꾼 뒤 임상 논문 흐름도 'Allocated'가 남음)
    cv = _curves(big & ~k2, (oy, oy + m.shape[0], ox, ox + m.shape[1])) if crossing else None
    if cv is not None and cv.any():
        c2 = cv.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            c2 |= np.roll(np.roll(cv, dy, 0), dx, 1)
        m &= ~c2[oy:oy + m.shape[0], ox:ox + m.shape[1]]
    # 채울 색: 둘레에서 바탕에 가까운 화소들의 평균 — 압축 그림은 바탕에 잔무늬가 있어 최빈값 한 색으로 칠하면 얼룩처럼 보인다
    # (글 상자 바깥 띠에서 — 상자 안은 글자 둘레 얼룩이 섞여 어둡다)
    exa = a[ex[1]:ex[3], ex[0]:ex[2]].astype(float)
    ring = np.ones(exa.shape[:2], bool)
    ring[oy:oy + m.shape[0], ox:ox + m.shape[1]] = False
    ring &= np.abs(exa - bg).sum(axis=-1) <= 15
    fill = np.median(exa[ring], axis=0) if ring.sum() >= 20 else bg
    # 1.7.24: 줄(화소 행)마다 그 행의 바탕 화소 중앙값으로 채운다 — 한 색(둘레 중앙값)으로 칠하면 바탕이 조금만 달라도(표의 줄무늬 행:
    # 흰 행과 옅은 파랑 행이 둘레에 함께 잡힘) 지운 글자 모양이 옅게 남아 영어가 비쳐 보였다(2026-12-12 임상 논문 그림 2 표 행 이름)
    M = np.zeros(exa.shape[:2], bool)
    M[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m
    valid = ~M & (np.abs(exa - bg).sum(axis=-1) <= 45)  # 줄무늬 행(옅은 파랑)도 바탕으로 — 글자·선(더 진함)은 빼고
    out = np.empty(exa.shape, float)
    out[:] = fill
    xa_, xb_ = ox, ox + m.shape[1]  # 지우는 상자(둘레 포함) 폭 안의 바탕만 — 넓히면 작은 색 상자 밖 흰 바탕이 섞인다
    for r in np.flatnonzero(M.any(axis=1)):
        v = exa[r, xa_:xb_][valid[r, xa_:xb_]]
        if len(v) >= 8:
            out[r] = np.median(v, axis=0)
    blk[m] = np.round(out[oy:oy + m.shape[0], ox:ox + m.shape[1]][m]).astype(np.uint8)
    return True


def _markers(blk: np.ndarray, bg, fg, h: float):
    """글자색이 아닌 색으로 칠한 작은 도형(범례 표시) 화소 — 없으면 None."""
    p = blk.astype(float)
    dist = np.abs(p - bg).sum(axis=-1)
    v = np.asarray(fg, float) - np.asarray(bg, float)
    n2 = float((v * v).sum()) or 1.0
    q = p - bg
    t = (q @ v) / n2
    perp = np.sqrt(np.maximum(0.0, (q * q).sum(axis=-1) - t * t * n2))
    sat = p.max(axis=-1) - p.min(axis=-1)
    fsat = float(np.max(fg) - np.min(fg))
    # 글자가 무채색이면 채도 있는 화소는 글자가 아니다(옅은 하늘색 표시도 잡히게). 글자가 색 글자면 글자색 선에서 벗어난 것만
    off = (dist > 40) & (((sat > 35) & (fsat < 30)) | ((perp > max(40.0, 0.2 * np.sqrt(n2))) & (sat > 35)))
    if off.sum() < max(6, 0.04 * h * h):
        return None
    lab = _labels(off)
    keep = np.zeros(off.shape, bool)
    for k in np.unique(lab[lab > 0]):
        ys, xs = np.nonzero(lab == k)
        hh, ww = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        if hh >= 0.3 * h and ww >= 0.3 * h and len(ys) >= 0.5 * hh * ww and hh <= 2.5 * h and ww <= 2.5 * h:
            keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1] |= (lab[ys.min():ys.max() + 1, xs.min():xs.max() + 1] == k)
    if not keep.any():
        return None
    k2 = keep.copy()  # 가장자리 번짐(바탕과 섞인 테두리 화소)까지
    for _ in range(2):
        g = k2.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            g |= np.roll(np.roll(k2, dy, 0), dx, 1)
        k2 = g & (dist > 15)
    return k2 | keep


def hexc(c) -> str:
    return "#%02X%02X%02X" % tuple(int(max(0, min(255, round(float(v))))) for v in list(c)[:3])
