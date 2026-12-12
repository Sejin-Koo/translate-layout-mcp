"""1.7.18: 그림 속 네모 칸 찾기(doc_preview가 칸마다 번호와 pt 좌표를 주어 덧쓰기 자리를 정확히 고르게)."""
import numpy as np
def _run(m) -> int:
    """참인 칸이 가장 길게 이어진 길이."""
    best = cur = 0
    for v in m:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def find_rects(gray, minw=20, minh=8, dark=170):
    """회색조 배열에서 테두리 상자(네모 칸) 찾기 — 위아래 가로선과 좌우 세로선이 모두 있는 것."""
    H, W = gray.shape
    d = gray < dark
    segs = []  # (y, x0, x1)
    for y in range(H):
        row = d[y]
        if row.sum() < minw:
            continue
        x = np.flatnonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))
        for a, b in zip(x[::2], x[1::2]):
            if b - a >= minw:
                segs.append((y, int(a), int(b)))
    # 두께 합치기
    lines = []
    for y, a, b in segs:
        for L in lines:
            if abs(L[1] - a) <= 2 and abs(L[2] - b) <= 2 and 0 < y - L[3] <= 1:
                L[3] = y
                break
        else:
            lines.append([y, a, b, y])
    out = []
    for i, t in enumerate(lines):
        for bt in lines[i + 1:]:
            if abs(t[1] - bt[1]) > 3 or abs(t[2] - bt[2]) > 3:
                continue
            h = bt[0] - t[3]
            if h < minh or h > 0.6 * H:
                continue
            y0, y1 = t[3] + 1, bt[0]
            x0, x1 = min(t[1], bt[1]), max(t[2], bt[2]) - 1
            lc = d[y0:y1, max(0, x0):x0 + 3].any(axis=1)
            rc = d[y0:y1, x1 - 2:x1 + 1].any(axis=1)
            # 1.7.24: 옆변이 중간에 길게 끊기면(위 상자 아랫변 ~ 아래 상자 아랫변처럼 두 상자 사이 틈을 낀 것) 상자가 아니다 —
            # 85%만 차면 통과해 두 상자 사이 화살표까지 칸 안으로 잡혀 지워졌다(2026-12-12 임상 논문 그림 1 '분석' 옆 화살표)
            gap = max(3, int(0.06 * h))
            if lc.mean() > 0.85 and rc.mean() > 0.85 and _run(~lc) <= gap and _run(~rc) <= gap:
                out.append((x0, t[0], x1 + 1, bt[3] + 1))
                break
    # 큰 상자 안에 작은 상자가 있으면 둘 다 둔다(노드 vs 그림 틀); 거의 같은 것은 하나로
    res = []
    for r in sorted(out, key=lambda r: (r[2] - r[0]) * (r[3] - r[1])):
        def iou(p, q):
            ix = max(0, min(p[2], q[2]) - max(p[0], q[0]))
            iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
            u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix * iy
            return ix * iy / u if u else 0
        if any(iou(r, q) > 0.6 for q in res):  # 둥근 상자·두꺼운 테두리는 안팎 선으로 여러 번 잡힌다
            continue
        res.append(r)
    return res
