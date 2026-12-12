"""1.7.18: 그림 속 네모 칸 찾기(doc_preview가 칸마다 번호와 pt 좌표를 주어 덧쓰기 자리를 정확히 고르게)."""
import numpy as np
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
            l = d[y0:y1, max(0, x0):x0 + 3].any(axis=1).mean()
            r = d[y0:y1, x1 - 2:x1 + 1].any(axis=1).mean()
            if l > 0.85 and r > 0.85:
                out.append((x0, t[0], x1 + 1, bt[3] + 1))
                break
    # 큰 상자 안에 작은 상자가 있으면 둘 다 둔다(노드 vs 그림 틀); 거의 같은 것은 하나로
    res = []
    for r in sorted(out, key=lambda r: (r[2] - r[0]) * (r[3] - r[1])):
        if any(abs(r[0] - q[0]) <= 3 and abs(r[1] - q[1]) <= 3 and abs(r[2] - q[2]) <= 3 and abs(r[3] - q[3]) <= 3 for q in res):
            continue
        res.append(r)
    return res
