"""그림 사용 집계(2026-12-13) — 원본은 agent-relay-mcp/lib/imgcount.js(같은 키·같은 셈법, 고칠 때 함께 고칠 것).

계정에서 부른 결과의 그림 장수·추정 토큰만 센다(중계 서버 키 relay·자동 점검 키 monitor 경유분은 중계 서버가 센다).
키: wi:<YYYY-MM-DD 한국시간>:callers, wi:<날짜>:<caller> 해시 필드 "account|translate-layout|<도구>"=장수, "#tok"=추정 토큰. 90일 보관.
"""
from __future__ import annotations

import re
import time

from . import store

SKIP = {"relay", "monitor"}


def dims(b64: str):
    import base64, struct
    try:
        b = base64.b64decode((b64 or "")[:120000] + "===")
    except Exception:
        return None
    if len(b) > 24 and b[:2] == b"\x89P":
        return struct.unpack(">II", b[16:24])
    if len(b) > 4 and b[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(b):
            if b[i] != 0xFF:
                i += 1
                continue
            m = b[i + 1]
            if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
                h, w = struct.unpack(">HH", b[i + 5:i + 9])
                return (w, h)
            if m == 0xD8 or m == 0x01 or 0xD0 <= m <= 0xD7:
                i += 2
                continue
            i += 2 + struct.unpack(">H", b[i + 2:i + 4])[0]
    return None


def tokens(w, h):
    import math
    if not w or not h:
        return 1568
    sc = min(1.0, 2576 / max(w, h))
    W, H = max(1, round(w * sc)), max(1, round(h * sc))
    t = math.ceil(W / 28) * math.ceil(H / 28)
    if t > 4784:
        f = math.sqrt(4784 / t)
        W, H = int(W * f), int(H * f)
        t = math.ceil(W / 28) * math.ceil(H / 28)
    return t



def record(caller: str, msgs: list, outs: list):
    if caller in SKIP or not store.URL:
        return
    per = {}
    for m, o in zip([m for m in msgs if "id" in m and m.get("method")], outs):
        if m.get("method") != "tools/call":
            continue
        tool = re.sub(r"[^A-Za-z0-9._@-]", "", str((m.get("params") or {}).get("name") or ""))[:80]
        for c in ((o or {}).get("result") or {}).get("content") or []:
            if isinstance(c, dict) and c.get("type") == "image" and c.get("data"):
                d = dims(c["data"])
                a = per.setdefault(tool, [0, 0])
                a[0] += 1
                a[1] += tokens(*d) if d else 1568
    if not per:
        return
    day = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 9 * 3600))
    c = re.sub(r"[^A-Za-z0-9._@-]", "", caller)[:64] or "(none)"
    h, st, ttl = f"wi:{day}:{c}", f"wi:{day}:callers", str(90 * 86400)
    cmds = [["SADD", st, c]]
    for tool, (k, t) in per.items():
        f = f"account|translate-layout|{tool}"
        cmds += [["HINCRBY", h, f, k], ["HINCRBY", h, f + "#tok", t]]
    cmds += [["EXPIRE", st, ttl], ["EXPIRE", h, ttl]]
    try:
        store._pipe(cmds)
    except Exception as e:  # noqa: BLE001
        print(f"[img] 기록 실패: {e}", flush=True)
