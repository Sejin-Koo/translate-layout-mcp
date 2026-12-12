"""임시 보관소 — Upstash Redis REST (중계 서버와 같은 데이터베이스, 키 접두어 tl:).

모든 값에 만료 시간(기본 1시간)을 건다. 원본·결과 파일은 900KB 조각으로 나눠 둔다
(한 요청 크기 상한을 피하기 위함). 환경변수가 없으면 메모리 보관소로 동작한다(로컬 시험용).
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.request

URL = os.environ.get("KV_REST_API_URL", "").rstrip("/")
TOKEN = os.environ.get("KV_REST_API_TOKEN", "")
TTL = int(os.environ.get("TL_TTL_SEC", "21600"))  # 기본 6시간(2026-12-12 사용자 결정 — 후속 질문까지 같은 첨부를 다시 쓰게)
CHUNK = 900_000
PREFIX = "tl:"

_mem: dict[str, tuple[float, str]] = {}


def _cmd(*args):
    if not URL:
        return _mem_cmd(*args)
    req = urllib.request.Request(URL, data=json.dumps([str(a) for a in args]).encode(), method="POST",
                                 headers={"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        out = json.loads(r.read())
    if "error" in out:
        raise RuntimeError("보관소 오류: " + str(out["error"]))
    return out.get("result")


def _pipe(cmds):
    if not URL:
        return [_mem_cmd(*c) for c in cmds]
    req = urllib.request.Request(URL + "/pipeline", data=json.dumps([[str(a) for a in c] for c in cmds]).encode(), method="POST",
                                 headers={"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    return [o.get("result") for o in out]


def _mem_cmd(op, key=None, *rest):
    now = time.time()
    for k in [k for k, (exp, _) in _mem.items() if exp < now]:
        _mem.pop(k, None)
    op = op.upper()
    if op == "SET":
        val = rest[0]
        ex = int(rest[2]) if len(rest) >= 3 and str(rest[1]).upper() == "EX" else TTL
        _mem[key] = (now + ex, val)
        return "OK"
    if op == "GET":
        v = _mem.get(key)
        return v[1] if v else None
    if op == "DEL":
        return 1 if _mem.pop(key, None) else 0
    if op == "INCRBY":
        v = int((_mem.get(key) or (0, "0"))[1]) + int(rest[0])
        _mem[key] = (_mem.get(key, (now + TTL * 24 * 40, ""))[0], str(v))
        return v
    if op == "HSET":
        cur = json.loads((_mem.get(key) or (0, "{}"))[1] or "{}")
        for i in range(0, len(rest), 2):
            cur[rest[i]] = rest[i + 1]
        _mem[key] = (_mem.get(key, (now + TTL, ""))[0], json.dumps(cur))
        return len(rest) // 2
    if op == "HGETALL":
        cur = json.loads((_mem.get(key) or (0, "{}"))[1] or "{}")
        return [x for kv in cur.items() for x in kv]
    if op == "HDEL":
        cur = json.loads((_mem.get(key) or (0, "{}"))[1] or "{}")
        for f in rest:
            cur.pop(f, None)
        if key in _mem:
            _mem[key] = (_mem[key][0], json.dumps(cur))
        return 1
    if op == "EXPIRE":
        if key in _mem:
            _mem[key] = (now + int(rest[0]), _mem[key][1])
        return 1
    raise ValueError(op)


def put_json(key: str, obj, ttl: int = TTL):
    _cmd("SET", PREFIX + key, json.dumps(obj, ensure_ascii=False), "EX", ttl)


def get_json(key: str):
    v = _cmd("GET", PREFIX + key)
    return json.loads(v) if v else None


def delete(*keys: str):
    if keys:
        _pipe([["DEL", PREFIX + k] for k in keys])


def put_bytes(key: str, data: bytes, ttl: int = TTL) -> int:
    """조각으로 나눠 저장하고 조각 수를 돌려준다."""
    parts = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)] or [b""]
    cmds = [["SET", f"{PREFIX}{key}:{i}", base64.b64encode(p).decode(), "EX", ttl] for i, p in enumerate(parts)]
    cmds.append(["SET", f"{PREFIX}{key}:n", str(len(parts)), "EX", ttl])
    for i in range(0, len(cmds), 6):
        _pipe(cmds[i:i + 6])
    return len(parts)


def get_bytes(key: str) -> bytes | None:
    n = _cmd("GET", f"{PREFIX}{key}:n")
    if not n:
        return None
    out = []
    keys = [["GET", f"{PREFIX}{key}:{i}"] for i in range(int(n))]
    for i in range(0, len(keys), 6):
        out += _pipe(keys[i:i + 6])
    if any(x is None for x in out):
        return None
    return b"".join(base64.b64decode(x) for x in out)


def del_bytes(key: str):
    n = _cmd("GET", f"{PREFIX}{key}:n")
    keys = [f"{key}:{i}" for i in range(int(n or 0))] + [f"{key}:n"]
    delete(*keys)


def incr(key: str, by: int = 1, ttl: int = 40 * 24 * 3600) -> int:
    v = _cmd("INCRBY", PREFIX + key, by)
    _cmd("EXPIRE", PREFIX + key, ttl)
    return int(v)


def get_int(key: str) -> int:
    v = _cmd("GET", PREFIX + key)
    return int(v or 0)


def hset(key: str, mapping: dict, ttl: int = TTL):
    """여러 항목을 한 번에(동시에 여러 번 불러도 서로 덮어쓰지 않음)."""
    items = list(mapping.items())
    for i in range(0, len(items), 200):
        flat = [x for kv in items[i:i + 200] for x in kv]
        _pipe([["HSET", PREFIX + key, *flat], ["EXPIRE", PREFIX + key, ttl]])


def hgetall(key: str) -> dict:
    v = _cmd("HGETALL", PREFIX + key) or []
    return {v[i]: v[i + 1] for i in range(0, len(v), 2)}


def hdel(key: str, *fields: str):
    if fields:
        _cmd("HDEL", PREFIX + key, *fields)


def touch(key: str, ttl: int = TTL):
    _cmd("EXPIRE", PREFIX + key, ttl)


def touch_bytes(key: str, ttl: int = TTL):
    """put_bytes로 둔 조각 전체의 만료 시간을 바꾼다."""
    n = _cmd("GET", f"{PREFIX}{key}:n")
    cmds = [["EXPIRE", f"{PREFIX}{key}:{i}", ttl] for i in range(int(n or 0))] + [["EXPIRE", f"{PREFIX}{key}:n", ttl]]
    for i in range(0, len(cmds), 20):
        _pipe(cmds[i:i + 20])


def db_bytes() -> int:
    """보관소 전체 데이터 크기(바이트) — 중계 서버 등과 함께 쓰는 Upstash 무료 요금제(250MB)를 넘지 않게 볼 때. 모르면 0."""
    if not URL:
        return 0
    try:
        info = _cmd("INFO") or ""
    except Exception:  # noqa: BLE001
        return 0
    for line in str(info).splitlines():
        if line.startswith("total_data_size:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return 0
    return 0
