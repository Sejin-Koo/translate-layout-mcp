"""로컬 흐름 시험: 메모리 보관소로 열기→받기→넣기→만들기, 서명 주소 PUT·GET."""
import asyncio, base64, json, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("KV_REST_API_URL", None)
from api import mcp

def call(name, args):
    r = mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
    res = r["result"]
    txt = res["content"][0]["text"]
    if res.get("isError"):
        raise SystemExit(f"{name} 오류: {txt}")
    return json.loads(txt)

async def asgi(method, url, body=b""):
    from urllib.parse import urlparse
    u = urlparse(url)
    sent, out = [False], {}
    async def receive():
        if sent[0]:
            return {"type": "http.disconnect"}
        sent[0] = True
        return {"type": "http.request", "body": body, "more_body": False}
    async def send(m):
        if m["type"] == "http.response.start":
            out["status"] = m["status"]
        else:
            out["body"] = out.get("body", b"") + m.get("body", b"")
    await mcp.app({"type": "http", "method": method, "path": u.path, "query_string": u.query.encode(), "headers": [(b"host", b"localhost")]}, receive, send)
    return out

FILL = "가나다라마바사아자차카타파하"
def fake(t):
    parts = re.split(r"(<[^>]+>|&\w+;)", t)
    def w(m):
        s = m.group(0)
        return "".join(FILL[(i + len(s)) % len(FILL)] for i in range(max(1, round(len(s) * 0.6))))
    return "".join(x if x.startswith(("<", "&")) else re.sub(r"[A-Za-z][A-Za-z’'\-]*", w, x) for x in parts)

path = sys.argv[1]
data = open(path, "rb").read()
up = call("doc_upload", {"filename": os.path.basename(path), "size_bytes": len(data)})
for i in range(0, len(data), mcp.PART):
    r = asyncio.run(asgi("PUT", up["put_url"] + f"&part={i // mcp.PART}", data[i:i + mcp.PART]))
    assert r["status"] == 200, r
op = call("doc_open", {"upload_id": up["upload_id"]})
print("open", {k: op.get(k) for k in ("format", "pages", "segments_to_translate", "chars_to_translate", "by_kind", "seconds")})
doc = op["doc_id"]
n = 0
while True:
    sg = call("doc_segments", {"doc_id": doc, "max_chars": 20000})
    if not sg["segments"]:
        break
    items = [{"id": s["id"], "text": fake(s["text"])} for s in sg["segments"]]
    pr = call("doc_put", {"doc_id": doc, "items": items})
    n += 1
print("put calls", n, "remaining", pr["remaining_segments"], "num_mismatch", len(pr["number_mismatch"]))
fmts = sys.argv[2].split(",") if len(sys.argv) > 2 else None
b = call("doc_build", {"doc_id": doc, **({"formats": fmts} if fmts else {}), **({"pages": sys.argv[3]} if len(sys.argv) > 3 else {}), **({"page_label": sys.argv[4]} if len(sys.argv) > 4 else {})})
print("check", json.dumps(b["check"], ensure_ascii=False)[:600])
for f in b["files"]:
    urls = f["part_urls"] or [f["url"]]
    got = b"".join(asyncio.run(asgi("GET", u))["body"] for u in urls)
    open("/tmp/flow_" + f["filename"], "wb").write(got)
    print(f["format"], f["bytes"], len(got), f["filename"])
print("close", call("doc_close", {"doc_id": doc}))
