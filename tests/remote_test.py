"""배포 서버 흐름 시험: python3 tests/remote_test.py 파일 [형식,..] [쪽범위]  (환경변수 TL_URL = 게이트키를 붙인 MCP 주소)"""
import json, os, re, ssl, subprocess, sys, time, urllib.request
URL = os.environ["TL_URL"]
ca = os.path.expanduser("~/.ccr/ca-bundle.crt")
CTX = ssl.create_default_context(cafile=ca) if os.path.exists(ca) else None

def call(name, args):
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}
    req = urllib.request.Request(URL, data=json.dumps(msg).encode(), method="POST", headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
    with urllib.request.urlopen(req, context=CTX, timeout=320) as r:
        res = json.loads(r.read())["result"]
    if res.get("isError"):
        raise SystemExit(f"{name} 오류: {res['content'][0]['text']}")
    return json.loads(res["content"][0]["text"])

def http(method, url, body=None):
    req = urllib.request.Request(url, data=body, method=method)
    with urllib.request.urlopen(req, context=CTX, timeout=120) as r:
        return r.status, r.read()

FILL = "가나다라마바사아자차카타파하"
def fake(t):
    parts = re.split(r"(<[^>]+>|&\w+;)", t)
    def w(m):
        s = m.group(0)
        return "".join(FILL[(i + len(s)) % len(FILL)] for i in range(max(1, round(len(s) * 0.6))))
    return "".join(x if x.startswith(("<", "&")) else re.sub(r"[A-Za-z][A-Za-z’']*", w, x) for x in parts)

path = sys.argv[1]
data = open(path, "rb").read()
t = time.time()
up = call("doc_upload", {"filename": os.path.basename(path), "size_bytes": len(data)})
P = 4_000_000
for i in range(0, len(data), P):
    st, _ = http("PUT", up["put_url"] + f"&part={i // P}", data[i:i + P])
op = call("doc_open", {"upload_id": up["upload_id"]})
print("open", round(time.time() - t, 1), {k: op.get(k) for k in ("format", "pages", "segments_to_translate", "chars_to_translate", "by_kind")})
doc = op["doc_id"]
n = 0
while True:
    sg = call("doc_segments", {"doc_id": doc, "max_chars": 30000})
    if not sg["segments"]:
        break
    pr = call("doc_put", {"doc_id": doc, "items": [{"id": s["id"], "text": fake(s["text"])} for s in sg["segments"]]})
    n += 1
print("put", n, "remaining", pr["remaining_segments"])
fmts = sys.argv[2].split(",") if len(sys.argv) > 2 else None
args = {"doc_id": doc}
if fmts: args["formats"] = fmts
if len(sys.argv) > 3: args["pages"] = sys.argv[3]
t = time.time()
b = call("doc_build", args)
print("build", round(time.time() - t, 1), json.dumps({k: v for k, v in b["check"].items() if k != "number_mismatch"}, ensure_ascii=False)[:400])
os.makedirs("/tmp/remote", exist_ok=True)
for f in b["files"]:
    urls = f["part_urls"] or [f["url"]]
    got = b"".join(http("GET", u)[1] for u in urls)
    open("/tmp/remote/" + f["filename"], "wb").write(got)
    print(f["format"], f["bytes"], len(got))
if os.environ.get("KEEP") != "1":
    print("close", call("doc_close", {"doc_id": doc}))
else:
    print("doc_id", doc)
