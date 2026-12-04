"""이메일(.eml·Outlook .msg)과 HTML 번역 — 메일 서식(HTML)·첨부·보낸 사람·받는 사람은 그대로 두고 제목·본문만 바꾼다.

HTML은 문단 단위 요소(p·div·td·li·h1… 등) 안의 글 묶음을 한 덩어리로 꺼낸다. 덩어리 안의 서식 요소는
<b>·<i>·<sup>·<sub>(원문이 속성 없는 그 요소일 때) 또는 <c1>·<c2>…(링크·글꼴·색 등 — 원래 요소를 그대로 되살림)로 표시한다.
"""
from __future__ import annotations

import copy
import email
import html as htmllib
import io
import re
from email import policy
from email.message import EmailMessage

from lxml import etree, html as lhtml

from .markup import esc, plain

LETTER = re.compile(r"[A-Za-zÀ-ɏͰ-ϿЀ-ӿ가-힣぀-ヿ一-鿿]")
BLOCK = {"p", "div", "li", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "dt", "dd", "caption",
         "title", "figcaption", "address", "label", "button", "option", "body", "section", "article", "header",
         "footer", "nav", "aside", "main", "table", "tr", "tbody", "thead", "tfoot", "ul", "ol", "dl", "form",
         "center", "fieldset", "legend", "hr", "html", "head", "figure", "summary", "details"}
SKIP = {"script", "style", "head", "noscript", "template", "svg", "math", "object", "iframe", "img", "video", "audio",
        "input", "select", "textarea", "meta", "link"}
SIMPLE = {"b", "i", "sup", "sub"}


def kind_of(name: str, data: bytes) -> str | None:
    n = name.lower()
    if n.endswith((".html", ".htm")):
        return "html"
    if n.endswith(".eml"):
        return "eml"
    if n.endswith(".msg"):
        return "msg"
    if data[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":  # OLE 파일: 확장자 없는 Outlook 메일만(옛 한글·Office는 제외)
        return None if re.search(r"\.(hwp|doc|xls|ppt)$", n) else "msg"
    head = data[:2000].lower()
    if b"<html" in head or b"<!doctype html" in head:
        return "html"
    if re.search(rb"^(from|subject|mime-version|received):", head, re.M):
        return "eml"
    return None


# ---------------- HTML ----------------

def _tag(e):
    return e.tag.lower() if isinstance(e.tag, str) else ""


def _groups(e):
    """블록 요소 e 바로 아래의 글 묶음: (앞 글을 가진 곳, 묶음에 든 인라인 자식들)."""
    out = []
    holder = ("text", e)  # 묶음 앞 글이 e.text
    cur = []
    for ch in e:
        t = _tag(ch)
        if not isinstance(ch.tag, str) or t in BLOCK or t in SKIP:  # 주석·블록·그림은 묶음 경계
            out.append((holder, cur))
            holder, cur = ("tail", ch), []
            continue
        cur.append(ch)
    out.append((holder, cur))
    return out


def _lead(holder):
    kind, node = holder
    return (node.text if kind == "text" else node.tail) or ""


def _mark(nodes, styles, key):
    out = []
    for ch in nodes:
        t = _tag(ch)
        if t == "br":
            out.append("\u2028")  # 줄바꿈 표시(원문 HTML의 줄바꿈 공백과 구분)
        elif t in SKIP:
            out.append("")  # 묶음 안의 그림 등은 _groups에서 경계로 빠짐
        else:
            inner = esc(ch.text or "") + _mark(list(ch), styles, key)
            if t in SIMPLE and not ch.attrib:
                out.append(f"<{t}>{inner}</{t}>")
            else:
                sig = _shell(ch)
                if sig not in key:
                    key[sig] = f"c{len(key) + 1}"
                    styles[key[sig]] = sig
                out.append(f"<{key[sig]}>{inner}</{key[sig]}>")
        out.append(esc(ch.tail or ""))
    return "".join(out)


def _shell(e):
    """요소의 겉(이름·속성)만 글로 — Outlook HTML의 o:p 같은 이름도 그대로 되살리려고 HTML로 직렬화한다."""
    c = copy.copy(e)
    for k in list(c):
        c.remove(k)
    c.text = None
    c.tail = None
    return lhtml.tostring(c, encoding="unicode")


def _html_units(root):
    n = 0
    for e in root.iter():
        if not isinstance(e.tag, str) or _tag(e) not in BLOCK or _tag(e) in SKIP:
            continue
        if any(_tag(a) in SKIP for a in e.iterancestors()):
            continue
        for holder, nodes in _groups(e):
            styles, key = {}, {}
            text = esc(_lead(holder)) + _mark(nodes, styles, key)
            if not plain(text).strip():
                continue
            n += 1
            yield n, holder, nodes, text, styles


def _norm_text(t):
    t = re.sub(r"[ \t\r\n\f\v]+", " ", t)
    t = re.sub(r" *\u2028 *", "\n", t)
    return t.strip()


def html_extract(src: str, prefix: str) -> list[dict]:
    root = lhtml.document_fromstring(src)
    segs = []
    for n, holder, nodes, text, styles in _html_units(root):
        text_n = _norm_text(text)
        pt = plain(text_n)
        segs.append({"id": f"{prefix}#{n}", "kind": "body", "translate": bool(LETTER.search(pt)), "text": text_n,
                     "colors": styles, "chars": len(pt)})
    return segs


def _build_nodes(text, styles):
    """번역문(태그) → (앞 글, [요소들]) — 마지막 요소의 꼬리 글 포함."""
    container = lhtml.fragment_fromstring("<div></div>")
    stack = [container]
    for x in re.split(r"(</?(?:b|i|sup|sub|c\d{1,2})>|\n)", text):
        if not x:
            continue
        if x == "\n":
            stack[-1].append(lhtml.fragment_fromstring("<br>"))
            continue
        m = re.fullmatch(r"<(/?)(b|i|sup|sub|c\d{1,2})>", x)
        if m:
            if m.group(1):
                if len(stack) > 1:
                    stack.pop()
            else:
                if m.group(2).startswith("c") and m.group(2) in styles:
                    el = lhtml.fragment_fromstring(styles[m.group(2)])
                    stack[-1].append(el)
                else:
                    el = lhtml.fragment_fromstring(f"<{m.group(2) if not m.group(2).startswith('c') else 'span'}></{m.group(2) if not m.group(2).startswith('c') else 'span'}>")
                    stack[-1].append(el)
                stack.append(el)
            continue
        t = htmllib.unescape(x)
        cur = stack[-1]
        if len(cur):
            cur[-1].tail = (cur[-1].tail or "") + t
        else:
            cur.text = (cur.text or "") + t
    return container.text or "", list(container)


def html_build(src: str, prefix: str, tr: dict, report: dict) -> str:
    root = lhtml.document_fromstring(src)
    units = list(_html_units(root))
    for n, holder, nodes, text, styles in units:
        uid = f"{prefix}#{n}"
        if uid not in tr:
            continue
        if re.sub(r"\s+", " ", plain(tr[uid])).strip() == re.sub(r"\s+", " ", plain(text)).strip():
            report["same_as_source"] += 1
            continue
        kind, node = holder
        parent = node if kind == "text" else node.getparent()
        lead, els = _build_nodes(tr[uid], styles)
        if kind == "text":
            node.text = lead
            pos = 0
        else:
            node.tail = lead
            pos = parent.index(node) + 1
        for ch in nodes:
            parent.remove(ch)
        for k, el in enumerate(els):
            parent.insert(pos + k, el)
        report["placed"] += 1
    out = lhtml.tostring(root, encoding="unicode", doctype="<!DOCTYPE html>" if src.lstrip()[:9].lower() == "<!doctype" else None)
    return out


def html_to_text(src: str) -> str:
    root = lhtml.document_fromstring(src)
    for e in root.iter():
        if _tag(e) == "br":
            e.tail = "\n" + (e.tail or "")
        elif _tag(e) in BLOCK - {"html", "body", "table", "tbody", "thead", "tfoot", "ul", "ol", "dl", "tr"}:
            e.tail = "\n" + (e.tail or "")
    for e in list(root.iter("script", "style", "head")):
        e.getparent().remove(e) if e.getparent() is not None else None
    t = root.text_content()
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", t)).strip() + "\n"


# ---------------- 메일 ----------------

def _msg_to_eml(data: bytes) -> bytes:
    import extract_msg
    m = extract_msg.openMsg(io.BytesIO(data)) if hasattr(extract_msg, "openMsg") else extract_msg.Message(io.BytesIO(data))
    out = EmailMessage()
    def safe(attr):
        try:
            return getattr(m, attr)
        except Exception:  # noqa: BLE001 — 받는 사람 머리글 인코딩이 깨진 메일 등(extract_msg 오류)
            return None
    for h, attr in (("From", "sender"), ("To", "to"), ("Cc", "cc"), ("Subject", "subject"), ("Date", "date")):
        v = safe(attr)
        if v:
            out[h] = str(v).replace("\x00", "").strip()
    body = safe("body") or ""
    hb = safe("htmlBody")
    if isinstance(hb, bytes):
        hb = hb.decode("utf-8", "replace")
    out.set_content(body)
    if hb:
        out.add_alternative(hb, subtype="html")
    for a in m.attachments:
        try:
            raw = a.data
            if not isinstance(raw, (bytes, bytearray)):
                continue
            name = a.getFilename() if hasattr(a, "getFilename") else (a.longFilename or a.shortFilename or "attachment")
            mt = (getattr(a, "mimetype", None) or "application/octet-stream").split("/", 1)
            out.add_attachment(bytes(raw), maintype=mt[0], subtype=mt[1] if len(mt) > 1 else "octet-stream", filename=name)
        except Exception:  # noqa: BLE001
            continue
    return out.as_bytes(policy=policy.SMTP)


def _bodies(msg):
    """번역할 본문 부분: (번호, 부분, 형식). 같은 묶음(alternative)에 html이 있으면 text는 html에서 다시 만든다."""
    out, n = [], 0
    for part in msg.walk():
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        ct = part.get_content_type()
        if ct in ("text/html", "text/plain"):
            n += 1
            out.append((n, part, ct))
    return out


def _has_html_sibling(msg, part):
    for p in msg.walk():
        if p.get_content_type() == "multipart/alternative" and part in p.get_payload():
            return any(q.get_content_type() == "text/html" for q in p.get_payload())
    return False


def _plain_units(text):
    paras = re.split(r"(\n\s*\n)", text)
    return [(i, p) for i, p in enumerate(paras) if i % 2 == 0]


def extract(data: bytes, kind: str) -> dict:
    if kind == "html":
        src = data.decode("utf-8", "replace")
        return {"segments": html_extract(src, "html"), "pages": [], "scanned_pages": []}
    if kind == "msg":
        data = _msg_to_eml(data)
    msg = email.message_from_bytes(data, policy=policy.default)
    segs = []
    subj = str(msg.get("Subject") or "").replace("\x00", "").strip()
    if subj.strip():
        segs.append({"id": "subject", "kind": "heading", "translate": bool(LETTER.search(subj)), "text": esc(subj),
                     "colors": {}, "chars": len(subj)})
    for n, part, ct in _bodies(msg):
        body = part.get_content()
        if ct == "text/html":
            segs += html_extract(body, f"html{n}")
        elif not _has_html_sibling(msg, part):
            for i, p in _plain_units(body):
                if p.strip():
                    segs.append({"id": f"text{n}#{i}", "kind": "body", "translate": bool(LETTER.search(p)),
                                 "text": esc(p.strip("\n")), "colors": {}, "chars": len(p.strip())})
    return {"segments": segs, "pages": [], "scanned_pages": [], "converted_from_msg": kind == "msg"}


def build(data: bytes, kind: str, tr: dict, target_lang: str = "ko") -> tuple[bytes, dict]:
    report = {"placed": 0, "same_as_source": 0}
    if kind == "html":
        src = data.decode("utf-8", "replace")
        return html_build(src, "html", tr, report).encode("utf-8"), report
    if kind == "msg":
        data = _msg_to_eml(data)
    msg = email.message_from_bytes(data, policy=policy.default)
    if "subject" in tr:
        del msg["Subject"]
        msg["Subject"] = plain(tr["subject"])
        report["placed"] += 1
    html_new = {}
    for n, part, ct in _bodies(msg):
        body = part.get_content()
        if ct == "text/html":
            new = html_build(body, f"html{n}", tr, report)
            html_new[id(part)] = new
            part.set_content(new, subtype="html", charset="utf-8", cte="base64")
        elif not _has_html_sibling(msg, part):
            paras = re.split(r"(\n\s*\n)", body)
            for i in range(0, len(paras), 2):
                uid = f"text{n}#{i}"
                if uid in tr:
                    paras[i] = plain(tr[uid])
                    report["placed"] += 1
            part.set_content("".join(paras), charset="utf-8", cte="base64")
    # html과 짝인 text 부분은 번역된 html에서 다시 만든다
    for p in msg.walk():
        if p.get_content_type() == "multipart/alternative":
            subs = p.get_payload()
            h = next((q for q in subs if q.get_content_type() == "text/html"), None)
            if h is not None:
                for q in subs:
                    if q.get_content_type() == "text/plain":
                        q.set_content(html_to_text(h.get_content()), charset="utf-8", cte="base64")
    return msg.as_bytes(policy=policy.SMTP), report
