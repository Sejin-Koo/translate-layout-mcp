"""덩어리 글의 표시 방식.

원문에서 꺼낸 글은 서식이 바뀌는 곳만 짧은 태그로 표시한다 — 번역할 때 태그를 같은 뜻의 낱말에
그대로 둘러 두면, 파일을 만들 때 굵기·기울임·위첨자·색이 되살아난다.

- <b>…</b> 굵게, <i>…</i> 기울임, <sup>…</sup> 위첨자, <sub>…</sub> 아래첨자
- <c1>…</c1>, <c2>…</c2> … 덩어리 기본색과 다른 색(링크·인용 표시 등). 색 값은 덩어리의 colors에 있다
- 문단 나눔은 줄바꿈(\\n) 한 개. 글자 '<' '>' '&'는 &lt; &gt; &amp; 로 적는다
"""
from __future__ import annotations

import html
import re

TAG_RE = re.compile(r"</?(?:b|i|sup|sub|c\d{1,2})>")
_ALLOWED = re.compile(r"^</?(b|i|sup|sub|c\d{1,2})>$")


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plain(s: str) -> str:
    """태그를 빼고 엔티티를 푼 글(숫자 대조·글자 수 셈용)."""
    return html.unescape(TAG_RE.sub("", s or ""))


def tag_balance(s: str) -> list[str]:
    """열고 닫은 태그 짝이 맞지 않는 곳을 알려 준다."""
    stack, probs = [], []
    for m in TAG_RE.finditer(s or ""):
        t = m.group(0)
        name = t.strip("</>")
        if t.startswith("</"):
            if stack and stack[-1] == name:
                stack.pop()
            else:
                probs.append(f"짝 없는 닫는 태그 {t}")
        else:
            stack.append(name)
    probs += [f"닫히지 않은 태그 <{n}>" for n in stack]
    return probs


def to_html(s: str, colors: dict[str, str], keep_words: bool, base_color: str) -> str:
    """번역문(태그 포함)을 PyMuPDF insert_htmlbox용 HTML로.

    keep_words=True면 한국어·영어 낱말(띄어쓰기 단위)이 줄 끝에서 쪼개지지 않게 감싼다."""
    s = s or ""
    paras = s.split("\n")
    out = []
    for p in paras:
        parts = re.split(r"(</?(?:b|i|sup|sub|c\d{1,2})>)", p)
        buf = []
        for x in parts:
            if not x:
                continue
            if _ALLOWED.match(x):
                name = x.strip("</>")
                closing = x.startswith("</")
                if name.startswith("c"):
                    buf.append("</span>" if closing else f'<span style="color:{colors.get(name, base_color)}">')
                else:
                    buf.append(x)
            else:
                txt = x  # 이미 엔티티로 적힌 글
                if keep_words:
                    txt = re.sub(r"(\S+)", r'<span style="white-space:nowrap">\1</span>', txt)
                buf.append(txt)
        out.append("<p>" + "".join(buf) + "</p>")
    return "".join(out)
