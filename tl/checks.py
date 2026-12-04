"""번역문 점검 — 원문과 번역문의 숫자 대조."""
from __future__ import annotations

import re
from collections import Counter

import html

from .markup import TAG_RE

_NUM = re.compile(r"(?<![A-Za-z0-9.])[-−–]?\d[\d,]*(?:\.\d+)?%?")


def numbers(s: str) -> Counter:
    t = html.unescape(TAG_RE.sub(" ", s or "")).replace("−", "-").replace("–", "-")
    out = Counter()
    for m in _NUM.finditer(t):
        g = m.group(0).rstrip(",")
        v = g.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?%?", g.lstrip("-")) else g
        out[v.lstrip("-")] += 1
    return out


def number_diff(src: str, dst: str) -> dict | None:
    a, b = numbers(src), numbers(dst)
    miss = sorted((a - b).elements())
    extra = sorted((b - a).elements())
    if not miss and not extra:
        return None
    return {"원문에만": miss[:20], "번역문에만": extra[:20]}
