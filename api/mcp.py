"""translate-layout-mcp — 원문 배치를 유지한 문서 번역 MCP 서버(Vercel 파이썬 함수, ASGI).

흐름: doc_open(문서 열기) → doc_segments(번역할 글 덩어리 받기) → doc_put(번역문 넣기, 여러 번)
      → doc_build(파일 만들기 + 점검 결과) → 받기 주소로 내려받기.
번역 자체는 이 서버를 부르는 모델이 한다(서버는 글을 꺼내고 다시 넣는 일만).

- 전송: Streamable HTTP의 JSON 응답(POST /api/mcp). 무상태.
- 게이트: ?k=<게이트키>. MCP_GATE_KEYS(쉼표 구분), MCP_GATE_MODE=enforce|observe.
- 파일 올리기·받기: 서명한 주소(게이트키 없이, 만료 시각까지)로 PUT·GET.
- 보관: Upstash Redis(키 접두어 tl:), 기본 6시간 뒤 자동 삭제, doc_close로 즉시 삭제.
"""
from __future__ import annotations

import base64
import contextvars
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tl import checks, hwpx, imgcount, mail, ooxml, pdfx, store  # noqa: E402
from tl.markup import plain, tag_balance  # noqa: E402

SERVER = {"name": "translate-layout-mcp", "version": "1.8.11"}
SUPPORTED = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05", "2024-10-07"]
GATE_KEYS = [k.strip() for k in os.environ.get("MCP_GATE_KEYS", "").split(",") if k.strip()]
GATE_MODE = os.environ.get("MCP_GATE_MODE", "observe")
TTL = store.TTL
CALLER = contextvars.ContextVar("caller", default="")
IMAGE_EXT = re.compile(r"\.(png|jpe?g|tiff?|bmp|webp|gif)$", re.I)
_HOST = {"v": os.environ.get("PUBLIC_HOST", "translate-layout-mcp.vercel.app")}
PART = 4_000_000          # 한 번에 올리고 받는 크기(Vercel 요청·응답 4.5MB 상한 아래)
MAX_FILE = 60_000_000
MAX_PAGES_BUILD = 120     # 한 번에 만드는 쪽 수(시간 상한 300초)
KEEP_MAX_H = int(os.environ.get("TL_KEEP_MAX_H", "24"))  # 결과 파일만 남겨 둘 수 있는 최대 시간(클라우드 번역 — 2026-12-04 사용자 결정 24시간)
# 보관소(Upstash 무료 250MB, 중계 서버 등과 함께 씀)가 이만큼 차면 새 문서를 열지 않는다 — 가득 차면 다른 서버의 쓰기까지 막힌다
STORE_LIMIT = int(os.environ.get("TL_STORE_LIMIT_MB", "170")) * 1_000_000
KEEP_SOFT = int(os.environ.get("TL_KEEP_SOFT_MB", "120")) * 1_000_000  # 이보다 차 있으면 결과 보관을 기본 시간으로 줄인다

INSTRUCTIONS = (
    "문서를 원래 배치(쪽·단·표·그림 위치·글자 크기·색)를 지킨 채 번역해 PDF·Word·PowerPoint·Excel로 돌려주는 서버입니다. "
    "번역은 부르는 쪽(모델)이 하고, 서버는 글 덩어리를 꺼내 주고 번역문을 제자리에 넣습니다. "
    "순서: doc_open → doc_segments → (번역) → doc_put → 남은 덩어리가 없을 때까지 반복 → doc_build. "
    "PDF는 PDF·Word·PPT로, Word·PPT·Excel·한글(HWPX)·HTML 원본은 같은 형식으로, 메일(.eml·.msg)은 .eml로 만듭니다. "
    "덩어리의 <c1>·<c2>는 원문에서 서식(색·링크·글꼴 등)이 다른 부분이라 같은 뜻의 낱말에 그대로 둘러 둡니다. "
    "덩어리 글의 <b>·<i>·<sup>·<sub>·<c1> 같은 태그는 같은 뜻의 낱말에 그대로 둘러 두고, 숫자·기호·인용 번호·약어는 바꾸지 않습니다. "
    "글자 정보가 없는 스캔 쪽·그림 파일(JPG·PNG)과 PDF 그림 속 글자는 웹 읽기 서버의 글자 인식으로 꺼냅니다(덩어리 종류 '인식' — 숫자·이름 대조 필요). "
    "번역하지 않고 doc_build를 부르면 스캔본을 고칠 수 있는 Word·PPT(그리고 글자 찾기가 되는 PDF)로 바꿔 줍니다. "
    "여러 문서의 결과(고른 쪽·슬라이드·시트)를 PDF·Word·PPT·엑셀 하나로 합칠 때는 doc_combine을 씁니다."
)

KIND_NOTE = {"body": "본문", "heading": "제목", "table": "표 칸", "figure_text": "그림 속 글(인식)", "scan_text": "스캔 글(인식)",
             "header_footer": "머리말·꼬리말", "notes": "슬라이드 노트"}

TOOLS = [
    {
        "name": "doc_upload",
        "description": (
            "번역할 파일을 올릴 주소를 만든다(게이트키 없이 1시간 동안 쓰는 서명 주소). 파일은 셸에서 PUT으로 올린다: "
            "curl -sS -T 파일 \"put_url\". 4MB가 넘으면 split -b 4000000 으로 나눠 조각마다 put_url에 &part=0,1,2… 를 붙여 차례로 올린다. "
            "다 올린 뒤 doc_open(upload_id)를 부른다. 공개 주소가 있는 파일은 이 단계 없이 doc_open(source_url)로 바로 연다."),
        "inputSchema": {"type": "object", "required": ["filename"], "properties": {
            "filename": {"type": "string", "description": "파일 이름(확장자로 형식을 판단: pdf·docx·pptx·xlsx·hwpx·eml·msg·html, 그림 png·jpg·tif)"},
            "size_bytes": {"type": "integer", "description": "파일 크기(알면 — 나눠 올릴 조각 수를 알려 줌)"}}},
    },
    {
        "name": "doc_open",
        "description": (
            "문서를 열어 번역할 글 덩어리를 꺼내 둔다. 파일은 upload_id(doc_upload로 올린 것)·source_url(공개 주소)·content_base64(작은 파일, 약 3MB까지) 중 하나로 준다. "
            "결과: doc_id, 형식, 쪽 수, 덩어리 수·글자 수(번역할 것만), 종류별 개수, 글자 정보가 없는 쪽(scanned_pages), 표·그림·수식이 있어 보이는 쪽(pages_with — PDF, 추정).  문서는 6시간 동안 보관되고(쓸 때마다 연장) 그 뒤 자동 삭제된다. "
            "같은 upload_id로 다시 부르면 그 파일로 앞서 연 문서(넣어 둔 번역문 포함)를 그대로 돌려준다(reopened) — 끊긴 번역을 이어 할 때."),
        "inputSchema": {"type": "object", "properties": {
            "filename": {"type": "string"},
            "upload_id": {"type": "string"},
            "source_url": {"type": "string"},
            "content_base64": {"type": "string"},
            "target_lang": {"type": "string", "description": "번역할 언어(기본 ko). 한국어면 낱말이 줄 끝에서 쪼개지지 않게 넣는다"},
            "ocr_engine": {"type": "string", "enum": ["prefer_google", "auto", "tesseract", "google"],
                           "description": "글자 없는 스캔 쪽·그림 파일의 글자 인식 엔진. prefer_google(기본): 이번 달 구글 5,000쪽(처음 1,000쪽 무료) 안이면 구글, 넘으면 무료 인식(tesseract — 한글 스캔 글자 8~10%를 틀리고 도표 글 상자를 놓쳐 번역에는 부족함). auto: 무료 인식 후 신뢰도 낮은 쪽만 구글. tesseract: 무료만. google: 구글만(5,000쪽에서 멈춤)"},
            "figures": {"type": "boolean", "description": "PDF 안 그림(도식·차트)의 글자도 인식해 번역할지(기본 true)"},
            "doc_id": {"type": "string", "description": "reparse와 함께: 다시 나눌 문서"},
            "reparse": {"type": "boolean", "description": "이미 연 PDF 문서(upload_id 또는 doc_id)의 글 덩어리를 지금 서버 판으로 다시 나눈다 — 넣어 둔 번역문은 옮겨 두고(갈렸던 덩어리가 하나로 합쳐지면 번역문도 이어 붙임), 그림 속 인식 글은 그대로 둔다. 서버가 문단 나누기를 고친 뒤 번역을 다시 하지 않고 새 배치로 만들 때"},
            "figure_engine": {"type": "string", "enum": ["prefer_google", "auto", "tesseract", "google"],
                              "description": "그림 속 글자 인식 엔진(기본 prefer_google — 이번 달 구글 5,000쪽 안이면 구글)"}}},
    },
    {
        "name": "doc_segments",
        "description": (
            "번역할 글 덩어리를 문서 순서대로 받는다(기본: 아직 번역문이 없는 것만, 한 번에 약 12,000자). 각 덩어리: id, page, kind(본문·제목·표 칸·그림 위 글·머리말), text. "
            "text의 태그(<b> 굵게, <i> 기울임, <sup> 위첨자, <sub> 아래첨자, <c1>… 다른 색)는 번역문에서도 같은 뜻의 낱말에 그대로 둘러 둔다. 줄바꿈(\\n)은 문단 나눔이라 그대로 둔다. "
            "&lt; &gt; &amp;는 글자 < > &이다. 결과의 next_offset으로 이어 받는다. "
            "중국어·일본어 문서의 영어 덩어리(그림·표 제목의 영어판, 영문 초록)에는 other_lang 표시가 붙는다 — 같은 내용의 원어 덩어리가 따로 있으면 원문 그대로 넣어 번역본에 같은 제목이 두 번 나오지 않게 한다."),
        "inputSchema": {"type": "object", "required": ["doc_id"], "properties": {
            "doc_id": {"type": "string"},
            "pages": {"type": "string", "description": "쪽 범위(예: 1-3, 5) — PDF만"},
            "offset": {"type": "integer", "description": "이어 받을 위치(앞 결과의 next_offset)"},
            "max_chars": {"type": "integer", "description": "한 번에 받을 글자 수(기본 12000, 최대 40000)"},
            "max_segments": {"type": "integer", "description": "한 번에 받을 덩어리 수(기본 120, 최대 400)"},
            "pending_only": {"type": "boolean", "description": "아직 번역문이 없는 것만(기본 true)"},
            "detail": {"type": "boolean", "description": "점검용: 덩어리 위치(bbox)·정렬과, 인식 덩어리는 인식 줄·낱말 위치까지(기본 false — 번역에는 필요 없음)"},
            "include_header_footer": {"type": "boolean", "description": "머리말·꼬리말(쪽마다 되풀이되는 글 — 저자·논문 제목·학술지 이름)도(기본 false). 논문·보고서를 통째로 번역할 때는 true로 — 머리말만 원문으로 남으면 번역이 덜 된 문서로 보인다"}}},
    },
    {
        "name": "doc_put",
        "description": (
            "번역문을 넣는다. items=[{id, text}] — id는 doc_segments의 id, text는 번역문(태그 그대로). 여러 번 나눠 불러도 되고, 같은 id를 다시 넣으면 고친 것으로 바뀐다. "
            "원문을 그대로 두려면 원문 글을 그대로 넣는다. 결과: 저장 수, 모르는 id, 태그 짝이 안 맞는 덩어리, 원문과 숫자가 다른 덩어리, 남은 덩어리·글자 수."),
        "inputSchema": {"type": "object", "required": ["doc_id", "items"], "properties": {
            "doc_id": {"type": "string"},
            "items": {"type": "array", "items": {"type": "object", "required": ["id", "text"], "properties": {
                "id": {"type": "string"}, "text": {"type": "string"}}}}}},
    },
    {
        "name": "doc_build",
        "description": (
            "번역문을 원문 자리에 넣어 파일을 만든다. PDF 원본: formats에 pdf(기본)·docx·pptx — Word·PPT는 쪽마다 글자를 지운 바탕 그림 위에 고칠 수 있는 글상자를 얹는다. "
            "Word·PPT·Excel·한글(HWPX)·HTML 원본: 같은 형식(표·그림·차트·서식 유지). 메일(.eml·Outlook .msg): 제목·본문만 바꾼 .eml(보낸·받는 사람·첨부 유지). 결과: 받기 주소(1시간, 게이트키 없이 — curl -sS -o 파일이름 \"url\"), "
            "점검(번역문이 없는 덩어리, 숫자가 원문과 다른 덩어리, 태그 문제, 칸이 좁아 글자를 줄인 덩어리·넘친 덩어리, Word·PPT·Excel에서 원문의 밑줄·취소선·형광펜·굵게·기울임이 번역문에서 사라지거나 굵게·기울임이 일부에서 문단 전체로 번진 덩어리 format_lost — <cN> 태그를 같은 뜻의 낱말에 둘러 다시 넣으면 되살아남, PDF에서 번역문 자리가 서로 겹친 덩어리 쌍 pdf.overlap_pairs — 한 문장이 쪼개진 것이면 앞 덩어리에 이어지는 글까지 넣고 뒤 덩어리는 빈 글로 넣어 다시 만듦)."),
        "inputSchema": {"type": "object", "required": ["doc_id"], "properties": {
            "doc_id": {"type": "string"},
            "formats": {"type": "array", "items": {"type": "string", "enum": ["pdf", "docx", "pptx", "xlsx", "hwpx", "eml", "html"]}},
            "pages": {"type": "string", "description": "만들 쪽 범위(PDF만, 예: 1-2). 쪽이 많으면 나눠 만든다(한 번에 120쪽까지)"},
            "stage": {"type": "boolean", "description": "긴 PDF를 한 파일로 만들 때: pages 범위만 만들어 보관소에 쌓아 둔다(받기 주소 없음). 50쪽씩 차례로 부른 뒤 merge=true로 한 파일로 합친다"},
            "merge": {"type": "boolean", "description": "stage로 쌓아 둔 쪽 묶음을 쪽 순서대로 한 파일로 합쳐 만든다(formats는 stage 때와 같게)"},
            "page_label": {"type": "string", "description": "PDF 원본→PDF: 쪽마다 여백에 원문 쪽 번호를 작게 적는다. {n}이 원문 쪽 번호로 바뀐다(예: '〔원문 {n}쪽〕'). 덩어리 번역문에 쪽 번호를 붙여 넣지 말고 이것을 쓴다 — 붙여 넣으면 머리말·제목과 겹친다"},
            "keep_hours": {"type": "integer", "description": "결과 파일만 이 시간(1~24) 동안 남기고 원본·덩어리·번역문은 바로 지운다 — 클라우드 번역처럼 나중에 doc_files로 받을 때. 이 뒤로는 고쳐 넣거나 다시 만들 수 없다"},
            "target_lang": {"type": "string"},
            "filename": {"type": "string", "description": "만들 파일 이름(확장자 빼고). 기본: 원래 이름_언어"}}},
    },
    {
        "name": "doc_preview",
        "description": (
            "PDF 번역 결과(마지막 doc_build로 만든 PDF)의 쪽을 그림으로 돌려준다 — 원문과 나란히(view=both, 기본) 보고 그림 속에 원문 글자가 남았는지, "
            "글이 겹치거나 칸을 넘었는지, 선·체크 표시·도형이 지워졌는지를 눈으로 확인한다. 점검(check)은 덩어리로 들어간 글만 보므로 "
            "글자 인식이 놓친 그림 속 글·지워진 선은 이 그림으로만 보인다. page는 원문 쪽 번호. focus=figures면 그 쪽의 그림 부분만 크게(그림마다 한 장), "
            "bbox=[x0,y0,x1,y1](pt, 원문 쪽 좌표 — doc_segments(detail=true)의 bbox)면 그 부분만 크게. 그림을 볼 수 없는 호출자에게는 쓸모가 없다."),
        "inputSchema": {"type": "object", "required": ["doc_id", "page"], "properties": {
            "doc_id": {"type": "string"},
            "page": {"type": "integer", "description": "원문 쪽 번호(1부터)"},
            "view": {"type": "string", "enum": ["both", "translated", "original"], "description": "both(기본): 왼쪽 원문·오른쪽 번역본"},
            "focus": {"type": "string", "enum": ["page", "figures"], "description": "page(기본): 쪽 전체, figures: 그림 부분만 크게"},
            "bbox": {"type": "array", "items": {"type": "number"}, "description": "확대할 부분 [x0,y0,x1,y1](pt)"}}},
    },
    {
        "name": "doc_patch",
        "description": (
            "PDF에서 덩어리로 오지 않은 글(글자 인식이 놓친 그림 속 원문, 잘못 남은 조각)을 그 자리에 덧쓴다 — bbox(pt, 원문 쪽 좌표) 안을 "
            "바탕색으로 지우고 text를 쓴다(그림 안이면 그림 화소를 지움). doc_preview로 남은 원문 글을 찾은 뒤, 그 글이 든 칸(도형) 안쪽 좌표를 준다 — "
            "칸 테두리까지 넣으면 테두리도 지워진다. 덧쓴 것은 덩어리 id(p쪽-aN)가 생기고, 같은 id를 remove에 주면 뺀다. 다음 doc_build부터 들어간다."),
        "inputSchema": {"type": "object", "required": ["doc_id"], "properties": {
            "doc_id": {"type": "string"},
            "items": {"type": "array", "items": {"type": "object", "required": ["page", "bbox", "text"], "properties": {
                "page": {"type": "integer"}, "bbox": {"type": "array", "items": {"type": "number"}},
                "text": {"type": "string", "description": "넣을 번역문"}, "source": {"type": "string", "description": "그 자리의 원문(기록용)"},
                "size": {"type": "number", "description": "글자 크기 pt(기본: 칸 높이에 맞춤)"},
                "align": {"type": "string", "enum": ["left", "center", "right"]},
                "bold": {"type": "boolean", "description": "굵게(원문 글이 굵으면)"},
                "color": {"type": "string", "description": "#rrggbb(기본: 바탕이 짙으면 흰색, 아니면 검정)"}, "bg": {"type": "string", "description": "#rrggbb(기본: 칸 둘레에서 잼)"}}}},
            "remove": {"type": "array", "items": {"type": "string"}}}},
    },
    {
        "name": "doc_files",
        "description": "doc_build로 만든 결과 파일의 받기 주소를 새로 받는다(1시간 유효). keep_hours로 남겨 둔 문서는 그 시간 동안 언제든 받을 수 있다.",
        "inputSchema": {"type": "object", "required": ["doc_id"], "properties": {"doc_id": {"type": "string"}}},
    },
    {
        "name": "doc_link",
        "description": (
            "올려 둔 파일(doc_upload로 올린 파일, 업무 에이전트 첨부)의 원본을 읽을 주소를 준다 — 번역이 아니라 내용을 읽고 확인할 때 쓴다. "
            "이 주소를 웹 읽기 도구 fetch_page(url)에 넣으면 본문·표를 글로 받고(PDF·한글·워드·엑셀·파워포인트·압축 묶음, 스캔 PDF는 글자 인식), "
            "PDF는 fetch_page(url, pdf_pages=[쪽])로 쪽 그림을, 사진·그림 파일은 그림을 그대로 받는다. 주소는 게이트키 없이 열리므로 답변·문서에 적지 않는다. "
            "올린 파일은 올린 때부터 보관 시간(기본 6시간)이 지나면 자동으로 지워지고 주소도 함께 끝난다."),
        "inputSchema": {"type": "object", "required": ["upload_id"], "properties": {
            "upload_id": {"type": "string"},
            "filename": {"type": "string", "description": "파일 이름(확장자 포함 — 빼면 올릴 때 이름)"}}},
    },
    {
        "name": "doc_combine",
        "description": (
            "doc_build로 만든 여러 문서의 결과 파일을 한 파일로 합친다(PDF·Word·PPT·엑셀) — 여러 논문의 그림 쪽을 PDF 하나로, 여러 번역본을 Word 하나로, "
            "여러 발표 자료를 PPT 하나로, 여러 엑셀의 시트를 엑셀 하나로. parts는 합칠 차례대로 [{doc_id, pages, sheets}]. "
            "pages는 원문 쪽 번호(PDF 원본) 또는 슬라이드 번호(PPT 원본) — 빼면 결과 파일 전체. sheets는 엑셀 시트 이름(빼면 전체). "
            "합칠 형식의 결과 파일이 아직 없는 문서는 이 도구가 그 형식으로 먼저 만든다(원본이 남아 있을 때 — keep_hours로 결과만 남긴 문서는 남긴 형식만 쓸 수 있음). "
            "PDF 원본은 pdf·docx·pptx로, Word·PPT·엑셀 원본은 같은 형식끼리만 합친다(형식을 바꾸는 변환은 없음). Word 원본은 쪽을 고를 수 없다. "
            "엑셀은 셀 값·서식·병합·열 너비를 옮기고 차트·그림은 옮기지 못한다(dropped로 알림). 결과: 받기 주소(1시간)와 새 doc_id — doc_files로 다시 받고 doc_close로 지운다."),
        "inputSchema": {"type": "object", "required": ["parts", "format"], "properties": {
            "parts": {"type": "array", "items": {"type": "object", "required": ["doc_id"], "properties": {
                "doc_id": {"type": "string"},
                "pages": {"type": "string", "description": "쪽 범위(예: 3 또는 1-2,5) — PDF 원본은 원문 쪽 번호, PPT 원본은 슬라이드 번호"},
                "sheets": {"type": "array", "items": {"type": "string"}, "description": "엑셀 시트 이름(빼면 전체)"}}}},
            "format": {"type": "string", "enum": ["pdf", "docx", "pptx", "xlsx"]},
            "filename": {"type": "string", "description": "만들 파일 이름(확장자 빼고)"},
            "keep_hours": {"type": "integer", "description": "합친 파일을 남겨 둘 시간(1~24, 기본 보관 시간). 클라우드 작업처럼 나중에 doc_files로 받을 때"}}},
    },
    {
        "name": "doc_close",
        "description": "문서와 번역문·결과 파일을 보관소에서 바로 지운다(기본은 6시간 뒤 자동 삭제).",
        "inputSchema": {"type": "object", "required": ["doc_id"], "properties": {"doc_id": {"type": "string"}}},
    },
]


# ---------------- 서명 주소 ----------------

def _link_key() -> bytes:
    sec = os.environ.get("TL_LINK_SECRET") or ("link|" + ",".join(sorted(GATE_KEYS)))
    return hashlib.sha256(sec.encode()).digest()


def sign(body: dict, ttl: int = 3600) -> str:
    body = dict(body, x=int(time.time()) + ttl)
    tok = base64.urlsafe_b64encode(json.dumps(body, separators=(",", ":")).encode()).decode().rstrip("=")
    sig = hmac.new(_link_key(), tok.encode(), hashlib.sha256).hexdigest()[:32]
    return f"https://{_HOST['v']}/api/mcp?f={tok}&s={sig}"


def unsign(tok: str, sig: str):
    good = hmac.new(_link_key(), tok.encode(), hashlib.sha256).hexdigest()[:32]
    if not hmac.compare_digest(good, sig or ""):
        return None, "서명이 맞지 않습니다"
    body = json.loads(base64.urlsafe_b64decode(tok + "=" * (-len(tok) % 4)))
    if int(body.get("x", 0)) < time.time():
        return None, "주소가 만료됐습니다"
    return body, None


# ---------------- 문서 보관 ----------------

def _meta(doc_id, work=True):
    m = store.get_json(f"doc:{doc_id}:meta")
    if not m:
        raise ValueError(f"문서를 찾지 못했습니다 — 만료({max(1, TTL // 3600)}시간)됐거나 doc_id가 틀립니다. doc_open부터 다시 하세요")
    if work and m.get("final"):
        raise ValueError("결과 파일만 남긴 문서입니다(keep_hours) — 고치려면 원본으로 doc_open부터 다시 하세요. 파일은 doc_files로 받습니다")
    return m


def _touch(doc_id, m):
    store.put_json(f"doc:{doc_id}:meta", m)
    store.touch(f"tr:{doc_id}")
    if m.get("uid"):
        store.touch(f"up:{m['uid']}:doc")
    for k in ("src", "seg"):
        for i in range(int(m.get(f"{k}_n", 1))):
            store.touch(f"{k}:{doc_id}:{i}")
        store.touch(f"{k}:{doc_id}:n")


def _segs(doc_id):
    raw = store.get_bytes(f"seg:{doc_id}")
    if raw is None:
        raise ValueError("문서의 덩어리 정보가 만료됐습니다 — doc_open부터 다시 하세요")
    return json.loads(raw)


def _pages_sel(spec: str | None, n: int) -> list[int] | None:
    if not spec:
        return None
    out = set()
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a or 1), int(b or n)
            out.update(range(max(1, a), min(n, b) + 1))
        else:
            out.add(int(part))
    return sorted(p for p in out if 1 <= p <= n)


def _month():
    return time.strftime("%Y%m", time.gmtime(time.time() + 9 * 3600))


def _fetch(url: str) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (translate-layout-mcp)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read(MAX_FILE + 1)
        ctype = r.headers.get("content-type", "")
    if len(data) > MAX_FILE:
        raise ValueError("파일이 너무 큽니다(60MB 초과)")
    return data, ctype


def _is_image(filename: str, data: bytes) -> bool:
    h = data[:12]
    return bool(IMAGE_EXT.search(filename or "")) or h[:8] == b"\x89PNG\r\n\x1a\n" or h[:3] == b"\xff\xd8\xff" or \
        h[:4] in (b"II*\x00", b"MM\x00*") or (h[:4] == b"RIFF" and h[8:12] == b"WEBP")


def _kind(filename: str, data: bytes) -> str:
    if data[:5] == b"%PDF-" or filename.lower().endswith(".pdf"):
        return "pdf"
    if _is_image(filename, data):
        return "image"
    if re.search(r"\.(hwp|doc|xls|ppt)$", filename.lower()):
        raise ValueError("옛 형식(HWP·DOC·XLS·PPT)은 아직 열지 못합니다 — 한글·Office에서 HWPX·DOCX·XLSX·PPTX로 다시 저장해 올리세요")
    if hwpx.is_hwpx(filename, data):
        return "hwpx"
    k = ooxml.kind_of(filename, data) or mail.kind_of(filename, data)
    if not k:
        raise ValueError("지원하지 않는 형식입니다 — PDF·DOCX·PPTX·XLSX·HWPX·EML·MSG·HTML이 됩니다"
                         "(HWP·DOC·PPT·XLS 같은 옛 형식은 한글·Office에서 새 형식으로 저장해 올리세요)")
    return k


OUT_FMT = {"msg": "eml"}  # Outlook 메일은 .eml로 돌려줌(Outlook에서 그대로 열림)


def _extract(kind, data, ocr=None):
    if kind == "pdf":
        return pdfx.extract(data, ocr=ocr)
    if kind == "hwpx":
        return hwpx.extract(data)
    if kind in ("eml", "msg", "html"):
        return mail.extract(data, kind)
    return ooxml.extract(data, kind)


# ---------------- 도구 ----------------

def _text(obj) -> dict:
    return {"type": "text", "text": obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)}


def t_upload(a):
    name = a.get("filename") or "document"
    uid = "u" + secrets.token_hex(8)
    store.put_json(f"up:{uid}:meta", {"name": name, "t": int(time.time())})
    url = sign({"m": "put", "u": uid})
    size = int(a.get("size_bytes") or 0)
    parts = max(1, -(-size // PART)) if size else None
    how = (f'curl -sS -T "{name}" "{url}"' if not parts or parts == 1 else
           f'split -b {PART} -d "{name}" part_ && i=0; for f in part_*; do curl -sS -T "$f" "{url}&part=$i"; i=$((i+1)); done')
    return {"upload_id": uid, "put_url": url, "parts": parts, "how": how,
            "next": f"올린 뒤 doc_open(upload_id='{uid}', filename='{name}')"}


def t_open(a):
    name = a.get("filename") or ""
    lang = (a.get("target_lang") or "ko").strip()
    uid = None
    if a.get("reparse"):
        did = a.get("doc_id")
        if not did and a.get("upload_id"):
            did = (store.get_json(f"up:{a['upload_id']}:doc") or {}).get("doc_id")
        if not did:
            raise ValueError("reparse는 앞서 연 문서의 doc_id(또는 그 upload_id)가 필요합니다")
        return _reparse(did, _meta(did))
    if a.get("upload_id"):
        uid = a["upload_id"]
        prev = store.get_json(f"up:{uid}:doc")
        if prev and prev.get("doc_id"):  # 같은 파일로 앞서 연 문서가 남아 있으면 그대로 이어 쓴다(1.5.0)
            pm = store.get_json(f"doc:{prev['doc_id']}:meta")
            if pm and not pm.get("final"):
                return _status(prev["doc_id"], pm)
    used = store.db_bytes()
    if used > STORE_LIMIT:
        raise ValueError(f"번역 보관소가 거의 찼습니다({used // 1_000_000}MB) — 다른 번역이 끝나 지워질 때까지 잠시 뒤 다시 하세요")
    if a.get("upload_id"):
        up = store.get_json(f"up:{uid}:meta")
        if not up:
            raise ValueError("올린 파일을 찾지 못했습니다(1시간 만료) — doc_upload부터 다시 하세요")
        name = name or up.get("name", "")
        chunks = []
        for i in range(0, 64):
            b = store.get_bytes(f"up:{uid}:p{i}")
            if b is None:
                break
            chunks.append(b)
        if not chunks:
            prev = store.get_json(f"up:{uid}:doc")
            if prev and prev.get("doc_id") and store.get_json(f"doc:{prev['doc_id']}:meta"):
                raise ValueError(f"이 파일로 연 문서({prev['doc_id']})는 결과 파일만 남아 있습니다 — 다시 번역하려면 원본을 새로 올리세요")
            raise ValueError("올린 내용이 없습니다 — put_url로 PUT 했는지 확인하세요(같은 파일로 연 문서가 만료됐으면 원본을 다시 올리세요)")
        data = b"".join(chunks)
        # 1.8.8: 먼저 받은 doc_link 주소(조각별 getup)가 doc_open 뒤에도 읽히도록 조각 크기를 남긴다
        store.put_json(f"up:{uid}:sizes", [len(c) for c in chunks])
        for i in range(len(chunks)):
            store.del_bytes(f"up:{uid}:p{i}")
    elif a.get("source_url"):
        data, ctype = _fetch(a["source_url"])
        name = name or re.sub(r"[?#].*$", "", a["source_url"].rstrip("/").rsplit("/", 1)[-1]) or "document"
        if "pdf" in ctype and not name.lower().endswith(".pdf"):
            name += ".pdf"
    elif a.get("content_base64"):
        data = base64.b64decode(a["content_base64"])
    else:
        raise ValueError("upload_id·source_url·content_base64 중 하나가 필요합니다")
    kind = _kind(name, data)
    from_image = False
    if kind == "image":  # 그림(스캔 JPG·PNG 등)은 한 쪽짜리 PDF로 바꿔 스캔 쪽처럼 다룬다
        import pymupdf
        im = pymupdf.open(stream=data, filetype=(IMAGE_EXT.search(name).group(1).lower() if IMAGE_EXT.search(name) else None))
        data = im.convert_to_pdf()
        kind, from_image = "pdf", True
        name = IMAGE_EXT.sub(".pdf", name) if IMAGE_EXT.search(name) else (name or "image") + ".pdf"
    t0 = time.time()
    ocr = None
    if kind == "pdf":
        fig = a.get("figures", True) is not False
        ocr = {"scan": a.get("ocr_engine") or "prefer_google", "figures": (a.get("figure_engine") or "prefer_google") if fig else None,
               "caller": CALLER.get()}
    ex = _extract(kind, data, ocr)
    segs = ex["segments"]
    doc_id = "d" + secrets.token_hex(8)
    src_n = store.put_bytes(f"src:{doc_id}", data)
    seg_n = store.put_bytes(f"seg:{doc_id}", json.dumps(segs, ensure_ascii=False).encode())
    todo = [s for s in segs if s["translate"] and s["kind"] != "header_footer"]
    m = {"name": name, "kind": kind, "lang": lang, "pages": len(ex.get("pages") or []), "src_n": src_n, "seg_n": seg_n,
         "t": int(time.time()), "bytes": len(data), "from_image": from_image}
    if uid:
        m["uid"] = uid
        store.put_json(f"up:{uid}:doc", {"doc_id": doc_id})
    if ex.get("ocr_left_jobs"):  # 다 하지 못한 글자 인식 — 같은 upload_id로 다시 열면 이어서 한다(1.5.1)
        m["ocr_left"] = ex["ocr_left_jobs"]
    store.put_json(f"doc:{doc_id}:meta", m)
    store.incr(f"use:{_month()}:docs")
    if m["pages"]:
        store.incr(f"use:{_month()}:pages", m["pages"])
    kinds = {}
    for s in todo:
        kinds[KIND_NOTE.get(s["kind"], s["kind"])] = kinds.get(KIND_NOTE.get(s["kind"], s["kind"]), 0) + 1
    hf = [s for s in segs if s["kind"] == "header_footer" and s["translate"]]
    return {"doc_id": doc_id, "format": kind, "filename": name, "pages": m["pages"] or None,
            "segments_to_translate": len(todo), "chars_to_translate": sum(s["chars"] for s in todo),
            "by_kind": kinds, "header_footer_segments": len(hf),
            "not_text": len([s for s in segs if not s["translate"]]),
            "scanned_pages": ex.get("scanned_pages") or [],
            "pages_with": _features(kind, data, segs),
            "ocr": _ocr_summary(ex),
            "seconds": round(time.time() - t0, 1),
            "next": "doc_segments(doc_id)로 덩어리를 받아 번역한 뒤 doc_put으로 넣으세요",
            "note": _open_note(ex, from_image)}


def _features(kind, data, segs):
    if kind != "pdf":
        return None
    try:
        return pdfx.page_features(data, segs)
    except Exception:
        return None


def _ocr_summary(ex):
    info = ex.get("ocr") or []
    if not info and not ex.get("ocr_not_done_pages"):
        return None
    eng = {}
    for i in info:
        if i.get("engine"):
            k = ("스캔 쪽" if i.get("kind") == "scan_text" else "그림") + "·" + ("구글" if i["engine"] == "google" else "무료")
            eng[k] = eng.get(k, 0) + 1
    return {"recognized": eng, "segments": sum(i.get("segments") or 0 for i in info),
            "table_pages": sorted({i["page"] for i in info if i.get("table_cells")}) or None,
            "errors": [i for i in info if i.get("error")][:5] or None,
            "not_done_pages": ex.get("ocr_not_done_pages") or None,
            "figures_found": ex.get("figures"),
            "figures_skipped_repeated": ex.get("figures_skipped") or None}


def _open_note(ex, from_image):
    notes = []
    if from_image:
        notes.append("그림 파일을 한 쪽 PDF로 바꿔 글자 인식했습니다. 결과는 pdf·docx·pptx로 만듭니다")
    if ex.get("scanned_pages") or ex.get("ocr"):
        notes.append("스캔 쪽·그림 속 글자는 글자 인식(OCR) 결과라 숫자·이름이 틀릴 수 있습니다 — 덩어리 종류 '인식 글'은 원문 그림과 대조가 필요합니다. "
                     "번역하지 않고 doc_build를 부르면 인식 글을 고칠 수 있는 Word·PPT(그리고 글자 찾기가 되는 PDF)로 바꿔 줍니다")
    if ex.get("ocr_not_done_pages"):
        notes.append(f"글자 인식이 남았습니다(한 번에 {pdfx.OCR_CAP}건) — 같은 upload_id로 doc_open을 다시 부르면 이어서 인식합니다(넣어 둔 번역문은 그대로). "
                     f"ocr.not_done_pages가 없어질 때까지 되풀이하세요. 남은 쪽: {ex['ocr_not_done_pages'][:20]}")
    return " / ".join(notes) or None


def _squash(t: str) -> str:
    return re.sub(r"\s+", "", t or "")


def _reparse(doc_id, m):
    """1.7.2: 연 PDF의 글 덩어리를 지금 판으로 다시 나누고 넣어 둔 번역문을 옮긴다. 서버가 문단 잇기를 고쳐도 이미 연 문서는 예전
    덩어리 그대로라, 고친 배치를 쓰려면 처음부터 다시 번역해야 했다(2026-12-10 중국어 논문 — 괄호로 시작하는 줄에서 문단이 갈림).
    옮기는 규칙: 같은 쪽에 글이 같은 예전 덩어리가 있으면 그 번역문, 새 덩어리 안에 든 예전 덩어리 여럿을 이어 붙인 글이 새 덩어리
    글과 같으면(빈칸 무시) 그 번역문들을 차례로 이어 붙인다. 그 밖(글이 달라진 덩어리)은 번역할 것으로 남긴다. 인식 덩어리는 그대로."""
    if m["kind"] != "pdf":
        raise ValueError("reparse는 PDF 문서만 됩니다")
    data = store.get_bytes(f"src:{doc_id}")
    if not data:
        raise ValueError("원본이 만료됐습니다 — doc_open부터 다시 하세요")
    old = _segs(doc_id)
    tr = store.hgetall(f"tr:{doc_id}")
    ex = _extract("pdf", data, None)
    keep_ocr = [s for s in old if s.get("ocr")]
    new = [s for s in ex["segments"] if not s.get("ocr")]
    sep = "" if (m.get("lang") or "ko").lower()[:2] in ("zh", "ja") else " "
    by_page: dict = {}
    for s in old:
        if not s.get("ocr"):
            by_page.setdefault(s.get("page"), []).append(s)
    ntr, moved, joined, left = {}, 0, 0, []
    used = set()
    for n in new:
        cand = [o for o in by_page.get(n.get("page"), []) if o["id"] not in used]
        same = next((o for o in cand if _squash(o["text"]) == _squash(n["text"])), None)
        if same is not None:
            used.add(same["id"])
            if same["id"] in tr:
                ntr[n["id"]] = tr[same["id"]]
                moved += 1
            continue
        nb = n.get("bbox")
        inside = [o for o in cand if nb and o.get("bbox") and nb[0] - 2 <= (o["bbox"][0] + o["bbox"][2]) / 2 <= nb[2] + 2
                  and nb[1] - 2 <= (o["bbox"][1] + o["bbox"][3]) / 2 <= nb[3] + 2]
        if inside and "".join(_squash(o["text"]) for o in inside) == _squash(n["text"]) and all(o["id"] in tr for o in inside):
            ntr[n["id"]] = sep.join(tr[o["id"]].strip() for o in inside)
            used.update(o["id"] for o in inside)
            joined += 1
        elif n["translate"] and n["kind"] != "header_footer" and any(o["id"] in tr for o in inside):
            left.append(n["id"])  # 번역해 두었던 글이 다시 나뉘어 옮기지 못한 덩어리 — 다시 번역해야 함
    for o in keep_ocr:
        if o["id"] in tr:
            ntr[o["id"]] = tr[o["id"]]
    segs = new + keep_ocr
    m["seg_n"] = store.put_bytes(f"seg:{doc_id}", json.dumps(segs, ensure_ascii=False).encode())
    store.delete(f"tr:{doc_id}")
    if ntr:
        store.hset(f"tr:{doc_id}", ntr)
    m["reparsed"] = int(time.time())
    _touch(doc_id, m)
    todo = [s for s in segs if s["translate"] and s["kind"] != "header_footer"]
    rem = [s for s in todo if s["id"] not in ntr]
    return {"doc_id": doc_id, "reparsed": True, "segments_before": len(old), "segments_now": len(segs),
            "translations_moved": moved, "translations_joined": joined, "remaining_segments": len(rem),
            "remaining_chars": sum(s["chars"] for s in rem), "retranslate_ids": left[:40],
            "pages_with": _features("pdf", data, segs),
            "next": "doc_segments(doc_id)로 남은 덩어리를 받으세요" if rem else "doc_build(doc_id)",
            "note": "덩어리 id가 바뀌었습니다 — 예전 id로 doc_put 하지 마세요. 갈렸던 덩어리를 합친 번역문은 조각 번역문을 이어 붙인 것이라 이음매 문장을 한 번 확인하세요"}


def _status(doc_id, m):
    """다시 연 문서의 진행 상황(같은 upload_id로 doc_open을 다시 부른 때)."""
    segs = _segs(doc_id)
    ocr = None
    if m.get("ocr_left") and m["kind"] == "pdf":  # 남은 글자 인식을 이어서 한다(1.5.1)
        data = store.get_bytes(f"src:{doc_id}")
        if data:
            segs, info, rest = pdfx.ocr_more(data, m["ocr_left"], segs, caller=CALLER.get())
            m["seg_n"] = store.put_bytes(f"seg:{doc_id}", json.dumps(segs, ensure_ascii=False).encode())
            if rest:
                m["ocr_left"] = rest
            else:
                m.pop("ocr_left", None)
            store.put_json(f"doc:{doc_id}:meta", m)
            ocr = _ocr_summary({"ocr": info, "ocr_not_done_pages": sorted({j[0] + 1 for j in rest})})
            if ocr:
                ocr.pop("figures_found", None)
    tr = store.hgetall(f"tr:{doc_id}")
    todo = [s for s in segs if s["translate"] and s["kind"] != "header_footer"]
    left = [s for s in todo if s["id"] not in tr]
    _touch(doc_id, m)
    if ocr:
        nd = ocr.get("not_done_pages")
        return {"doc_id": doc_id, "reopened": True, "format": m["kind"], "filename": m["name"], "pages": m["pages"] or None,
                "segments_to_translate": len(todo), "chars_to_translate": sum(s["chars"] for s in todo),
                "translated_segments": len(todo) - len(left), "remaining_segments": len(left),
                "remaining_chars": sum(s["chars"] for s in left), "staged_pages": m.get("stg") or None, "ocr": ocr,
                "next": ("같은 upload_id로 doc_open을 다시 불러 남은 글자 인식을 이어 하세요" if nd else "doc_segments(doc_id)로 남은 덩어리를 받으세요"),
                "note": "남은 글자 인식을 이어서 했습니다 — 새로 생긴 인식 덩어리가 더해졌고 넣어 둔 번역문은 그대로입니다"
                        + (f" / 아직 인식하지 못한 쪽: {nd[:20]}" if nd else " / 글자 인식을 모두 마쳤습니다")}
    return {"doc_id": doc_id, "reopened": True, "format": m["kind"], "filename": m["name"], "pages": m["pages"] or None,
            "segments_to_translate": len(todo), "chars_to_translate": sum(s["chars"] for s in todo),
            "translated_segments": len(todo) - len(left), "remaining_segments": len(left),
            "remaining_chars": sum(s["chars"] for s in left), "staged_pages": m.get("stg") or None,
            "next": ("doc_segments(doc_id)로 남은 덩어리를 받으세요" if left else "doc_build(doc_id)"),
            "note": "같은 파일로 앞서 연 문서입니다 — 넣어 둔 번역문은 그대로 있고 남은 덩어리만 받으면 됩니다"}


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_LAT = re.compile(r"[A-Za-z]")


def t_segments(a):
    doc_id = a["doc_id"]
    m = _meta(doc_id)
    segs = _segs(doc_id)
    tr = store.hgetall(f"tr:{doc_id}")
    sel = set(_pages_sel(a.get("pages"), m["pages"] or 0) or []) if a.get("pages") and m["kind"] == "pdf" else None
    pend = a.get("pending_only", True) is not False
    hf = bool(a.get("include_header_footer"))
    pool = [s for s in segs if s["translate"] and (hf or s["kind"] != "header_footer")
            and (sel is None or s.get("page") in sel) and (not pend or s["id"] not in tr)]
    off = int(a.get("offset") or 0)
    cap = min(int(a.get("max_chars") or 12000), 40000)
    nmax = max(1, min(int(a.get("max_segments") or 120), 400))  # 짧은 덩어리(그림 속 글)가 많으면 한 번에 400개씩 나가 doc_put 인자가 너무 커졌다(1.5.2)
    out, used, i = [], 0, off
    # 1.7.11: 중국어·일본어 문서 안의 영어 덩어리(그림·표 제목의 영어판 'Fig. 1 …', 영문 초록·참고문헌)는 같은 내용의 원어
    # 덩어리가 따로 있어, 둘 다 번역하면 번역본에 같은 제목이 두 번 나온다(2026-12-11 '그림 1'·'Fig. 1' 지적). 표시만 해 준다
    # 1.7.13: 글자 수로 견주면(1.7.11) 영어 참고문헌·영문 초록이 긴 중국어 논문이 '영어 문서'로 잡혀 표시가 하나도 붙지 않았다
    # (2026-12-11 중국어 논문 — 한자 대 라틴 글자). 한자 한 글자가 영어 낱말 하나쯤이라 글자 수 비교는 맞지 않는다.
    # 한자·가나가 든 덩어리가 본문·제목 덩어리의 15% 이상이면 중국어·일본어 문서로 본다(시험: 중국어 논문 26% — 영어 참고문헌이
    # 한 편씩 덩어리라 낮게 나옴, 일본어 논문 48%, 영어 논문 0%)
    cjk_main = m.get("cjk_main2")
    if cjk_main is None:
        body = [x for x in segs if x["translate"] and not x.get("ocr") and x["kind"] != "header_footer"]
        cj = sum(1 for x in body if _CJK.search(x["text"]))
        cjk_main = m["cjk_main2"] = bool(body) and cj >= 0.15 * len(body)
    while i < len(pool) and len(out) < nmax and (not out or used + pool[i]["chars"] <= cap):
        s = pool[i]
        row = {"id": s["id"], "kind": KIND_NOTE.get(s["kind"], s["kind"]), "text": s["text"]}
        if cjk_main and not s.get("ocr") and not _CJK.search(s["text"]) and len(_LAT.findall(s["text"])) >= 12:
            row["other_lang"] = "영어 — 같은 내용의 원어 덩어리가 따로 있는지 보고, 있으면 원문 그대로 넣는다"
        if (s.get("ocr") or {}).get("partial"):
            row["partial"] = "인식이 이 칸 글의 일부만 읽었다 — doc_preview(focus=figures)로 원문 그림을 보고 빠진 글까지 번역해 넣는다(칸 안은 통째로 지우고 쓴다)"
        if s.get("page"):
            row["page"] = s["page"]
        if a.get("detail"):
            row.update({"bbox": s.get("bbox"), "align": s.get("align")})
            if s.get("ocr"):
                row["ocr"] = {k: s["ocr"].get(k) for k in ("lines", "room", "box", "shape", "words") if s["ocr"].get(k) is not None}
        out.append(row)
        used += s["chars"]
        i += 1
    _touch(doc_id, m)
    return {"doc_id": doc_id, "segments": out, "chars": used, "next_offset": i if i < len(pool) else None,
            "remaining_after_this": len(pool) - i,
            "note": ("pending_only 목록이라, 이번 덩어리를 doc_put으로 넣은 뒤 다음 호출은 offset 없이(0부터) 부르면 됩니다" if pend else None)}


def t_put(a):
    doc_id = a["doc_id"]
    m = _meta(doc_id)
    segs = _segs(doc_id)
    by = {s["id"]: s for s in segs}
    items = a.get("items") or []
    if isinstance(items, str):
        items = json.loads(items)
    if isinstance(items, dict):
        items = [{"id": k, "text": v} for k, v in items.items()]
    good, unknown, tagp, nump = {}, [], [], []
    for it in items:
        sid, txt = str(it.get("id", "")), it.get("text")
        if sid not in by or txt is None:
            unknown.append(sid)
            continue
        txt = str(txt)
        good[sid] = txt
        tb = tag_balance(txt)
        if tb:
            tagp.append({"id": sid, "problem": tb[:3]})
        nd = checks.number_diff(by[sid]["text"], txt) if txt.strip() else None
        if nd:
            nump.append(dict(id=sid, **nd))
    if good:
        store.hset(f"tr:{doc_id}", good)
        store.incr(f"use:{_month()}:chars", sum(len(plain(by[k]["text"])) for k in good))
    tr = store.hgetall(f"tr:{doc_id}")
    left = [s for s in segs if s["translate"] and s["kind"] != "header_footer" and s["id"] not in tr]
    _touch(doc_id, m)
    over = {k: len(v) for k, v in (("unknown_ids", unknown), ("tag_problems", tagp), ("number_mismatch", nump)) if len(v) > 20}
    return {"saved": len(good), "unknown_ids": unknown[:20], "tag_problems": tagp[:20], "number_mismatch": nump[:20],
            **({"list_totals": over} if over else {}),
            "remaining_segments": len(left), "remaining_chars": sum(s["chars"] for s in left),
            "next": "doc_build(doc_id)" if not left else "doc_segments(doc_id)로 남은 덩어리를 받으세요"}


def t_build(a):
    doc_id = a["doc_id"]
    m = _meta(doc_id)
    segs = _segs(doc_id)
    tr = store.hgetall(f"tr:{doc_id}")
    data = store.get_bytes(f"src:{doc_id}")
    if data is None:
        raise ValueError("원본이 만료됐습니다 — doc_open부터 다시 하세요")
    lang = (a.get("target_lang") or m.get("lang") or "ko").strip()
    kind = m["kind"]
    fmts = a.get("formats") or [OUT_FMT.get(kind, kind)]
    if isinstance(fmts, str):
        fmts = [x.strip() for x in fmts.split(",") if x.strip()]
    stem = a.get("filename") or (re.sub(r"\.[A-Za-z0-9]+$", "", m["name"] or "document") + "_" + lang)
    if a.get("merge"):
        return _merge(doc_id, m, segs, tr, fmts, stem, lang, a)
    stage = bool(a.get("stage"))
    if stage and (kind != "pdf" or not a.get("pages")):
        raise ValueError("stage는 PDF 원본에서 pages(예: 1-50)와 함께 씁니다")
    report = {}
    sel = _pages_sel(a.get("pages"), m["pages"] or 0) if kind == "pdf" else None
    if kind == "pdf":
        import pymupdf
        if sel is None and m["pages"] > MAX_PAGES_BUILD:
            sel = list(range(1, MAX_PAGES_BUILD + 1))
            report["pages_note"] = f"한 번에 {MAX_PAGES_BUILD}쪽까지 만듭니다 — pages로 나머지를 나눠 만드세요"
        if sel:
            d = pymupdf.open(stream=data, filetype="pdf")
            d.select([p - 1 for p in sel])
            data = d.tobytes(garbage=3, deflate=True)
            remap = {p: i + 1 for i, p in enumerate(sel)}
            segs = [dict(s, id=s["id"], page=remap[s["page"]]) for s in segs if s.get("page") in remap]
    files, t0 = [], time.time()
    list_totals = {}
    lay = None  # Word·PPT를 함께 만들 때 쪽 배치(바탕 그림 그리기가 가장 오래 걸림)를 한 번만 계산(1.5.0)
    first = sel[0] if sel else 1
    for f in fmts:
        if kind == "pdf" and f == "pdf":
            labels = None
            if a.get("page_label"):
                orig = sel or list(range(1, (m["pages"] or 0) + 1))
                labels = {i: str(a["page_label"]).replace("{n}", str(p)) for i, p in enumerate(orig)}
            out, rep = pdfx.build(data, segs, tr, lang, labels)
            m["built_pages"] = sel or list(range(1, (m["pages"] or 0) + 1))  # 1.7.17: doc_preview가 원문 쪽 → 결과 쪽을 찾는다
            report["pdf"] = {"shrunk": len(rep["shrunk"]), "shrunk_ids": [x["id"] for x in rep["shrunk"] if x["scale"] < 0.8][:30],
                             "overflow_ids": rep["overflow"][:30], "overlap_pairs": rep.get("overlap", [])[:30]}
            list_totals.update(overflow_ids=len(rep["overflow"]), overlap_pairs=len(rep.get("overlap", [])),
                               shrunk_ids=sum(1 for x in rep["shrunk"] if x["scale"] < 0.8))
            if stage:
                store.put_bytes(f"stg:{doc_id}:pdf:{first:05d}", out)
                continue
        elif kind == "pdf" and f in ("docx", "pptx"):
            from tl import officex
            if lay is None:
                lay = officex.layout(data, segs, tr, lang)
                if stage:
                    store.put_bytes(f"stg:{doc_id}:lay:{first:05d}", officex.dump_pages(lay))
            if stage:
                continue
            out = (officex.to_docx if f == "docx" else officex.to_pptx)(data, segs, tr, lang, pages=lay)
        elif kind == "hwpx" and f == "hwpx":
            out, rep = hwpx.build(data, tr, lang)
        elif kind in ("eml", "msg", "html") and f == OUT_FMT.get(kind, kind):
            out, rep = mail.build(data, kind, tr, lang)
        elif kind != "pdf" and f == kind:
            out, rep = ooxml.build(data, kind, tr, lang)
            if rep.get("format_lost"):
                # 원문의 밑줄·취소선·형광펜 등이 번역문에서 사라진 덩어리 — 원문의 <cN> 태그를 같은 뜻의 낱말에 둘러 다시 넣으면 되살아난다
                report["format_lost"] = rep["format_lost"][:30]
                list_totals["format_lost"] = len(rep["format_lost"])
        else:
            raise ValueError(f"{kind} 원본에서는 {f}를 만들 수 없습니다 — {OUT_FMT.get(kind, kind)}로 만듭니다")
        files.append(_store_out(doc_id, f, f"{stem}.{f}", out))
        if kind == "pdf":  # 1.8.0: doc_combine이 원문 쪽 → 결과 파일 쪽을 찾는다
            m.setdefault("built_map", {})[f] = sel or list(range(1, (m["pages"] or 0) + 1))
    # 점검
    want = [s for s in segs if s["translate"] and s["kind"] != "header_footer"]
    missing = [s["id"] for s in want if s["id"] not in tr]
    nums, tags = [], []
    for s in segs:
        if s["id"] in tr and str(tr[s["id"]]).strip():  # 일부러 비운 덩어리는 숫자 점검에서 뺀다(1.7.19)
            nd = checks.number_diff(s["text"], tr[s["id"]])
            if nd:
                nums.append(dict(id=s["id"], **nd))
            tb = tag_balance(tr[s["id"]])
            if tb:
                tags.append({"id": s["id"], "problem": tb[:3]})
    report.update({"missing_translation": len(missing), "missing_ids": missing[:30], "number_mismatch": nums[:30],
                   "tag_problems": tags[:20], "seconds": round(time.time() - t0, 1)})
    if kind == "pdf":
        report["not_translated_kinds"] = "머리말·꼬리말은 doc_segments(include_header_footer=true)로 받아 넣은 것만 바뀝니다"
        ocr_n = sum(1 for s in segs if s.get("ocr"))
        if ocr_n:
            report["ocr_segments"] = ocr_n
            if not tr:
                report["mode"] = ("번역 없이 변환 — PDF는 그림 그대로 두고 보이지 않는 글자 층을 넣어 찾기·복사가 되게, "
                                  "Word·PPT는 인식 글을 고칠 수 있는 글상자로 넣었습니다(인식 오류는 원문 그림과 대조해 고치세요)")
    # 1.8.11: 목록은 30개(태그 20개)까지만 싣는데 전체 개수가 없어 '30개가 전부'로 읽혔다 — 넘치면 전체 수를 함께 준다
    tot = {"number_mismatch": len(nums), "tag_problems": len(tags), "missing_ids": len(missing)}
    for k, n_ in list_totals.items():
        tot[k] = n_
    cut = {k: v for k, v in tot.items() if v > (20 if k == "tag_problems" else 30)}
    if cut:
        report["list_totals"] = cut
        report["list_note"] = "점검 목록은 앞부분만 실었습니다 — 전체 개수는 list_totals. 실린 것을 고친 뒤 다시 만들면 나머지가 나옵니다"
    if stage:
        last = sel[-1]
        stg = [x for x in (m.get("stg") or []) if x[0] != first] + [[first, last]]
        m["stg"] = sorted(stg)
        sq = {str(k): v for k, v in (m.get("stg_seq") or {}).items() if int(k) in {x[0] for x in stg}}
        sq[str(first)] = max(sq.values(), default=0) + 1  # 나중에 쌓은 묶음이 겹치는 쪽을 덮어쓴다(1.5.3)
        m["stg_seq"] = sq
        m["stg_fmts"] = sorted(set(m.get("stg_fmts") or []) | set(fmts))
        _touch(doc_id, m)
        done = sum(b - a + 1 for a, b in m["stg"])
        return {"staged": f"{first}-{last}", "staged_pages": m["stg"], "pages_done": done, "pages_total": m["pages"],
                "check": report, "next": ("다음 쪽 묶음을 stage로 만드세요" if done < (m["pages"] or 0) else
                                          "doc_build(doc_id, formats, merge=true)로 한 파일로 합치세요")}
    return _finish(doc_id, m, files, report, a)


def _ring_bg(page, r) -> str:
    """칸 둘레 안쪽 띠에서 가장 흔한 색(덧쓰기 바탕)."""
    try:
        pix = page.get_pixmap(dpi=96, clip=r, alpha=False)
        w, h, n, b = pix.width, pix.height, pix.n, pix.samples
        cnt = {}
        for y in range(h):
            for x in range(w):
                if 1 < x < w - 2 and 1 < y < h - 2:
                    continue
                i = (y * w + x) * n
                c = tuple(v // 8 * 8 for v in b[i:i + 3])
                cnt[c] = cnt.get(c, 0) + 1
        c = max(cnt, key=cnt.get)
        return "#%02x%02x%02x" % c
    except Exception:  # noqa: BLE001
        return "#ffffff"


def t_patch(a):
    """1.7.18: 덩어리 없는 글 덧쓰기 — 글자 인식이 놓친 그림 속 원문은 덩어리가 없어 번역문을 넣을 길이 없었다. 계정은 쪽 그림을 보고 손으로
    지우고 다시 그렸고, 에이전트는 남겨 둔 채 냈다(2026-12-11 시험 36). doc_preview로 보고 이 도구로 칸마다 덧쓴다."""
    import pymupdf
    doc_id = a["doc_id"]
    m = _meta(doc_id)
    if m.get("kind") != "pdf":
        raise ValueError("doc_patch는 PDF 원본만")
    segs = _segs(doc_id)
    used = {x["id"] for x in segs} | set(m.get("patch_ids") or [])  # 1.7.22: 뺀 덧쓰기 id도 다시 쓰지 않는다
    rm = {str(x) for x in (a.get("remove") or [])}
    if rm:
        segs = [x for x in segs if not (x.get("patch") and x["id"] in rm)]
        store.hdel(f"tr:{doc_id}", *rm)
    items = a.get("items") or []
    if isinstance(items, str):
        items = json.loads(items)
    src = store.get_bytes(f"src:{doc_id}")
    d0 = pymupdf.open(stream=src, filetype="pdf")
    added, tr, bad = [], {}, []
    for it in items:
        try:
            pg = int(it["page"])
            r = pymupdf.Rect([float(v) for v in it["bbox"]][:4])
            if not 1 <= pg <= len(d0) or r.is_empty or r.width < 2 or r.height < 2:
                raise ValueError
        except Exception:  # noqa: BLE001
            bad.append(it)
            continue
        r &= d0[pg - 1].rect
        k = 1
        while f"p{pg}-a{k}" in used:
            k += 1
        sid = f"p{pg}-a{k}"
        used.add(sid)
        txt = str(it.get("text") or "")
        size = float(it.get("size") or max(4.0, min(10.0, r.height * 0.55)))
        bg = it.get("bg") or _ring_bg(d0[pg - 1], r)
        lum = sum(int(bg[i:i + 2], 16) * w for i, w in ((1, 0.299), (3, 0.587), (5, 0.114))) / 255 if len(bg) == 7 else 1.0
        fg = it.get("color") or ("#ffffff" if lum < 0.5 else "#000000")  # 1.7.19: 짙은 바탕(색 막대)이면 흰 글자
        segs.append({"id": sid, "page": pg, "kind": "figure_text", "rot": 0, "translate": True, "patch": True,
                     "bbox": [round(v, 2) for v in r], "size": round(size, 1), "color": fg,
                     "bold": bool(it.get("bold")), "italic": False, "lh": None, "align": it.get("align") or "center", "colors": {},
                     "text": str(it.get("source") or "(덧쓰기)"), "chars": len(txt),
                     "ocr": {"bg": bg, "conf": 100, "engine": "patch", "lines": [[round(v, 2) for v in r]],
                             "room": [round(v, 2) for v in r], "box": True, "valign": "middle"}})
        tr[sid] = txt
        added.append({"id": sid, "page": pg, "bbox": [round(v, 1) for v in r], "bg": bg})
    m["seg_n"] = store.put_bytes(f"seg:{doc_id}", json.dumps(segs, ensure_ascii=False).encode())
    m["patch_ids"] = sorted(i for i in used if "-a" in i)
    if tr:
        store.hset(f"tr:{doc_id}", tr)
    _touch(doc_id, m)
    return {"added": added, "removed": sorted(rm), "bad_items": bad[:5],
            "next": "doc_build로 다시 만든 뒤 doc_preview로 확인"}


PREVIEW_W = 1400  # 한 장 그림의 가로 화소 상한(쪽 전체 나란히 보기 — 원문·번역 각 700화소 안팎)


def t_preview(a):
    """1.7.17: 결과 쪽 그림(원문과 나란히). 번역 서버 점검은 덩어리로 들어간 글만 보므로, 글자 인식이 놓쳐 그림에 남은 원문 글자·지워진 선·
    체크 표시는 사람이 쪽 그림을 봐야 찾는다 — 계정은 셸로 쪽을 그려 고쳤고 업무 에이전트는 그림을 볼 수 없어 그대로 나갔다(2026-12-11 시험 36)."""
    import pymupdf
    doc_id = a["doc_id"]
    m = _meta(doc_id, work=False)  # keep_hours로 결과만 남긴 문서도 번역 쪽은 볼 수 있다
    if m.get("kind") != "pdf":
        raise ValueError("doc_preview는 PDF 원본의 PDF 결과만 그립니다 — Word·PPT 등은 파일을 받아 확인하세요")
    pg = int(a.get("page") or 0)
    built = m.get("built_pages") or []
    out = store.get_bytes(f"out:{doc_id}:pdf")
    view = a.get("view") or "both"
    if view != "original" and (out is None or pg not in built):
        raise ValueError(f"{pg}쪽이 든 PDF 결과가 없습니다 — doc_build(formats에 pdf, pages에 이 쪽)를 먼저 부르세요"
                         + (f" (마지막으로 만든 쪽: {_ranges(built)})" if built else ""))
    src = store.get_bytes(f"src:{doc_id}")
    if view != "translated" and src is None:
        if view == "original":
            raise ValueError("원본이 지워졌습니다(keep_hours로 결과만 남긴 문서) — view=translated로 보세요")
        view = "translated"
    docs = []
    if view in ("both", "original"):
        d0 = pymupdf.open(stream=src, filetype="pdf")
        if not 1 <= pg <= len(d0):
            raise ValueError(f"page는 1~{len(d0)}")
        docs.append(("원문", d0[pg - 1]))
    if view in ("both", "translated"):
        d1 = pymupdf.open(stream=out, filetype="pdf")
        docs.append(("번역", d1[built.index(pg)]))
    base = docs[0][1].rect
    clips = []
    if a.get("bbox"):
        b = [float(x) for x in a["bbox"]][:4]
        if len(b) != 4:
            raise ValueError("bbox는 [x0,y0,x1,y1]")
        clips = [pymupdf.Rect(b) + (-6, -6, 6, 6)]
    elif a.get("focus") == "figures":
        pa = abs(base)
        for i in docs[0][1].get_image_info():
            r = pymupdf.Rect(i["bbox"]) & base
            if abs(r) > 0.02 * pa and all(abs(r & c) < 0.5 * abs(r) for c in clips):
                clips.append(r + (-4, -4, 4, 4))
        if not clips:
            raise ValueError(f"{pg}쪽에서 그림을 찾지 못했습니다 — focus=page나 bbox로 보세요")
        clips = clips[:4]
    else:
        clips = [base]
    content, notes, boxes = [], [], []
    if a.get("focus") == "figures" or a.get("bbox"):
        # 1.7.18: 칸(네모 테두리)마다 번호·좌표와 그 칸에 든 덩어리 — 덩어리 없는 칸은 글자 인식이 놓친 글이므로 doc_patch 자리
        import numpy as np
        from tl import rects as _rects
        segs = [x for x in (_segs(doc_id) if store.get_bytes(f"seg:{doc_id}") else []) if x.get("page") == pg]
        trm = store.hgetall(f"tr:{doc_id}") if not m.get("final") else {}
        for c in clips:
            z = 3.0
            pix = docs[0][1].get_pixmap(matrix=pymupdf.Matrix(z, z), clip=c & base, alpha=False)
            arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].mean(axis=2)
            for r in sorted(_rects.find_rects(arr), key=lambda q: (round(q[1] / (6 * z)), q[0])):
                b = pymupdf.Rect(c.x0 + r[0] / z, c.y0 + r[1] / z, c.x0 + r[2] / z, c.y0 + r[3] / z)
                if b.width > 0.8 * c.width and b.height > 0.8 * c.height:
                    continue  # 그림 틀
                inner = b + (1, 1, -1, -1)
                ins = [x for x in segs if pymupdf.Rect(x["bbox"]).intersects(inner)
                       and inner.contains(pymupdf.Point((x["bbox"][0] + x["bbox"][2]) / 2, (x["bbox"][1] + x["bbox"][3]) / 2))]
                boxes.append({"no": len(boxes) + 1, "bbox": [round(v, 1) for v in inner],
                              "segments": [{"id": x["id"], "text": plain(x["text"])[:40],
                                            "translated": (plain(trm[x["id"]])[:40] if x["id"] in trm else None)} for x in ins][:4]})
                if len(boxes) >= 80:
                    break
        if boxes and len(docs) == 2:  # 번역 쪽 그림에 칸 번호를 빨갛게(미리보기 그림에만)
            tp = docs[1][1]
            for bx in boxes:
                try:
                    tp.insert_text((bx["bbox"][0] - 0.5, bx["bbox"][1] - 1.6), str(bx["no"]), fontsize=3.6, color=(0.85, 0, 0), overlay=True)
                except Exception:  # noqa: BLE001
                    pass
    for c in clips:
        c = c & base
        stack = len(docs) == 2 and c.width > 1.3 * c.height  # 가로로 긴 그림은 위(원문)·아래(번역)로 — 나란히 두면 작은 글자가 안 보인다
        per = PREVIEW_W / (1 if stack else len(docs))
        zoom = min(per / max(c.width, 1), 3.0)
        if c == base:
            zoom = min(zoom, 1.4)
        ims = [d.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=c, alpha=False) for _, d in docs]
        if len(ims) == 2:
            gap = 12
            if stack:
                w, h = max(ims[0].width, ims[1].width), ims[0].height + gap + ims[1].height
            else:
                w, h = ims[0].width + gap + ims[1].width, max(ims[0].height, ims[1].height)
            canvas = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, w, h), False)
            canvas.clear_with(150)
            ims[0].set_origin(0, 0)
            ims[1].set_origin(*((0, ims[0].height + gap) if stack else (ims[0].width + gap, 0)))
            canvas.copy(ims[0], ims[0].irect)
            canvas.copy(ims[1], ims[1].irect)
            pix = canvas
        else:
            pix = ims[0]
        jpg = pix.tobytes("jpeg", jpg_quality=72)
        content.append({"type": "image", "data": base64.b64encode(jpg).decode(), "mimeType": "image/jpeg"})
        notes.append(f"[{round(c.x0)},{round(c.y0)},{round(c.x1)},{round(c.y1)}]pt {pix.width}x{pix.height}"
                     + (" 위 원문·아래 번역" if stack else ""))
    label = " · ".join(n for n, _ in docs)
    content.append({"type": "text", "text": json.dumps({
        "page": pg, "view": label, "images": notes,
        "boxes": boxes or None,
        "boxes_note": ("그림 속 네모 칸(번역 쪽 그림에 빨간 번호). segments가 빈 칸은 글자 인식이 놓친 글 — 원문 그림에서 읽어 doc_patch(page, bbox=그 칸의 bbox, text=번역문)로 넣는다. "
                       "덩어리가 있어도 번역 쪽에 원문 조각이 남았으면 doc_patch로 칸 전체를 덧쓴다") if boxes else None,
        "look_for": "번역 쪽에 남은 원문 글자(그림 속 포함), 글 겹침·칸 넘침, 지워진 선·체크 표시·도형·축 눈금, 원문에 없는 기호",
        "fix": "덩어리 번역문은 doc_put(같은 id)으로 고친다. 글자 인식이 놓쳐 덩어리가 없는 그림 속 원문은 doc_patch(page, bbox=그 글이 든 칸 안쪽, text=번역문)로 덧쓴다 — 칸 안을 바탕색으로 지우고 쓴다. 고친 뒤 doc_build → 다시 doc_preview",
        "coords": "그림의 pt 좌표: 이미지 왼쪽 위가 images의 [x0,y0], 화소→pt는 (x1-x0)/그림 폭(나란히면 반 폭)"},
        ensure_ascii=False)})
    if not m.get("final"):
        _touch(doc_id, m)
    return {"_content": content}


def _ranges(ps):
    out, i = [], 0
    ps = sorted(ps)
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[j] + 1:
            j += 1
        out.append(str(ps[i]) if i == j else f"{ps[i]}-{ps[j]}")
        i = j + 1
    return ",".join(out)


def _store_out(doc_id, f, fname, out):
    key = f"out:{doc_id}:{f}"
    store.put_bytes(key, out)
    return _file_row(key, f, fname, len(out))


def _file_row(key, f, fname, size):
    urls = [sign({"m": "get", "k": key, "n": fname, "p": i}) for i in range(-(-size // PART))]
    return {"format": f, "filename": fname, "bytes": size, "url": urls[0] if len(urls) == 1 else None,
            "part_urls": urls if len(urls) > 1 else None,
            "how": (f'curl -sS -o "{fname}" "{urls[0]}"' if len(urls) == 1 else
                    " && ".join(f'curl -sS "{u}" >> "{fname}"' for u in urls))}


def _finish(doc_id, m, files, report, a):
    """만든 파일을 문서 정보에 적고, keep_hours면 결과만 남기고 원본·덩어리·번역문을 지운다(1.5.0 — 클라우드 번역)."""
    m["files"] = [{"format": x["format"], "filename": x["filename"], "bytes": x["bytes"]} for x in files]
    store.incr(f"use:{_month()}:builds")
    kh = a.get("keep_hours")
    if not kh:
        _touch(doc_id, m)
        for x in files:
            store.touch_bytes(f"out:{doc_id}:{x['format']}")
        return {"files": files, "check": report, "link_expires_min": 60}
    hours = max(1, min(KEEP_MAX_H, int(kh)))
    used = store.db_bytes()
    if used > KEEP_SOFT:  # 보관소가 많이 찼으면 기본 시간만 둔다
        hours = max(1, TTL // 3600)
        report["keep_note"] = f"보관소가 {used // 1_000_000}MB 차 있어 결과를 {hours}시간만 남깁니다"
    ttl = hours * 3600
    for x in files:
        store.touch_bytes(f"out:{doc_id}:{x['format']}", ttl)
    for k in ("src", "seg"):
        store.del_bytes(f"{k}:{doc_id}")
    _drop_staged(doc_id, m)
    store.delete(f"tr:{doc_id}")
    m["final"] = True
    m["keep_until"] = int(time.time()) + ttl
    store.put_json(f"doc:{doc_id}:meta", m, ttl)
    if m.get("uid"):
        store.touch(f"up:{m['uid']}:doc", ttl)
    return {"files": files, "check": report, "link_expires_min": 60, "kept_hours": hours,
            "kept_until_kst": time.strftime("%Y-%m-%d %H:%M", time.gmtime(m["keep_until"] + 9 * 3600)),
            "note": "결과 파일만 남겼습니다 — 받기 주소가 만료되면 doc_files(doc_id)로 새로 받습니다. 원본·번역문은 지웠습니다"}


def _drop_staged(doc_id, m):
    for a0, _ in m.get("stg") or []:
        store.del_bytes(f"stg:{doc_id}:pdf:{a0:05d}")
        store.del_bytes(f"stg:{doc_id}:lay:{a0:05d}")
    m["stg"] = []


def _merge(doc_id, m, segs, tr, fmts, stem, lang, a):
    """stage로 쌓아 둔 쪽 묶음을 한 파일로(1.5.0 — 50쪽씩 나눠 만든 긴 PDF). PDF는 이어 붙이고, Word·PPT는 쌓아 둔 쪽 배치로 다시 엮는다."""
    import pymupdf
    from tl import officex
    parts = sorted(m.get("stg") or [])
    if not parts:
        raise ValueError("쌓아 둔 쪽 묶음이 없습니다 — doc_build(pages, stage=true)로 먼저 만드세요")
    covered = sorted({p for a0, b0 in parts for p in range(a0, b0 + 1)})
    # 쪽마다 어느 묶음의 몇 번째 쪽을 쓸지: 묶음 범위가 겹치면(예: 1-50 뒤에 41-50을 고쳐 다시 쌓음) 나중에 쌓은 묶음을 쓴다(1.5.3).
    # 그 전에는 묶음을 그대로 이어 붙여 65쪽 문서가 75쪽으로 나왔다.
    sq = m.get("stg_seq") or {}
    pick = {}
    for a0, b0 in sorted(parts, key=lambda x: (sq.get(str(x[0]), 0), x[0])):
        for p in range(a0, b0 + 1):
            pick[p] = (a0, p - a0)
    runs = []  # [묶음 시작쪽, 묶음 안 첫 위치, 끝 위치]
    for p in covered:
        a0, i = pick[p]
        if runs and runs[-1][0] == a0 and runs[-1][2] == i - 1:
            runs[-1][2] = i
        else:
            runs.append([a0, i, i])
    files, report, t0 = [], {}, time.time()
    pages = None
    for f in fmts:
        if f == "pdf":
            base = pymupdf.open()
            srcs = {}
            for a0, i0, i1 in runs:
                if a0 not in srcs:
                    b = store.get_bytes(f"stg:{doc_id}:pdf:{a0:05d}")
                    if b is None:
                        raise ValueError(f"{a0}쪽부터의 PDF 묶음이 없습니다 — stage를 formats에 pdf를 넣어 다시 만드세요")
                    srcs[a0] = pymupdf.open(stream=b, filetype="pdf")
                base.insert_pdf(srcs[a0], from_page=i0, to_page=i1)
            out = base.tobytes(garbage=3, deflate=True)
        elif f in ("docx", "pptx"):
            if pages is None:
                pages, lays = [], {}
                for a0, i0, i1 in runs:
                    if a0 not in lays:
                        b = store.get_bytes(f"stg:{doc_id}:lay:{a0:05d}")
                        if b is None:
                            raise ValueError(f"{a0}쪽부터의 Word·PPT 묶음이 없습니다 — stage를 formats에 docx·pptx를 넣어 다시 만드세요")
                        lays[a0] = officex.load_pages(b)
                    pages += lays[a0][i0:i1 + 1]
            out = (officex.to_docx if f == "docx" else officex.to_pptx)(None, None, None, lang, pages=pages)
        else:
            raise ValueError("merge는 PDF 원본의 pdf·docx·pptx만 합칩니다")
        files.append(_store_out(doc_id, f, f"{stem}.{f}", out))
    want = [s for s in segs if s["translate"] and s["kind"] != "header_footer"]
    missing = [s["id"] for s in want if s["id"] not in tr]
    report.update({"merged_pages": len(covered), "pages_total": m["pages"],
                   "pages_missing": [p for p in range(1, (m["pages"] or 0) + 1) if p not in set(covered)][:50],
                   "missing_translation": len(missing), "missing_ids": missing[:30], "seconds": round(time.time() - t0, 1)})
    _drop_staged(doc_id, m)
    return _finish(doc_id, m, files, report, a)


def t_combine(a):
    """1.8.0: 여러 문서의 결과 파일을 한 파일로(PDF·Word·PPT·엑셀)."""
    from tl import combine
    fmt = str(a.get("format") or "pdf").lower()
    plist = a.get("parts") or []
    if isinstance(plist, str):
        plist = json.loads(plist)
    if not plist:
        raise ValueError("parts에 합칠 문서를 넣으세요")
    if len(plist) > 30:
        raise ValueError("한 번에 30개 문서까지 합칩니다")
    parts, total = [], 0
    for p in plist:
        did = str(p.get("doc_id") or "")
        m = _meta(did, work=False)
        kind = m.get("kind")
        if kind == "combined":
            kind = m.get("of", fmt)
        if kind != "pdf" and OUT_FMT.get(kind, kind) != fmt and kind != fmt:
            raise ValueError(f"{m.get('name')}: {kind} 원본은 {fmt}로 합칠 수 없습니다 — PDF 원본만 pdf·docx·pptx로, 그 밖에는 같은 형식끼리 합칩니다")
        if kind == "pdf" and fmt == "xlsx":
            raise ValueError(f"{m.get('name')}: PDF 원본은 엑셀로 만들지 않습니다 — pdf·docx·pptx로 합치세요")
        want = None
        if p.get("pages") and kind in ("pdf", "pptx"):
            n = m.get("pages") or 10_000
            want = _pages_sel(str(p["pages"]), n)
            if not want:
                raise ValueError(f"{m.get('name')}: pages '{p['pages']}'에 맞는 쪽이 없습니다")
        elif p.get("pages") and kind not in ("pdf", "pptx"):
            raise ValueError(f"{m.get('name')}: 쪽은 PDF 원본(원문 쪽)과 PPT 원본(슬라이드)에서만 고릅니다")
        key = f"out:{did}:{fmt}"
        data = store.get_bytes(key)
        bmap = (m.get("built_map") or {}).get(fmt)
        if kind == "pdf" and fmt == "pdf" and not bmap:
            bmap = m.get("built_pages")
        need = data is None or (kind == "pdf" and want and bmap and not set(want) <= set(bmap))
        if need:
            if m.get("final"):
                have = [x["format"] for x in m.get("files") or []]
                raise ValueError(f"{m.get('name')}: 결과만 남긴 문서(keep_hours)라 {fmt} 파일을 새로 만들 수 없습니다"
                                 f"(남은 형식: {', '.join(have) or '없음'}" + (f", 남은 쪽: {_ranges(bmap)}" if bmap else "") +
                                 ") — 남은 형식으로 합치거나 원본으로 doc_open부터 다시 하세요")
            b = {"doc_id": did, "formats": [fmt]}
            if kind == "pdf" and want:
                b["pages"] = _ranges(want)
            t_build(b)
            m = _meta(did, work=False)
            data = store.get_bytes(key)
            bmap = (m.get("built_map") or {}).get(fmt)
            if data is None:
                raise ValueError(f"{m.get('name')}: {fmt} 파일을 만들지 못했습니다")
        sel = None
        if want:
            if kind == "pdf":
                pos = {op: i + 1 for i, op in enumerate(bmap or [])}
                miss = [x for x in want if x not in pos]
                if miss:
                    raise ValueError(f"{m.get('name')}: 결과 파일에 없는 원문 쪽 {miss[:5]}")
                sel = [pos[x] for x in want]
            else:
                sel = want
        name = next((x["filename"] for x in m.get("files") or [] if x["format"] == fmt), m.get("name") or did)
        parts.append({"data": data, "name": name, "pages": sel, "sheets": p.get("sheets"),
                      "pdf_pages": kind == "pdf"})
        total += len(data)
        if total > MAX_FILE:
            raise ValueError("합칠 파일이 너무 큽니다(60MB 초과) — 나눠서 합치세요")
    out, rep = combine.combine(parts, fmt)
    cid = "c" + secrets.token_hex(8)
    stem = (a.get("filename") or "합본").strip() or "합본"
    stem = re.sub(r"\.(pdf|docx|pptx|xlsx)$", "", stem, flags=re.I)
    row = _store_out(cid, fmt, f"{stem}.{fmt}", out)
    kh = a.get("keep_hours")
    ttl = TTL
    if kh:
        hours = max(1, min(KEEP_MAX_H, int(kh)))
        if store.db_bytes() > KEEP_SOFT:
            rep["keep_note"] = "보관소가 많이 차 있어 기본 시간만 남깁니다"
        else:
            ttl = hours * 3600
    store.touch_bytes(f"out:{cid}:{fmt}", ttl)
    cm = {"kind": "combined", "of": fmt, "name": f"{stem}.{fmt}", "final": True, "pages": rep.get("pages"),
          "files": [{"format": fmt, "filename": row["filename"], "bytes": row["bytes"]}],
          "keep_until": int(time.time()) + ttl, "from": [str(p.get("doc_id")) for p in plist]}
    store.put_json(f"doc:{cid}:meta", cm, ttl)
    store.incr(f"use:{_month()}:combines")
    return {"doc_id": cid, "files": [row], "check": rep, "link_expires_min": 60,
            "kept_until_kst": time.strftime("%Y-%m-%d %H:%M", time.gmtime(cm["keep_until"] + 9 * 3600))}


def t_files(a):
    doc_id = a["doc_id"]
    m = _meta(doc_id, work=False)
    rows = []
    for x in m.get("files") or []:
        key = f"out:{doc_id}:{x['format']}"
        if store.get_json(f"{key}:n") is None:
            continue
        rows.append(_file_row(key, x["format"], x["filename"], x["bytes"]))
    if not rows:
        raise ValueError("받을 결과 파일이 없습니다 — 보관 기간이 지났거나 아직 doc_build를 하지 않았습니다")
    out = {"doc_id": doc_id, "files": rows, "link_expires_min": 60}
    if m.get("keep_until"):
        out["kept_until_kst"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime(m["keep_until"] + 9 * 3600))
    return out


def t_link(a):
    """1.7.25: 올려 둔 원본을 읽을 서명 주소 — 웹 읽기 도구(fetch_page)가 글·쪽 그림으로 읽는다(업무 에이전트 클라우드 실행의 첨부 읽기)."""
    uid = str(a.get("upload_id") or "")
    up = store.get_json(f"up:{uid}:meta")
    if not up:
        raise ValueError(f"올린 파일을 찾지 못했습니다 — 보관 시간({max(1, TTL // 3600)}시간)이 지나 지워졌거나 upload_id가 틀립니다. 파일을 다시 올리세요")
    name = (a.get("filename") or up.get("name") or "document").replace("\n", " ").strip() or "document"
    n = 0
    for i in range(64):
        if store.get_json(f"up:{uid}:p{i}:n") is None:
            break
        n += 1
    if n:
        body = {"m": "getup", "u": uid, "n": name, "c": n}
    else:  # doc_open이 이미 가져간 파일은 그 문서의 원본에서
        prev = store.get_json(f"up:{uid}:doc") or {}
        src = store.get_bytes(f"src:{prev.get('doc_id')}") if prev.get("doc_id") else None
        if src is None:
            raise ValueError("올린 내용이 없습니다 — 올리기가 끝났는지 확인하거나 파일을 다시 올리세요")
        n = max(1, -(-len(src) // PART))
        body = {"m": "get", "k": f"src:{prev['doc_id']}", "n": name, "c": n}
    left = max(60, TTL - (int(time.time()) - int(up.get("t") or time.time())))
    url = sign(body, ttl=left)
    return {"upload_id": uid, "filename": name, "url": url, "parts": n, "expires_min": left // 60,
            "next": "fetch_page(url)로 본문·표를 글로 읽고, PDF의 표·그림·스캔 쪽은 fetch_page(url, pdf_pages=[쪽 번호])로 쪽 그림을 받아 확인"
                    + ("(조각이 여럿인 파일은 fetch_page가 &part=1… 을 알아서 이어 받는다)" if n > 1 else "")}


def _upload_part_from_doc(uid: str, p: int):
    """doc_open이 가져간 올린 파일의 p번째 조각 — 원본이 바뀌지 않았을 때(그림→PDF 변환이 아닐 때)만."""
    prev = store.get_json(f"up:{uid}:doc") or {}
    sizes = store.get_json(f"up:{uid}:sizes")
    if not prev.get("doc_id") or not isinstance(sizes, list) or not (0 <= p < len(sizes)):
        return None
    src = store.get_bytes(f"src:{prev['doc_id']}")
    if src is None or len(src) != sum(sizes):
        return None
    start = sum(sizes[:p])
    return src[start:start + sizes[p]]


def t_close(a):
    doc_id = a["doc_id"]
    m = store.get_json(f"doc:{doc_id}:meta") or {}
    for k in ("src", "seg"):
        store.del_bytes(f"{k}:{doc_id}")
    for f in ("pdf", "docx", "pptx", "xlsx", "hwpx", "eml", "html"):
        store.del_bytes(f"out:{doc_id}:{f}")
    _drop_staged(doc_id, m)
    store.delete(f"doc:{doc_id}:meta", f"tr:{doc_id}")
    if m.get("uid"):
        store.delete(f"up:{m['uid']}:doc")
    return {"deleted": bool(m)}


HANDLERS = {"doc_upload": t_upload, "doc_open": t_open, "doc_segments": t_segments, "doc_put": t_put,
            "doc_build": t_build, "doc_files": t_files, "doc_close": t_close, "doc_preview": t_preview, "doc_patch": t_patch, "doc_link": t_link, "doc_combine": t_combine}


def call_tool(name: str, a: dict) -> dict:
    h = HANDLERS.get(name)
    if not h:
        return {"content": [_text(f"알 수 없는 도구: {name}")], "isError": True}
    res = h(a)
    if isinstance(res, dict) and "_content" in res:  # 그림을 돌려주는 도구(doc_preview)
        return {"content": res["_content"]}
    res = {k: v for k, v in res.items() if v is not None}
    return {"content": [_text(res)]}


def handle_rpc(msg: dict):
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        req = params.get("protocolVersion")
        ver = req if req in SUPPORTED else SUPPORTED[0]
        return {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}},
                                                         "serverInfo": SERVER, "instructions": INSTRUCTIONS}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            return {"jsonrpc": "2.0", "id": mid, "result": call_tool(name, args)}
        except ValueError as e:
            return {"jsonrpc": "2.0", "id": mid, "result": {"content": [_text(str(e))], "isError": True}}
        except Exception as e:  # noqa: BLE001
            print("[error]", traceback.format_exc(), flush=True)
            return {"jsonrpc": "2.0", "id": mid, "result": {"content": [_text(f"처리 오류: {type(e).__name__}: {e}")], "isError": True}}
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _label(k):
    if not k:
        return "none"
    parts = k.split("_")
    return parts[1] if len(parts) >= 3 else "unknown"


async def _read(receive, limit=PART + 600_000) -> bytes:
    body = b""
    while True:
        m = await receive()
        body += m.get("body", b"")
        if len(body) > limit:
            raise ValueError("too large")
        if not m.get("more_body"):
            return body


async def _send(send, status, payload=None, headers=None):
    body = b"" if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    h = [(b"content-type", b"application/json; charset=utf-8"), (b"access-control-allow-origin", b"*")] + (headers or [])
    await send({"type": "http.response.start", "status": status, "headers": h})
    await send({"type": "http.response.body", "body": body})


CTYPE = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
         "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
         "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
         "hwpx": "application/hwp+zip", "eml": "message/rfc822", "html": "text/html; charset=utf-8",
         "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif", "webp": "image/webp",
         "zip": "application/zip",
         # 글 파일은 글자 집합을 적지 않는다 — 읽는 쪽(웹 읽기 서버)이 UTF-8·CP949를 가려 읽는다(한글 Excel이 만든 CSV는 CP949)
         "txt": "text/plain", "md": "text/plain", "csv": "text/plain", "tsv": "text/plain", "log": "text/plain", "json": "text/plain", "xml": "text/plain",
         "htm": "text/html"}


async def _signed(scope, receive, send, method, q):
    body, err = unsign((q.get("f") or [""])[0], (q.get("s") or [""])[0])
    if err:
        await _send(send, 403, {"error": err})
        return
    if body.get("m") == "put" and method in ("PUT", "POST"):
        part = int((q.get("part") or ["0"])[0])
        if not 0 <= part < 64:
            await _send(send, 400, {"error": "part는 0~63"})
            return
        try:
            raw = await _read(receive)
        except ValueError:
            await _send(send, 413, {"error": f"한 번에 {PART:,}바이트까지 — split -b {PART}로 나눠 &part=N으로 올리세요"})
            return
        store.put_bytes(f"up:{body['u']}:p{part}", raw)
        await _send(send, 200, {"ok": True, "part": part, "bytes": len(raw)})
        return
    if body.get("m") in ("get", "getup") and method == "GET":
        # 1.7.25: 조각 수(c)가 적힌 주소는 &part=N으로 조각을 고른다(응답 머리 x-parts = 조각 수). getup = 올려 둔 원본(doc_link)
        try:
            p = int((q.get("part") or [body.get("p") or 0])[0])
        except (TypeError, ValueError):
            p = 0
        if body["m"] == "getup":
            chunk = store.get_bytes(f"up:{body['u']}:p{p}") if 0 <= p < 64 else None
            if chunk is None:  # 1.8.8: doc_link 뒤에 doc_open이 조각을 가져갔으면 그 문서의 원본에서 같은 조각을 준다
                chunk = _upload_part_from_doc(body["u"], p)
            if chunk is None:
                await _send(send, 404, {"error": "올린 파일이 지워졌습니다(보관 시간이 지났거나 번역 문서로 열림) — doc_link를 다시 부르거나 파일을 다시 올리세요"})
                return
        else:
            data = store.get_bytes(body["k"])
            if data is None:
                await _send(send, 404, {"error": "파일이 만료됐습니다 — doc_build를 다시 부르세요"})
                return
            chunk = data[p * PART:(p + 1) * PART]
        ext = body["n"].rsplit(".", 1)[-1].lower()
        disp = f"attachment; filename=\"file.{ext}\"; filename*=UTF-8''{quote(body['n'])}"
        hs = [(b"content-type", CTYPE.get(ext, "application/octet-stream").encode()),
              (b"content-disposition", disp.encode()), (b"cache-control", b"private, no-store")]
        if body.get("c"):
            hs.append((b"x-parts", str(int(body["c"])).encode()))
        await send({"type": "http.response.start", "status": 200, "headers": hs})
        await send({"type": "http.response.body", "body": chunk})
        return
    await _send(send, 405, {"error": "이 주소에 맞지 않는 요청입니다"})


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            m = await receive()
            if m["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif m["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    if scope["type"] != "http":
        return
    method = scope.get("method", "GET")
    headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
    if headers.get("host") and not headers["host"].startswith(("localhost", "127.")):
        _HOST["v"] = headers["host"]
    q = parse_qs(scope.get("query_string", b"").decode())
    if "f" in q and "s" in q:
        await _signed(scope, receive, send, method, q)
        return
    if method == "OPTIONS":
        await _send(send, 204, None, [(b"access-control-allow-methods", b"POST, GET, PUT, OPTIONS"),
                                      (b"access-control-allow-headers", b"content-type, accept, mcp-protocol-version, mcp-session-id")])
        return
    gk = (q.get("k") or [None])[0]
    allowed = not GATE_KEYS or (gk in GATE_KEYS)
    print(f"[gate] mode={GATE_MODE} caller={_label(gk)} allowed={allowed}", flush=True)
    rc = re.sub(r"[^A-Za-z0-9._@-]", "", headers.get("x-relay-caller", ""))[:48]
    CALLER.set(rc if (_label(gk) == "relay" and rc) else _label(gk))
    if not allowed and GATE_MODE == "enforce":
        await _send(send, 401, {"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "unauthorized"}})
        return
    if method == "GET":
        await _send(send, 405, {"jsonrpc": "2.0", "id": None, "error": {"code": -32000, "message": "Method not allowed — POST로 JSON-RPC를 보내세요"}},
                    [(b"allow", b"POST, OPTIONS")])
        return
    pv = headers.get("mcp-protocol-version")
    if pv and pv not in SUPPORTED:
        await _send(send, 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": f"Bad Request: Unsupported protocol version (supported versions: {', '.join(SUPPORTED)})"}})
        return
    try:
        raw = await _read(receive, limit=6_000_000)
    except ValueError:
        await _send(send, 413, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "요청이 너무 큽니다 — 파일은 doc_upload로 올리세요"}})
        return
    try:
        msg = json.loads(raw or b"null")
    except json.JSONDecodeError:
        await _send(send, 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
        return
    msgs = msg if isinstance(msg, list) else [msg]
    if not msgs or not all(isinstance(m, dict) for m in msgs):
        await _send(send, 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}})
        return
    out = [handle_rpc(m) for m in msgs if "id" in m and m.get("method")]
    try:
        imgcount.record(_label(gk), msgs, out)
    except Exception as e:  # noqa: BLE001
        print(f"[img] 집계 오류: {e}", flush=True)
    if not out:
        await _send(send, 202, None)
        return
    await _send(send, 200, out if isinstance(msg, list) else out[0])
