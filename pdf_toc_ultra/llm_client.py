from __future__ import annotations

import base64
import json
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

_TRACE_WRITE_LOCK = threading.Lock()
_GLOBAL_API_SEMAPHORE = threading.BoundedSemaphore(32)
_HTTP_SESSION = requests.Session()
_HTTP_ADAPTER = HTTPAdapter(pool_connections=36, pool_maxsize=36)
_HTTP_SESSION.mount("https://", _HTTP_ADAPTER)
_HTTP_SESSION.mount("http://", _HTTP_ADAPTER)

PAGE_BLOCK_START = "<PAGE_CHECK_START>"
PAGE_BLOCK_END = "<PAGE_CHECK_END>"
TOC_BLOCK_START = "<TOC_CONTENT_START>"
TOC_BLOCK_END = "<TOC_CONTENT_END>"
TOC_START_BLOCK_START = "<TOC_START_PAGE>"
TOC_START_BLOCK_END = "</TOC_START_PAGE>"
TOC_PAGE_LINE_RE = re.compile(
    r"(?:\(\s*[0-9零〇一二两三四五六七八九十百千]{1,10}\s*\)"
    r"|\[\s*[0-9零〇一二两三四五六七八九十百千]{1,10}\s*\]"
    r"|（\s*[0-9零〇一二两三四五六七八九十百千]{1,10}\s*）"
    r"|【\s*[0-9零〇一二两三四五六七八九十百千]{1,10}\s*】"
    r"|[0-9零〇一二两三四五六七八九十百千]{1,10}\??)\s*$"
)

DEFAULT_PAGE_NO_PROMPT = f"""你将收到3张来自同一PDF末尾附近页面的图片，分别对应倒数第5页、倒数第8页、倒数第11页。
请识别每张图中的印刷页码，并严格按以下格式输出：
{PAGE_BLOCK_START}
P5=<数字或UNKNOWN>
P8=<数字或UNKNOWN>
P11=<数字或UNKNOWN>
{PAGE_BLOCK_END}
不要输出其它内容。"""

DEFAULT_MID_PAGE_ANCHOR_PROMPT = f"""你将收到同一PDF的3张页面图片，分别是某个物理页M的前3页、M页、后3页。
请识别每张图中的正文印刷页码，并严格按以下格式输出：
{PAGE_BLOCK_START}
M-3=<数字或UNKNOWN>
M=<数字或UNKNOWN>
M+3=<数字或UNKNOWN>
{PAGE_BLOCK_END}

要求：
1) 只识别正文印刷页码，不要把章节号、公式编号、图表编号、脚注编号、年份、页内引用编号当作页码。
2) 页码通常位于页眉、页脚或页面外侧边缘。
3) 如果看不清或无法确定，输出 UNKNOWN，不要猜。
4) 不要输出其它内容。"""

DEFAULT_TOC_START_PROMPT = """你将收到同一 PDF 正文之前的若干张候选页图片。每张图片顶部均印有红底白字标识“PHYSICAL_PAGE = <整数>”，标明该页真实的 PDF 物理页码。
请结合所有候选页整体判断，选出真正的【详细目录】首页物理页码。

判断原则：
1) 目录首页必须出现首个正式目录结构条目，例如“第一章”、“第1章”、“第一篇”、“第一部”、“第一卷”、“绪论”、“Chapter 1”或“Part I”等。
2) 只有“目录”、“总目录”、“CONTENTS”或“TABLE OF CONTENTS”大标题、却没有任何正式结构条目的目录扉页，不得判为目录首页。
3) 【重要：区分简目与详细目录】不少教材前面先有 1～2 页“简目（Brief Contents，仅列篇/章标题，无小节）”，紧接着才是多页“详细目录（Contents，包含 1.1 / 1.1.1 或具体小节条目）”。如果候选页中同时出现简目与详细目录，必须选择【详细目录】的首页物理页码，不得选择简目页！
4) “第二章”、“第2章”、“Chapter 2”等后续章节只能证明该页是目录续页，不能作为目录首页。
5) 不要把版权页、序言正文、前言正文、编委会、凡例、章节正文或索引误判为目录首页。
6) 如果仍有多个候选页均像详细目录起点，选择包含多级小节结构且物理页码最小的一页。
7) 【严禁填图片顺序号】必须读取所选图片顶部红底标签“PHYSICAL_PAGE = N”中的物理页码整数 N（且 N 必须在下方候选物理页码列表中），绝对不要输出“第几张图片”的序号！
8) 严格按以下格式输出，不要输出其他内容：
<TOC_START_PAGE>
<物理页码整数>
</TOC_START_PAGE>
""".strip()

DEFAULT_TOC_PROMPT = f"""你将收到按顺序排列的一组目录页图片。请输出清洗后的目录，每行格式为“标题 .... 页码”。
要求：
1) 仅输出目录行，不输出解释。
2) 保留层级缩进，缩进只用空格（每级2个空格）。
3) 去掉噪声和无关行。
4) 章节缺页码时可用其首个子章节页码补齐。
5) 严格包裹在以下标签中：
{TOC_BLOCK_START}
...
{TOC_BLOCK_END}
"""

DEFAULT_ENGLISH_TOC_PROMPT = f"""You will receive one or more table-of-contents page images from an English PDF, in page order.
Extract and clean the table of contents. Output one entry per line in this exact format:
Title .... page_number

Requirements:
1) Output only table-of-contents entries. Do not add explanations.
2) Preserve the original English titles, capitalization, numbering, punctuation, and words. Do not translate or paraphrase.
3) Preserve hierarchy using spaces only: 2 spaces per level.
4) Keep structural entries such as Part, Chapter, Appendix, Bibliography, References, Index, Preface, Foreword, and Introduction when they appear in the TOC.
5) Remove noise, headers, footers, running titles, copyright lines, page artifacts, and unrelated text.
6) If a parent heading has no printed page number, fill it with the page number of its first child entry when reasonable.
7) Do not merge separate entries, and do not invent missing entries.
8) Wrap the result strictly in these tags:
{TOC_BLOCK_START}
...
{TOC_BLOCK_END}
"""


def image_to_data_url(path: Path, *, jpeg_quality: int = 85, max_side: int = 1680) -> str:
    """Encode image as high-quality JPEG data URL (capped at max_side px) with PNG fallback."""
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg") and max_side <= 0:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{data}"
    if suffix in (".png", ".jpg", ".jpeg"):
        try:
            try:
                import pymupdf as fitz
            except ImportError:
                import fitz  # type: ignore[no-redef]
            pix = fitz.Pixmap(str(path))
            if pix.n > 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            longest = max(pix.width, pix.height)
            if max_side > 0 and longest > max_side:
                from io import BytesIO
                from PIL import Image

                scale = max_side / float(longest)
                new_w = max(1, int(round(pix.width * scale)))
                new_h = max(1, int(round(pix.height * scale)))
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
                data = base64.b64encode(buf.getvalue()).decode("ascii")
                return f"data:image/jpeg;base64,{data}"
            if suffix in (".jpg", ".jpeg"):
                data = base64.b64encode(path.read_bytes()).decode("ascii")
                return f"data:image/jpeg;base64,{data}"
            jpg_bytes = pix.tobytes("jpeg", jpg_quality=jpeg_quality)
            if jpg_bytes and len(jpg_bytes) < path.stat().st_size:
                data = base64.b64encode(jpg_bytes).decode("ascii")
                return f"data:image/jpeg;base64,{data}"
        except Exception:
            pass
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64,{data}"


def chat_with_images(
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    image_paths: list[Path],
    timeout_sec: int = 900,
    enable_thinking: bool | None = None,
    use_global_semaphore: bool = True,
) -> str:
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for p in image_paths:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(p)}})
    payload = {"model": model, "temperature": 0.0, "messages": [{"role": "user", "content": content}]}
    if enable_thinking is not None:
        base_lower = api_base.lower()
        if "deepseek" in base_lower:
            payload["thinking"] = {"type": "enabled" if enable_thinking else "disabled"}
        elif "dashscope" in base_lower:
            payload["enable_thinking"] = enable_thinking
    if use_global_semaphore:
        with _GLOBAL_API_SEMAPHORE:
            resp = _HTTP_SESSION.post(url, headers=headers, data=json.dumps(payload), timeout=(60, timeout_sec))
    else:
        resp = _HTTP_SESSION.post(url, headers=headers, data=json.dumps(payload), timeout=(60, timeout_sec))
    if resp.status_code >= 400:
        raise RuntimeError(f"LLM request failed: {resp.status_code} {resp.reason}; body={resp.text[:2000]}")
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def chat_extract_page_no(
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    image_paths: list[Path],
    timeout_sec: int = 180,
) -> str:
    return chat_with_images(
        api_base=api_base,
        api_key=api_key,
        model=model,
        prompt=prompt,
        image_paths=image_paths,
        timeout_sec=timeout_sec,
    )


def _parse_int_token(token: str) -> int | None:
    token = (token or "").strip()
    if not token or token.upper() == "UNKNOWN":
        return None
    if token.isdigit():
        n = int(token)
        if 1 <= n <= 20000:
            return n
    return None


def extract_page_map_from_reply(raw: str) -> dict[str, int | None]:
    text = raw or ""
    m = re.search(re.escape(PAGE_BLOCK_START) + r"\s*(.*?)\s*" + re.escape(PAGE_BLOCK_END), text, flags=re.S)
    block = m.group(1) if m else text
    out: dict[str, int | None] = {"P5": None, "P8": None, "P11": None}
    for key in ("P5", "P8", "P11"):
        km = re.search(rf"{key}\s*=\s*([^\r\n]+)", block, flags=re.I)
        out[key] = _parse_int_token(km.group(1).strip()) if km else None
    return out


def extract_mid_page_anchor_map(raw: str) -> dict[str, int | None]:
    text = raw or ""
    m = re.search(re.escape(PAGE_BLOCK_START) + r"\s*(.*?)\s*" + re.escape(PAGE_BLOCK_END), text, flags=re.S)
    block = m.group(1) if m else text
    out: dict[str, int | None] = {"M-3": None, "M": None, "M+3": None}
    for key in ("M-3", "M", "M+3"):
        km = re.search(rf"{re.escape(key)}\s*=\s*([^\r\n]+)", block, flags=re.I)
        if not km:
            continue
        token = km.group(1).strip()
        if token.upper() == "UNKNOWN":
            out[key] = None
        elif token.isdigit():
            value = int(token)
            out[key] = value if 1 <= value <= 20000 else None
    return out


def infer_mid_printed_page(page_map: dict[str, int | None]) -> int:
    left = page_map.get("M-3")
    mid = page_map.get("M")
    right = page_map.get("M+3")
    candidates: list[int] = []
    if left is not None and mid is not None and mid - left == 3:
        candidates.append(mid)
    if mid is not None and right is not None and right - mid == 3:
        candidates.append(mid)
    if left is not None and right is not None and right - left == 6:
        candidates.append(left + 3)
    if not candidates:
        if mid is not None:
            return mid
        if left is not None:
            return left + 3
        if right is not None:
            return right - 3
        raise RuntimeError(f"无法从大模型页码识别结果推断中间页页码：{page_map}")
    freq: dict[int, int] = {}
    for value in candidates:
        freq[value] = freq.get(value, 0) + 1
    return max(freq.items(), key=lambda kv: kv[1])[0]


def build_toc_start_prompt(candidate_physical_pages: list[int]) -> str:
    mapping = "\n".join(
        f"- 第 {index} 张图片 = 物理第 {physical_page} 页"
        for index, physical_page in enumerate(candidate_physical_pages, 1)
    )
    return f"{DEFAULT_TOC_START_PROMPT}\n\n候选图片与物理页码对应关系：\n{mapping}"


def extract_toc_start_page(raw: str, candidate_physical_pages: list[int]) -> int:
    text = raw or ""
    match = re.search(
        re.escape(TOC_START_BLOCK_START) + r"\s*(\d+)\s*" + re.escape(TOC_START_BLOCK_END),
        text,
        flags=re.I,
    )
    if not match:
        raise RuntimeError(f"大模型未按要求返回目录首页：{text[:1000]}")
    physical_page = int(match.group(1))
    if physical_page not in candidate_physical_pages:
        raise RuntimeError(
            f"大模型返回的目录首页 {physical_page} 不在候选页 {candidate_physical_pages} 中"
        )
    return physical_page


def append_llm_trace(
    trace_path: Path,
    stage: str,
    api_base: str,
    model: str,
    prompt: str,
    reply: str,
    image_paths: list[Path],
    event: str = "完成",
) -> None:
    lines = [
        f"## {stage}",
        "",
        f"- 时间: {datetime.now().isoformat(timespec='seconds')}",
        f"- 事件: {event}",
        f"- API地址: {api_base}",
        f"- 模型: {model}",
        f"- 图片数量: {len(image_paths)}",
        f"- 图片总字节数: {sum(p.stat().st_size for p in image_paths if p.exists())}",
        "- 图片:",
    ]
    lines.extend([f"  - {p}" for p in image_paths])
    lines.extend([
        "",
        "### 发送内容",
        "```text",
        (prompt or "").rstrip(),
        "```",
        "",
        "### 返回内容或异常",
        "```text",
        (reply or "").rstrip(),
        "```",
        "",
    ])
    with _TRACE_WRITE_LOCK:
        prefix = "# 大模型对话记录\n\n" if not trace_path.exists() else ""
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(prefix + "\n".join(lines) + "\n")


def extract_toc_block(raw: str) -> str:
    m = re.search(re.escape(TOC_BLOCK_START) + r"\s*(.*?)\s*" + re.escape(TOC_BLOCK_END), raw or "", flags=re.S)
    if m:
        return m.group(1).strip()
    lines = [ln.rstrip() for ln in (raw or "").splitlines() if ln.strip()]
    toc_lines = [ln for ln in lines if TOC_PAGE_LINE_RE.search(ln)]
    return "\n".join(toc_lines).strip()
