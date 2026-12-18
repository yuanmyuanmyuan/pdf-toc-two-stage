from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time

from PIL import Image


PAGE_BLOCK_START = "<TOC_PAGE>"
PAGE_BLOCK_END = "</TOC_PAGE>"
FINAL_BLOCK_START = "<TOC_CONTENT_START>"
FINAL_BLOCK_END = "</TOC_CONTENT_END>"
PATCH_BLOCK_START = "<TOC_PATCHES>"
PATCH_BLOCK_END = "</TOC_PATCHES>"

GROUP_TOC_PROMPT = f"""按图片顺序提取这些连续目录页，每行格式严格为“标题 | 页码”（用竖线“ | ”分隔标题与页码）。
严禁输出原书中的引导点线（如“……”或“....”），只保留标题、竖线和页码。
你的输出将由程序直接与前后连续页组的结果拼接成完整目录。
必须保持原始条目顺序，统一使用每级 2 个空格的层级缩进；去掉页眉、页脚和噪声。
如遇双栏排版目录页，务必从上到下先完整读完左栏全部条目，再读右栏，严禁左右栏交替混行。
必须识别并保留页面中的“第一章／第1章／第一篇／第1单元／Chapter 1／Part I”等正式章节或分篇条目（若分篇/单元本身无页码，可只输出标题）；若“第X章”与章标题上下分两行排版、共用同一页码，请合并为一行“第X章 标题 | 页码”。
不要添加图片序号、物理页码、分组标题、说明或 Markdown；严格保留原书目录的原始语种与文字（中文、英文、日文、法文、德文等），严禁翻译或改写标题；看不清处用 ?。
输入图片可能混有封面、扉页、版权页、空白页、插图、序言/前言正文等非目录页面；若当前图片不含目录条目，请在 <TOC_PAGE></TOC_PAGE> 中直接留空，严禁将书名、版权信息、序言正文或地图文字硬编成目录行。
同一组内跨行或跨图片断开的条目应合并为一行，重复条目只保留一次。
仅输出目录条目，并包裹在：
{PAGE_BLOCK_START}
...
{PAGE_BLOCK_END}
""".strip()

_LINE_PAGE_SPLIT_RE = re.compile(
    r"^(?P<title>.*?)(?:\s*\|\s*|\.{2,}|…+|·{2,}|\s+)"
    r"(?P<page>(?:\(\s*\d{1,5}\s*\)|\[\s*\d{1,5}\s*\]|（\s*\d{1,5}\s*）|【\s*\d{1,5}\s*】|\d{1,5})\??)\s*$"
)
_PART_HEADING_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*[篇部卷编单元]|(?:Part|Unit|Section)\s+(?:[IVXLCDM]+|\d+|One|Two|Three|Four|Five|Six)\b)",
    re.I,
)
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*章|Chapter\s+(?:[IVXLCDM]+|\d+)\b)",
    re.I,
)
_BARE_CHAPTER_BADGE_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*章|Chapter\s+(?:[IVXLCDM]+|\d+))$",
    re.I,
)
_SUB4_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+(?:\s|$)")
_SUB3_RE = re.compile(r"^\d+\.\d+\.\d+(?:\s|$)")
_SUB2_RE = re.compile(r"^\d+\.\d+(?:\s|$)")
_CHAPTER_TAIL_RE = re.compile(
    r"^(?:小结|关键术语|关键词语|本章小结|思考题|习题|复习题|练习题|Summary|Key\s+Terms|Exercises|Review\s+Questions)\b",
    re.I,
)
_CONTAINER_OR_SPECIAL_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*[篇部卷编单元章]|"
    r"(?:Part|Unit|Chapter|Appendix|Preface|Foreword|Introduction|Bibliography|References|Index)\b|"
    r"(?:附录|前言|序言|序|绪论|译者序|出版后记|译后记|参考文献|索引|重要词汇|专栏))",
    re.I,
)
_NEW_ENTRY_PREFIX_RE = re.compile(
    r"^(?:第\s*[0-9零〇一二两三四五六七八九十百千]+\s*[篇部卷编单元章节]|"
    r"\d+\.\d+|专栏|附录|小结|关键术语|关键词语|(?:Part|Unit|Chapter|Appendix)\b)",
    re.I,
)


def _leading_spaces(line: str) -> int:
    expanded = line.replace("\t", "  ").replace("\u3000", "  ")
    return len(expanded) - len(expanded.lstrip(" "))


def _normalize_single_toc_line(line: str) -> tuple[int, str, str | None]:
    indent = (_leading_spaces(line) // 2) * 2
    body = line.strip()
    if not body:
        return indent, "", None
    m = _LINE_PAGE_SPLIT_RE.match(body)
    if m:
        title = m.group("title").strip(" .-·…|")
        page = m.group("page").strip()
        if title:
            return indent, title, page
    title = body.strip(" .-·…|")
    return indent, title, None


def _format_toc_line(indent: int, title: str, page: str | None) -> str:
    prefix = " " * max(0, (indent // 2) * 2)
    if page is not None:
        return f"{prefix}{title} | {page}"
    return f"{prefix}{title}"


def pre_normalize_toc_groups(
    ordered_groups: list[tuple[int, int, str]],
) -> tuple[list[str], list[tuple[int, int, int, int]]]:
    """Deterministically strip leader dots, merge wrapped titles, and align cross-group indentation."""
    raw_items: list[tuple[int, int, str, str | None]] = []
    group_meta: list[tuple[int, int, int]] = []

    for group_idx, (first_page, last_page, text) in enumerate(ordered_groups):
        group_meta.append((first_page, last_page, group_idx))
        parsed: list[tuple[int, str, str | None]] = []
        for raw_line in (text or "").splitlines():
            if not raw_line.strip():
                continue
            indent, title, page = _normalize_single_toc_line(raw_line)
            if not title:
                continue
            if (
                parsed
                and _BARE_CHAPTER_BADGE_RE.match(parsed[-1][1])
                and page is not None
                and (parsed[-1][2] is None or parsed[-1][2] == page)
                and not _NEW_ENTRY_PREFIX_RE.match(title)
            ):
                prev_indent, prev_title, _ = parsed[-1]
                parsed[-1] = (prev_indent, f"{prev_title} {title}", page)
            elif (
                parsed
                and parsed[-1][2] is None
                and page is not None
                and not _CONTAINER_OR_SPECIAL_RE.match(parsed[-1][1])
                and not _NEW_ENTRY_PREFIX_RE.match(title)
            ):
                prev_indent, prev_title, _ = parsed[-1]
                joiner = "" if (re.search(r"[\u4e00-\u9fff]$", prev_title) and re.match(r"^[\u4e00-\u9fff]", title)) else " "
                parsed[-1] = (prev_indent, f"{prev_title}{joiner}{title}", page)
            else:
                parsed.append((indent, title, page))
        for indent, title, page in parsed:
            raw_items.append((group_idx, indent, title, page))

    lines: list[str] = []
    group_line_bounds: dict[int, list[int]] = {}
    last_group = -1
    group_delta = 0
    seen_part = False

    for group_idx, orig_indent, title, page in raw_items:
        if group_idx != last_group:
            last_group = group_idx
            group_delta = 0

        chapter_indent = 2 if seen_part else 0
        canonical: int | None = None
        if _PART_HEADING_RE.match(title):
            seen_part = True
            canonical = 0
        elif _CHAPTER_HEADING_RE.match(title):
            canonical = chapter_indent
        elif _SUB4_RE.match(title):
            canonical = chapter_indent + 6
        elif _SUB3_RE.match(title):
            canonical = chapter_indent + 4
        elif _SUB2_RE.match(title):
            canonical = chapter_indent + 2
        elif _CHAPTER_TAIL_RE.match(title):
            canonical = chapter_indent + 2

        if canonical is not None:
            group_delta = canonical - orig_indent
            final_indent = canonical
        else:
            final_indent = max(0, ((orig_indent + group_delta) // 2) * 2)

        lines.append(_format_toc_line(final_indent, title, page))
        line_no = len(lines)
        if group_idx not in group_line_bounds:
            group_line_bounds[group_idx] = [line_no, line_no]
        else:
            group_line_bounds[group_idx][1] = line_no

    group_spans: list[tuple[int, int, int, int]] = []
    for first_page, last_page, group_idx in group_meta:
        bounds = group_line_bounds.get(group_idx)
        if bounds:
            group_spans.append((first_page, last_page, bounds[0], bounds[1]))
    return lines, group_spans


def extract_page_block(raw: str) -> str:
    text = raw or ""
    start = text.find(PAGE_BLOCK_START)
    end = text.find(PAGE_BLOCK_END)
    if start >= 0 and end > start:
        return text[start + len(PAGE_BLOCK_START):end].strip()
    return text.strip()


def build_review_prompt(
    numbered_lines: list[str],
    group_spans: list[tuple[int, int, int, int]],
) -> str:
    width = max(3, len(str(len(numbered_lines))))
    sections: list[str] = []
    if group_spans:
        for first_page, last_page, start_no, end_no in group_spans:
            chunk = [
                f"{idx:0{width}d}: {numbered_lines[idx - 1]}"
                for idx in range(start_no, end_no + 1)
            ]
            sections.append(f"--- 物理页 {first_page}-{last_page} ---\n" + "\n".join(chunk))
    else:
        sections.append(
            "\n".join(f"{idx:0{width}d}: {line}" for idx, line in enumerate(numbered_lines, 1))
        )
    joined = "\n\n".join(sections)
    return f"""以下是按 PDF 物理页顺序拼接并初步对齐的完整目录候选（每行开头“行号: ”仅为定位编号，不属于目录内容）。
请检查是否存在明显错误：开头噪声、页眉页脚、重复条目、跨行/跨组断裂、双栏导致的小节乱序、或明显的层级缩进错误。

要求：
- 目录开头必须是可信的首个正式目录条目（如“前言/序/绪论/第一篇/第一章/第1章/Chapter 1”等），若其前面有书名、作者、版权、孤立数字等噪声必须删除；不得删除真实存在的前言/序言/绪论。
- 不得凭常识编造原文不存在的条目或页码，严格保留原书语种与文字（中/英/日/法/德等），不得翻译或改写标题。
- 严禁输出“……”或“....”引导点线，条目统一保持“标题 | 页码”格式（每级 2 个空格缩进）。

请按改动大小三选一输出（除标签外不要输出解释，务必写全所有闭合标签）：

【情况 1】目录已可直接写入书签，无需修改：
<TOC_STATUS>OK</TOC_STATUS>
<TOC_SUMMARY>用一两句话概括本书目录涉及的主要内容</TOC_SUMMARY>

【情况 2（优先推荐）】只需少量局部修改（删噪声、改单行、合并断行、调整缩进、移动乱序块），返回严格以 `[` 开头、`]` 结尾的 JSON 数组（所有行号均引用下方原始行号）：
<TOC_STATUS>PATCH</TOC_STATUS>
<TOC_SUMMARY>用一两句话概括本书目录涉及的主要内容</TOC_SUMMARY>
{PATCH_BLOCK_START}
[
  {{"op": "delete", "lines": [1, 2]}},
  {{"op": "replace", "line": 106, "text": "    修正后标题 | 124"}},
  {{"op": "reindent", "from": 200, "to": 210, "delta": 2}},
  {{"op": "move_block", "from": 365, "to": 370, "after_line": 357}}
]
{PATCH_BLOCK_END}
补丁操作说明（仅允许以下 4 种 op）：
- delete: 支持 "lines": [行号列表] 或 "from"/"to" 闭区间；
- replace: 用 "text" 替换指定 "line"（含缩进和“ | 页码”）；若需合并两行，请用 replace 改前一行并 delete 后一行；
- reindent: 将 "from"~"to" 闭区间各行缩进增减 "delta" 个空格，或直接设为 "indent" 个空格；
- move_block: 将 "from"~"to" 闭区间整体移动到 "after_line" 之后（0 表示移到开头）。

【情况 3（仅当超过 25% 行严重混乱、无法用补丁描述时使用）】：
<TOC_STATUS>FIXED</TOC_STATUS>
<TOC_SUMMARY>用一两句话概括本书目录涉及的主要内容</TOC_SUMMARY>
{FINAL_BLOCK_START}
修正后的完整目录，每行“标题 | 页码”，每级用 2 个空格缩进，不要输出行号和点线
{FINAL_BLOCK_END}

目录候选如下：
{joined}
""".strip()


def apply_toc_patches(lines: list[str], patches: list[dict[str, object]]) -> list[str]:
    """Apply 1-based original-line-indexed patches cleanly without index-shift hazards."""
    if not isinstance(patches, list):
        raise ValueError("TOC_PATCHES 必须是 JSON 数组")

    records: list[dict[str, object]] = [
        {"id": idx, "text": line, "deleted": False}
        for idx, line in enumerate(lines, 1)
    ]
    by_id: dict[int, dict[str, object]] = {int(rec["id"]): rec for rec in records}
    total = len(lines)

    def _valid_id(val: object) -> int:
        if type(val) is not int or not (1 <= val <= total):
            raise ValueError(f"补丁行号越界: {val!r} (有效范围 1..{total})")
        return val

    for patch in patches:
        if not isinstance(patch, dict):
            raise ValueError(f"补丁项不是对象: {patch!r}")
        op = str(patch.get("op") or "").strip().lower()
        if op == "delete":
            if "lines" in patch and isinstance(patch["lines"], list):
                for raw_id in patch["lines"]:
                    by_id[_valid_id(raw_id)]["deleted"] = True
            elif "from" in patch and "to" in patch:
                start = _valid_id(patch["from"])
                end = _valid_id(patch["to"])
                if start > end:
                    start, end = end, start
                for lid in range(start, end + 1):
                    by_id[lid]["deleted"] = True
            elif "line" in patch:
                by_id[_valid_id(patch["line"])]["deleted"] = True
            else:
                raise ValueError(f"delete 补丁缺少行号: {patch!r}")
        elif op == "replace":
            lid = _valid_id(patch.get("line"))
            text = patch.get("text")
            if not isinstance(text, str):
                raise ValueError(f"replace 补丁缺少有效 text: {patch!r}")
            if not text.strip():
                by_id[lid]["deleted"] = True
            else:
                indent, title, page = _normalize_single_toc_line(text)
                by_id[lid]["text"] = _format_toc_line(indent, title, page)
                by_id[lid]["deleted"] = False
        elif op == "merge_with_prev":
            lid = _valid_id(patch.get("line"))
            pos = next(i for i, rec in enumerate(records) if rec["id"] == lid)
            prev_rec = None
            for j in range(pos - 1, -1, -1):
                if not records[j]["deleted"]:
                    prev_rec = records[j]
                    break
            if prev_rec is None:
                raise ValueError(f"merge_with_prev 找不到前驱行: {lid}")
            p_indent, p_title, p_page = _normalize_single_toc_line(str(prev_rec["text"]))
            _c_indent, c_title, c_page = _normalize_single_toc_line(str(records[pos]["text"]))
            joiner = "" if (re.search(r"[\u4e00-\u9fff]$", p_title) and re.match(r"^[\u4e00-\u9fff]", c_title)) else " "
            merged_title = f"{p_title}{joiner}{c_title}".strip()
            prev_rec["text"] = _format_toc_line(p_indent, merged_title, c_page if c_page is not None else p_page)
            records[pos]["deleted"] = True
        elif op == "reindent":
            start = _valid_id(patch.get("from", patch.get("line")))
            end = _valid_id(patch.get("to", start))
            if start > end:
                start, end = end, start
            has_indent = "indent" in patch and type(patch["indent"]) is int
            has_delta = "delta" in patch and type(patch["delta"]) is int
            if not (has_indent or has_delta):
                raise ValueError(f"reindent 补丁缺少 delta 或 indent: {patch!r}")
            for lid in range(start, end + 1):
                rec = by_id[lid]
                cur_indent, title, page = _normalize_single_toc_line(str(rec["text"]))
                new_indent = int(patch["indent"]) if has_indent else (cur_indent + int(patch["delta"]))
                new_indent = max(0, (new_indent // 2) * 2)
                rec["text"] = _format_toc_line(new_indent, title, page)
        elif op == "move_block":
            start = _valid_id(patch.get("from"))
            end = _valid_id(patch.get("to"))
            if start > end:
                start, end = end, start
            after_raw = patch.get("after_line")
            if type(after_raw) is not int or not (0 <= after_raw <= total):
                raise ValueError(f"move_block after_line 越界: {after_raw!r}")
            if start <= after_raw <= end:
                raise ValueError(f"move_block 目标位置不能在移动块内部: {patch!r}")
            moving_ids = set(range(start, end + 1))
            moving = [rec for rec in records if int(rec["id"]) in moving_ids]
            remaining = [rec for rec in records if int(rec["id"]) not in moving_ids]
            if after_raw == 0:
                records = moving + remaining
            else:
                insert_at = next(i for i, rec in enumerate(remaining) if int(rec["id"]) == after_raw) + 1
                records = remaining[:insert_at] + moving + remaining[insert_at:]
        else:
            raise ValueError(f"未知的补丁操作: {op!r}")

    return [str(rec["text"]) for rec in records if not rec["deleted"]]


def extract_tag(raw: str, tag: str, *, allow_unclosed_before_next_tag: bool = False) -> str:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", raw or "", flags=re.S | re.I)
    if match:
        return match.group(1).strip()
    if allow_unclosed_before_next_tag:
        fallback = re.search(rf"<{tag}>\s*(.*?)\s*(?=<TOC_[A-Z_]+>)", raw or "", flags=re.S | re.I)
        if fallback:
            return fallback.group(1).strip()
    return ""


def extract_fallback_content(raw: str) -> tuple[str, bool]:
    """Read the fallback TOC and tolerate the observed duplicated closing tag."""
    content = extract_tag(raw, "TOC_CONTENT")
    if content:
        return content, False

    # Some model replies accidentally use </TOC_CONTENT> both to end the
    # summary and to start the directory. Recover only when a second, explicit
    # closing tag exists, so a truncated response is never accepted.
    malformed = re.search(
        r"</TOC_CONTENT>\s*(.*?)\s*</TOC_CONTENT>",
        raw or "",
        flags=re.S | re.I,
    )
    if malformed and malformed.group(1).strip():
        return malformed.group(1).strip(), True
    return "", False


def recognize_front_matter_toc(
    image_paths: list[Path],
    work_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
) -> tuple[str, list[int]]:
    """Inspect every pre-body page in one request and return the cleaned TOC."""
    if not image_paths:
        raise RuntimeError("正文首页之前没有页面，无法进行目录兜底识别")
    mapping = "\n".join(
        f"第 {index} 张图片 = PDF物理第 {index} 页"
        for index in range(1, len(image_paths) + 1)
    )
    prompt = """这些图片按物理页顺序包含同一本PDF从第1页到正文首页前一页的全部页面。
本地初筛未能确定目录范围。请直接观察全部图片，辨别印刷目录条目页，提取并整理完整目录。
要求：
1) 根据标题、条目排列、层级和条目对应的印刷页码综合判断。不要要求必须有“目录”标题、第一章或至少6个数字；首条可以是前言、绪论、篇、主题名称等真实目录条目。
2) 排除封面、版权、编委会、广告、空白页、普通序言/前言正文及章节正文。只有标题的目录扉页不提供条目。目录页可以不连续，不要把两张目录页之间的其他页面内容拼入目录。
3) 按原书顺序合并全部目录条目，合并跨页断行和重复条目，去掉页眉页脚、书名、作者及孤立数字。保留真实前言、序言和附录等目录条目，不得凭正文标题编造目录。
4) 每行“标题 | 印刷页码”（严禁输出“……”或“....”引导点线），每级用2个空格缩进。保留原语言、标题和章节编号，不翻译、不改写、不凭常识补全；看不清的页码用 ?。
5) TOC_PAGES是实际包含所提取目录条目的PDF物理页码JSON数组，按升序列出，必须来自下方图片映射；目录正文末尾的页码是印刷页码，两者不要混淆。
6) 必须返回完整目录，不能用省略号或“其余略”代替内容。标签必须逐字按下面示例成对输出，每个标签单独占一行；禁止把任何结束标签写成另一个标签，也不能重复使用同一个结束标签。不输出代码围栏或其他解释。
找到目录时返回：
<TOC_STATUS>FOUND</TOC_STATUS>
<TOC_PAGES>[实际目录物理页码整数列表]</TOC_PAGES>
<TOC_SUMMARY>一两句话概括目录内容</TOC_SUMMARY>
<TOC_CONTENT>
整理后的完整目录
</TOC_CONTENT>
没有找到可信印刷目录时只返回：
<TOC_STATUS>NOT_FOUND</TOC_STATUS>
<TOC_REASON>简要原因</TOC_REASON>

图片映射：
""" + mapping
    raw = call_llm("正文前全部页面目录兜底识别", prompt, image_paths)
    (work_dir / "toc_fallback_reply.md").write_text(raw + "\n", encoding="utf-8")
    status = extract_tag(raw, "TOC_STATUS").upper()
    if status == "NOT_FOUND":
        raise RuntimeError("目录兜底识别未找到目录：" + (extract_tag(raw, "TOC_REASON") or "模型未说明原因"))
    if status != "FOUND":
        raise RuntimeError("目录兜底识别未按要求返回FOUND或NOT_FOUND")
    try:
        pages = json.loads(extract_tag(raw, "TOC_PAGES"))
    except (ValueError, TypeError) as exc:
        raise RuntimeError("目录兜底识别返回的物理页列表无法解析") from exc
    if (
        not isinstance(pages, list)
        or not pages
        or any(type(page) is not int or not 1 <= page <= len(image_paths) for page in pages)
    ):
        raise RuntimeError("目录兜底识别返回的物理页列表为空或超出正文前范围")
    pages = sorted(set(pages))
    content, recovered_tag_error = extract_fallback_content(raw)
    if not content:
        raise RuntimeError("目录兜底识别缺少完整的TOC_CONTENT目录块")
    summary = (
        extract_tag(raw, "TOC_SUMMARY", allow_unclosed_before_next_tag=True)
        or "模型未提供目录内容概括。"
    )
    (work_dir / "toc_review_summary.md").write_text(
        f"# 目录审查结果\n\n- 状态：FOUND（全文前置页兜底）\n"
        f"- 标签格式：{'已恢复模型标签错误' if recovered_tag_error else '标准格式'}\n"
        f"- 内容概括：{summary}\n",
        encoding="utf-8",
    )
    return wrap_final_toc(content), pages


def wrap_final_toc(text: str) -> str:
    return f"{FINAL_BLOCK_START}\n{text.strip()}\n{FINAL_BLOCK_END}"


def extract_final_toc(raw: str) -> str:
    match = re.search(
        re.escape(FINAL_BLOCK_START) + r"\s*(.*?)\s*" + re.escape(FINAL_BLOCK_END),
        raw or "",
        flags=re.S,
    )
    return match.group(1).strip() if match else ""


def _build_density_balanced_groups(
    ordered_images: list[Path],
    *,
    max_workers: int,
    page_densities: dict[int, int] | None = None,
) -> list[list[Path]]:
    """Split ordered TOC images into <= max_workers contiguous groups balanced by estimated line density."""
    n = len(ordered_images)
    group_count = min(max(1, max_workers), n)
    if group_count >= n:
        return [[img] for img in ordered_images]

    if not page_densities:
        base_size, extra = divmod(n, group_count)
        groups: list[list[Path]] = []
        cursor = 0
        for group_index in range(group_count):
            size = base_size + (1 if group_index < extra else 0)
            groups.append(ordered_images[cursor:cursor + size])
            cursor += size
        return groups

    # Dynamic programming partition (Painter's Partition Problem) to minimize max group weight
    weights = [
        max(6, int(page_densities.get(int(img.stem.rsplit("_", 1)[-1]), 20)))
        for img in ordered_images
    ]
    prefix = [0]
    for w in weights:
        prefix.append(prefix[-1] + w)

    inf = 10**9
    dp = [[inf] * (n + 1) for _ in range(group_count + 1)]
    split_at = [[0] * (n + 1) for _ in range(group_count + 1)]
    dp[0][0] = 0
    for g in range(1, group_count + 1):
        for i in range(g, n + 1):
            for j in range(g - 1, i):
                cost = max(dp[g - 1][j], prefix[i] - prefix[j])
                if cost < dp[g][i]:
                    dp[g][i] = cost
                    split_at[g][i] = j

    groups = []
    cur = n
    for g in range(group_count, 0, -1):
        prev = split_at[g][cur]
        groups.append(ordered_images[prev:cur])
        cur = prev
    groups.reverse()
    return groups


def _split_two_column_if_needed(rgb: Image.Image) -> list[Image.Image]:
    """Split a two-column TOC page into [left, right] strips if a clear center gutter exists."""
    W, H = rgb.size
    if W < 200 or H < 200:
        return [rgb]
    w_s = min(240, W)
    h_s = max(1, round(H * (w_s / W)))
    gray = rgb.convert("L").resize((w_s, h_s), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())

    r_top = int(0.15 * h_s)
    body_rows = max(1, h_s - r_top)
    c_lo = int(0.46 * w_s)
    c_hi = int(0.54 * w_s)
    col_dark = [0] * w_s
    for r in range(r_top, h_s):
        row_start = r * w_s
        for c in range(w_s):
            if pixels[row_start + c] < 230:
                col_dark[c] += 1

    left_ink = sum(col_dark[:c_lo]) / max(1, c_lo * body_rows)
    right_ink = sum(col_dark[c_hi:]) / max(1, (w_s - c_hi) * body_rows)
    if left_ink <= 0.015 or right_ink <= 0.015:
        return [rgb]

    best_gutter: tuple[int, int] | None = None
    cur_start: int | None = None
    for c in range(c_lo, c_hi + 1):
        is_empty = (col_dark[c] / body_rows) < 0.01
        if is_empty:
            if cur_start is None:
                cur_start = c
        else:
            if cur_start is not None:
                length = c - cur_start
                if length >= 3 and (best_gutter is None or length > best_gutter[1] - best_gutter[0]):
                    best_gutter = (cur_start, c)
                cur_start = None
    if cur_start is not None:
        length = (c_hi + 1) - cur_start
        if length >= 3 and (best_gutter is None or length > best_gutter[1] - best_gutter[0]):
            best_gutter = (cur_start, c_hi + 1)

    if best_gutter is None:
        return [rgb]

    cx_s = (best_gutter[0] + best_gutter[1]) / 2.0
    cx = max(20, min(W - 20, round(cx_s * (W / w_s))))
    return [
        rgb.crop((0, 0, min(W, cx + 6), H)),
        rgb.crop((max(0, cx - 6), 0, W, H)),
    ]


def stitch_and_split_toc_images(
    image_paths: list[Path],
    out_dir: Path,
    *,
    target_slices: int = 32,
    min_slice_height: int = 420,
    jpeg_quality: int = 85,
) -> list[tuple[Path, int, int]]:
    """Stitch ordered TOC pages vertically (splitting 2-column pages first) and cut into <= target_slices whitespace-safe slices."""
    if not image_paths:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)

    strips: list[tuple[Image.Image, int]] = []
    for p in image_paths:
        m = re.search(r"(\d+)$", p.stem)
        page_num = int(m.group(1)) if m else 1
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            for part in _split_two_column_if_needed(rgb):
                strips.append((part.copy(), page_num))

    if not strips:
        return []

    canvas_w = min(1400, max(im.width for im, _ in strips))
    norm_strips: list[tuple[Image.Image, int]] = []
    for im, page_num in strips:
        if im.width != canvas_w:
            new_h = max(1, round(im.height * (canvas_w / im.width)))
            im = im.resize((canvas_w, new_h), Image.Resampling.LANCZOS)
        norm_strips.append((im, page_num))

    gap = 16
    total_h = sum(im.height for im, _ in norm_strips) + gap * max(0, len(norm_strips) - 1)
    canvas = Image.new("RGB", (canvas_w, total_h), (255, 255, 255))
    strip_spans: list[tuple[int, int, int]] = []
    y_cursor = 0
    for im, page_num in norm_strips:
        canvas.paste(im, (0, y_cursor))
        strip_spans.append((y_cursor, y_cursor + im.height, page_num))
        y_cursor += im.height + gap

    n_slices = min(max(1, target_slices), max(1, total_h // max(1, min_slice_height)))
    if n_slices <= 1:
        out_path = out_dir / "slice_001.jpg"
        canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
        return [(out_path, strip_spans[0][2], strip_spans[-1][2])]

    w_s = min(200, canvas_w)
    h_s = max(1, round(total_h * (w_s / canvas_w)))
    gray = canvas.convert("L").resize((w_s, h_s), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())
    row_dark = [0] * h_s
    for r in range(h_s):
        row_start = r * w_s
        cnt = 0
        for c in range(w_s):
            if pixels[row_start + c] < 230:
                cnt += 1
        row_dark[r] = cnt

    scale_y = h_s / total_h
    search_win = max(60, int(0.35 * total_h / n_slices))
    cuts: list[int] = [0]
    for k in range(1, n_slices):
        prev_cut = cuts[-1]
        ideal_y = round(k * total_h / n_slices)
        lo_y = max(prev_cut + min_slice_height // 2, ideal_y - search_win)
        hi_y = min(total_h - min_slice_height // 2, ideal_y + search_win)
        if lo_y >= hi_y:
            cuts.append(max(prev_cut + 50, min(total_h - 50, ideal_y)))
            continue

        r_lo = max(0, int(lo_y * scale_y))
        r_hi = min(h_s - 1, int(hi_y * scale_y))
        ideal_r = ideal_y * scale_y
        runs: list[tuple[int, int]] = []
        cur_r: int | None = None
        for r in range(r_lo, r_hi + 1):
            if (row_dark[r] / w_s) < 0.005:
                if cur_r is None:
                    cur_r = r
            else:
                if cur_r is not None:
                    if r - cur_r >= 2:
                        runs.append((cur_r, r))
                    cur_r = None
        if cur_r is not None and (r_hi + 1 - cur_r) >= 2:
            runs.append((cur_r, r_hi + 1))

        if runs:
            best_run = max(runs, key=lambda rg: (rg[1] - rg[0], -abs((rg[0] + rg[1]) / 2.0 - ideal_r)))
            cy_s = (best_run[0] + best_run[1]) / 2.0
            cy = max(lo_y, min(hi_y, round(cy_s / scale_y)))
        else:
            cy = ideal_y
        cuts.append(cy)
    cuts.append(total_h)

    results: list[tuple[Path, int, int]] = []
    for idx in range(len(cuts) - 1):
        y0 = max(0, cuts[idx] - (4 if idx > 0 else 0))
        y1 = min(total_h, cuts[idx + 1] + (4 if idx + 1 < len(cuts) - 1 else 0))
        if y1 - y0 < 20:
            continue
        overlapping = [p for sy0, sy1, p in strip_spans if sy1 > y0 and sy0 < y1]
        fp = overlapping[0] if overlapping else strip_spans[0][2]
        lp = overlapping[-1] if overlapping else strip_spans[-1][2]
        out_path = out_dir / f"slice_{len(results) + 1:03d}.jpg"
        canvas.crop((0, y0, canvas_w, y1)).save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
        results.append((out_path, fp, lp))

    return results


def recognize_two_stage(
    toc_images: list[Path],
    work_dir: Path,
    call_llm: Callable[[str, str, list[Path]], str],
    call_content_llm: Callable[[str, str, list[Path]], str],
    *,
    max_workers: int = 32,
    max_attempts: int = 3,
    page_densities: dict[int, int] | None = None,
    global_concurrency: int = 32,
) -> str:
    del page_densities
    result_dir = work_dir / "toc_page_results"
    result_dir.mkdir(parents=True, exist_ok=True)

    ordered_images = sorted(toc_images, key=lambda path: int(path.stem.rsplit("_", 1)[-1]))
    if not ordered_images:
        raise RuntimeError("没有可识别的目录图片")
    if len(ordered_images) > 32:
        raise RuntimeError(f"待识别目录页数过多 ({len(ordered_images)} > 32)，已中止以免浪费时间和 Token")

    target_slices = min(max(1, global_concurrency), max(len(ordered_images), max(1, max_workers)))
    slice_specs = stitch_and_split_toc_images(
        ordered_images,
        work_dir / "toc_slices",
        target_slices=target_slices,
    )
    if not slice_specs:
        raise RuntimeError("目录长图切片结果为空")

    def recognize_slice(slice_idx: int, slice_path: Path, first_page: int, last_page: int) -> tuple[int, int, int, str]:
        last_error: Exception | None = None
        raw = ""
        for attempt in range(1, max(1, max_attempts) + 1):
            try:
                raw = call_llm(
                    f"目录切片识别-物理页{first_page}-{last_page}-片{slice_idx}-尝试{attempt}",
                    GROUP_TOC_PROMPT,
                    [slice_path],
                )
                break
            except Exception as exc:
                last_error = exc
                if attempt < max(1, max_attempts):
                    time.sleep(min(2 ** (attempt - 1), 4))
        else:
            raise RuntimeError(
                f"物理页 {first_page}-{last_page} 切片 {slice_idx} 连续识别失败 {max_attempts} 次"
            ) from last_error
        cleaned = extract_page_block(raw)
        if not cleaned:
            return slice_idx, first_page, last_page, ""
        result_path = result_dir / f"physical_{first_page:04d}-{last_page:04d}_s{slice_idx:03d}.md"
        result_path.write_text(cleaned + "\n", encoding="utf-8")
        return slice_idx, first_page, last_page, cleaned

    raw_results: list[tuple[int, int, int, str]] = []
    with ThreadPoolExecutor(max_workers=len(slice_specs), thread_name_prefix="toc-slice") as pool:
        futures = {
            pool.submit(recognize_slice, idx, slice_path, fp, lp): idx
            for idx, (slice_path, fp, lp) in enumerate(slice_specs, 1)
        }
        for future in as_completed(futures):
            raw_results.append(future.result())

    raw_results.sort(key=lambda item: item[0])
    ordered_results = [(fp, lp, txt) for _idx, fp, lp, txt in raw_results if txt.strip()]
    if not ordered_results:
        raise RuntimeError("所有目录页的识别结果均为空")
    merged = "\n\n".join(
        f"--- 物理页 {first_page}-{last_page} ---\n{text}"
        for first_page, last_page, text in ordered_results
    )
    (work_dir / "toc_pages_merged_raw.md").write_text(merged + "\n", encoding="utf-8")

    normalized_lines, group_spans = pre_normalize_toc_groups(ordered_results)
    joined_toc = "\n".join(normalized_lines)
    (work_dir / "toc_pages_joined.md").write_text(joined_toc + "\n", encoding="utf-8")

    review_prompt = build_review_prompt(normalized_lines, group_spans)
    review_reply = call_content_llm("目录拼接结果审查", review_prompt, [])
    status = extract_tag(review_reply, "TOC_STATUS").upper()
    summary = (
        extract_tag(review_reply, "TOC_SUMMARY", allow_unclosed_before_next_tag=True)
        or "模型未提供目录内容概括。"
    )

    if status == "OK":
        (work_dir / "toc_review_summary.md").write_text(
            f"# 目录审查结果\n\n- 状态：OK\n- 内容概括：{summary}\n",
            encoding="utf-8",
        )
        return wrap_final_toc(joined_toc)

    if status == "PATCH":
        patch_raw = extract_tag(review_reply, "TOC_PATCHES")
        patch_raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", patch_raw, flags=re.I | re.S).strip()
        if patch_raw.startswith("{") and patch_raw.endswith("]"):
            patch_raw = "[" + patch_raw
        elif patch_raw.startswith("{") and patch_raw.endswith("}"):
            patch_raw = "[" + patch_raw + "]"
        patch_raw = re.sub(r",\s*\]", "]", patch_raw)
        try:
            patches = json.loads(patch_raw)
            patched_lines = apply_toc_patches(normalized_lines, patches)
        except Exception as exc:
            (work_dir / "toc_patch_error.txt").write_text(
                f"patch_error={exc}\nraw={patch_raw}\n",
                encoding="utf-8",
            )
            fallback_toc = extract_final_toc(review_reply)
            if fallback_toc:
                (work_dir / "toc_review_summary.md").write_text(
                    f"# 目录审查结果\n\n- 状态：FIXED（补丁解析回退）\n- 内容概括：{summary}\n",
                    encoding="utf-8",
                )
                return wrap_final_toc(fallback_toc)
            (work_dir / "toc_review_summary.md").write_text(
                f"# 目录审查结果\n\n- 状态：PATCH_IGNORED_KEEP_JOINED（补丁解析/应用失败，已自动保留一阶段预对齐结果：{exc}）\n"
                f"- 内容概括：{summary}\n",
                encoding="utf-8",
            )
            return wrap_final_toc(joined_toc)

        (work_dir / "toc_review_patches.json").write_text(
            json.dumps(patches, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # Guard against destructive review patches wiping > 25% of a substantial TOC
        if len(normalized_lines) >= 20 and len(patched_lines) < int(len(normalized_lines) * 0.75):
            (work_dir / "toc_review_summary.md").write_text(
                f"# 目录审查结果\n\n- 状态：PATCH_ROLLED_BACK（补丁删减过大 {len(normalized_lines)}->{len(patched_lines)}，已回退保留一阶段预对齐结果）\n"
                f"- 内容概括：{summary}\n",
                encoding="utf-8",
            )
            return wrap_final_toc(joined_toc)
        (work_dir / "toc_review_summary.md").write_text(
            f"# 目录审查结果\n\n- 状态：PATCH（应用 {len(patches)} 条增量补丁）\n- 内容概括：{summary}\n",
            encoding="utf-8",
        )
        return wrap_final_toc("\n".join(patched_lines))

    if status == "FIXED":
        fixed_toc = extract_final_toc(review_reply)
        if not fixed_toc:
            raise RuntimeError("二阶段返回 FIXED，但没有返回修正后的完整目录")
        (work_dir / "toc_review_summary.md").write_text(
            f"# 目录审查结果\n\n- 状态：FIXED\n- 内容概括：{summary}\n",
            encoding="utf-8",
        )
        return wrap_final_toc(fixed_toc)

    raise RuntimeError("二阶段未按要求返回 TOC_STATUS=OK、PATCH 或 FIXED")


def fold_brief_toc_if_present(
    toc_items: list[tuple[int, str, int]],
) -> list[tuple[int, str, int]]:
    """Detect a leading Brief TOC followed by a page-reset Detailed TOC and fold the brief prefix under '简要目录'."""
    n = len(toc_items)
    if n < 24:
        return toc_items
    max_page = max((p for _lvl, _t, p in toc_items if p > 0), default=0)
    if max_page < 40:
        return toc_items

    # Look for a sharp page reset in the first 4..40 items where the prefix already climbed >= 60% of max_page
    max_prefix = min(40, n // 3)
    best_split: int | None = None
    for idx in range(4, max_prefix + 1):
        prev_page = toc_items[idx - 1][2]
        cur_page = toc_items[idx][2]
        prefix_max = max(p for _l, _t, p in toc_items[:idx])
        if prev_page >= int(max_page * 0.55) and prefix_max >= int(max_page * 0.60) and 1 <= cur_page <= 15:
            rest_len = n - idx
            if rest_len >= max(20, int(idx * 2.2)):
                best_split = idx
                break

    if best_split is None:
        return toc_items

    brief = toc_items[:best_split]
    detailed = toc_items[best_split:]
    first_page = brief[0][2] if brief else 1
    folded: list[tuple[int, str, int]] = [(1, "简要目录", first_page)]
    for lvl, title, page in brief:
        folded.append((max(2, lvl + 1), title, page))
    folded.extend(detailed)
    return folded
