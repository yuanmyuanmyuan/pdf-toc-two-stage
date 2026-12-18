from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
import numpy as np

from pdf_toc_ultra.pdf_normalizer import TARGET_TOC_LONG_SIDE, normalized_scale

MU_VARIANTS = ["目", "录", "錄", "彔"]
TAIL_VARIANTS = ["录", "錄", "彔"]
PREFIX_PATTERNS = [r"总", r"第", r"章节", r"章節", r"全书", r"全書", r"详细", r"詳細"]

SIMPLIFIED_HINT_CHARS = set("书术体后发复页录节总这边广东龙")
TRADITIONAL_HINT_CHARS = set("書術體後發複頁錄節總這邊廣東龍")

PAGE_NO_RE = re.compile(r"(?<!\d)(\d{1,4})(?!\d)")
CJK_CHAR_RE = re.compile(r"[\u3400-\u9fff]")
LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
MIN_TOC_EDGE_PAGE_NOS = 6
CHAPTER_SIGNAL_PATTERNS = [
    re.compile(r"第\s*[0-9零〇一二两三四五六七八九十百千两]+\s*[章篇部卷]"),
    re.compile(r"\b(?:CHAPTER|PART)\s+(?:\d+|[IVXLCDM]+|ONE|TWO|THREE|FOUR|FIVE)\b", re.I),
    re.compile(r"\b(?:CHAPITRE|KAPITEL|CAP[IÍ]TULO)\s+(?:\d+|[IVXLCDM]+)\b", re.I),
]
EXPLICIT_TOC_TITLE_RE = re.compile(
    r"(?:目\s*[录錄彔]|目次|CONTENTS|TABLE\s+DES\s+MATI[EÈ]RES|INHALTSVERZEICHNIS|\bINHALT\b|\b[IÍ]NDICE\b)",
    re.I,
)


def find_toc_keyword_matches(text: str) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    if not text:
        return hits
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        m_en = EXPLICIT_TOC_TITLE_RE.search(ln)
        if m_en and not re.search(r"目\s*[录錄彔]", m_en.group(0)):
            hits.append((ln, m_en.group(0)))
            continue
        for m in MU_VARIANTS:
            for t in TAIL_VARIANTS:
                m_core = re.search(fr"{m}[\s\S]{{0,8}}{t}", ln)
                if m_core:
                    hits.append((ln, m_core.group(0)))
                    break
                found = False
                for pfx in PREFIX_PATTERNS:
                    m_pfx = re.search(fr"{pfx}[\s\S]{{0,8}}{m}[\s\S]{{0,8}}{t}", ln)
                    if m_pfx:
                        hits.append((ln, m_pfx.group(0)))
                        found = True
                        break
                if found:
                    break
            else:
                continue
            break
        else:
            chapter_match = next((pattern.search(ln) for pattern in CHAPTER_SIGNAL_PATTERNS if pattern.search(ln)), None)
            if chapter_match:
                hits.append((ln, chapter_match.group(0)))
    return list(dict.fromkeys(hits))


def count_page_no_tokens(text: str) -> int:
    return len(page_no_values(text))


def page_no_values(text: str) -> set[int]:
    nums: set[int] = set()
    for m in PAGE_NO_RE.finditer(text or ""):
        v = int(m.group(1))
        if 1 <= v <= 5000:
            nums.add(v)
    return nums


def _box_bounds(box: Any) -> tuple[float, float, float, float] | None:
    if box is None:
        return None
    try:
        arr = np.asarray(box, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            xs = arr[:, 0]
            ys = arr[:, 1]
            return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        if arr.ndim == 1 and arr.size >= 4:
            return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
    except Exception:
        return None
    return None


def _parse_ocr_single_result(first: Any, width: float, height: float) -> tuple[str, int, dict[str, int]]:
    if not first:
        return "", 0, {"right": 0, "bottom": 0}
    entries: list[tuple[str, Any]] = []
    if isinstance(first, dict):
        texts = first.get("rec_texts") or []
        boxes = first.get("rec_boxes")
        if boxes is None:
            boxes = first.get("rec_polys") or []
        for i, t in enumerate(texts):
            s = str(t).strip()
            if s:
                entries.append((s, boxes[i] if i < len(boxes) else None))
    else:
        blocks = first if isinstance(first, list) else [first]
        for item in blocks:
            if item and len(item) >= 2 and item[1]:
                s = str(item[1][0]).strip()
                if s:
                    entries.append((s, item[0]))

    lines: list[str] = []
    right_nos: set[int] = set()
    bottom_nos: set[int] = set()
    for text, box in entries:
        lines.append(text)
        bounds = _box_bounds(box)
        if bounds is None:
            continue
        x0, y0, x1, y1 = bounds
        x_right_norm = x1 / width
        y_mid_norm = ((y0 + y1) * 0.5) / height
        if x_right_norm >= 0.68 and 0.03 <= y_mid_norm <= 0.97:
            right_nos.update(page_no_values(text))
        if y_mid_norm >= 0.70:
            bottom_nos.update(page_no_values(text))

    all_nos = right_nos | bottom_nos
    return "\n".join(lines), len(all_nos), {"right": len(right_nos), "bottom": len(bottom_nos)}


def _ocr_page_single_pass(page: fitz.Page, ocr, scale: float) -> tuple[str, int, dict[str, int]]:
    """Use embedded text/words when available; otherwise run full-page OCR once and derive edge page numbers."""
    embedded_text = (page.get_text("text") or "").strip()
    if len(embedded_text) >= 40:
        rect = page.rect
        w_page = max(1.0, float(rect.width))
        h_page = max(1.0, float(rect.height))
        right_nos: set[int] = set()
        bottom_nos: set[int] = set()
        for w in page.get_text("words") or []:
            if len(w) < 5:
                continue
            token = str(w[4]).strip()
            if not token:
                continue
            x_right_norm = (float(w[2]) - rect.x0) / w_page
            y_mid_norm = (((float(w[1]) + float(w[3])) * 0.5) - rect.y0) / h_page
            if x_right_norm >= 0.68 and 0.03 <= y_mid_norm <= 0.97:
                right_nos.update(page_no_values(token))
            if y_mid_norm >= 0.70:
                bottom_nos.update(page_no_values(token))
        all_nos = right_nos | bottom_nos
        return embedded_text, len(all_nos), {"right": len(right_nos), "bottom": len(bottom_nos)}

    ocr_scale = normalized_scale(page, TARGET_TOC_LONG_SIDE)
    pix = page.get_pixmap(matrix=fitz.Matrix(ocr_scale, ocr_scale), alpha=False)
    width = max(1.0, float(pix.width))
    height = max(1.0, float(pix.height))
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        arr = np.repeat(arr, 3, axis=2)

    try:
        result = ocr.ocr(arr, cls=False)
    except TypeError:
        result = ocr.ocr(arr)

    if not result:
        return "", 0, {"right": 0, "bottom": 0}
    return _parse_ocr_single_result(result[0], width, height)


def is_toc_start_signal(
    page: fitz.Page,
    ocr,
    scale: float,
) -> tuple[bool, str, str, int, dict[str, int]]:
    ocr_text, edge_page_no_count, edge_counts = _ocr_page_single_pass(page, ocr=ocr, scale=scale)
    matches = find_toc_keyword_matches(ocr_text)
    matched_block = matches[0][1] if matches else ""
    if matched_block and edge_page_no_count >= MIN_TOC_EDGE_PAGE_NOS:
        reason = f"keyword={matched_block};edge_page_nos={edge_page_no_count}"
        return True, reason, matched_block, edge_page_no_count, edge_counts
    return False, "", matched_block, edge_page_no_count, edge_counts


def detect_doc_profile(
    pdf_path: Path,
    ocr,
    scale: float,
    sample_pages: int = 5,
    logger: Callable[[str], None] | None = None,
) -> dict[str, str]:
    def log(msg: str) -> None:
        print(msg)
        if logger:
            logger(msg)

    doc = fitz.open(pdf_path)
    try:
        total = doc.page_count
        if total <= sample_pages:
            indices = list(range(total))
        else:
            # Spread samples across front & early body pages for fast, accurate language detection
            step = max(1, min(total - 1, 30) // sample_pages)
            indices = [min(total - 1, i * step) for i in range(sample_pages)]

        trad_cnt = 0
        simp_cnt = 0
        cjk_cnt = 0
        latin_word_cnt = 0

        for idx in indices:
            page = doc.load_page(idx)
            text = (page.get_text("text") or "").strip()
            source = "text"
            if len(text) < 40:
                text, _, _ = _ocr_page_single_pass(page, ocr=ocr, scale=scale)
                source = "ocr"

            trad_p = sum(1 for ch in text if ch in TRADITIONAL_HINT_CHARS)
            simp_p = sum(1 for ch in text if ch in SIMPLIFIED_HINT_CHARS)
            cjk_p = len(CJK_CHAR_RE.findall(text))
            latin_p = len(LATIN_WORD_RE.findall(text))
            trad_cnt += trad_p
            simp_cnt += simp_p
            cjk_cnt += cjk_p
            latin_word_cnt += latin_p
            log(f"[PROFILE][PAGE {idx + 1}] src={source}, trad={trad_p}, simp={simp_p}, cjk={cjk_p}, latin_words={latin_p}")

        if latin_word_cnt >= 20 and latin_word_cnt >= max(3 * cjk_cnt, cjk_cnt + 20):
            script = "english"
            language = "en"
        else:
            script = "traditional" if trad_cnt > simp_cnt else ("simplified" if simp_cnt > trad_cnt else "mixed")
            language = "zh"
        log(f"[PROFILE] script={script}, language={language} (trad={trad_cnt}, simp={simp_cnt}, cjk={cjk_cnt}, latin_words={latin_word_cnt})")
        return {"script": script, "language": language}
    finally:
        doc.close()


def scan_toc_candidate_pages(
    pdf_path: Path,
    ocr,
    scale: float,
    search_end_idx: int,
    profile: dict[str, str] | None = None,
    logger: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    front_page_texts: dict[int, str] | None = None,
) -> list[dict[str, object]]:
    """检查从第 1 页到 search_end_idx 的所有页，返回全部目录规则命中页。"""
    del profile
    def log(msg: str) -> None:
        print(msg)
        if logger:
            logger(msg)

    def _record(idx: int, end_idx: int, ocr_text: str, edge_page_no_count: int, edge_counts: dict[str, int]) -> None:
        if front_page_texts is not None:
            front_page_texts[idx + 1] = ocr_text
        matches = find_toc_keyword_matches(ocr_text)
        matched_block = matches[0][1] if matches else ""
        hit = bool(matched_block and edge_page_no_count >= MIN_TOC_EDGE_PAGE_NOS)
        reason = f"keyword={matched_block};edge_page_nos={edge_page_no_count}" if hit else ""
        log(
            f"[TOC_CANDIDATE_SCAN] page={idx + 1}/{end_idx + 1} "
            f"edge_page_no_count={edge_page_no_count} edge_counts={edge_counts} "
            f"keyword_and_number_hit={hit} reason={reason}"
        )
        if hit:
            candidates.append({
                "page_index": idx,
                "physical_page": idx + 1,
                "reason": reason,
                "matched_block": matched_block,
                "edge_page_no_count": edge_page_no_count,
                "edge_counts": edge_counts,
            })

    candidates: list[dict[str, object]] = []
    doc = fitz.open(pdf_path)
    try:
        end_idx = min(doc.page_count - 1, max(0, search_end_idx))
        can_batch = ocr is not None and callable(getattr(ocr, "predict", None))
        batch_indices: list[int] = []
        batch_arrs: list[np.ndarray] = []
        batch_dims: list[tuple[float, float]] = []

        def _flush_batch() -> None:
            nonlocal batch_indices, batch_arrs, batch_dims
            if not batch_arrs:
                return
            try:
                results = list(ocr.predict(batch_arrs))
                if len(results) != len(batch_indices):
                    raise ValueError("batch result length mismatch")
                for b_idx, res, (w, h) in zip(batch_indices, results, batch_dims):
                    ocr_text, edge_cnt, edge_counts = _parse_ocr_single_result(res, w, h)
                    _record(b_idx, end_idx, ocr_text, edge_cnt, edge_counts)
            except Exception:
                for b_idx in batch_indices:
                    page = doc.load_page(b_idx)
                    ocr_text, edge_cnt, edge_counts = _ocr_page_single_pass(page, ocr=ocr, scale=scale)
                    _record(b_idx, end_idx, ocr_text, edge_cnt, edge_counts)
            finally:
                batch_indices = []
                batch_arrs = []
                batch_dims = []

        for idx in range(0, end_idx + 1):
            if should_stop and should_stop():
                raise RuntimeError("用户已请求停止")
            page = doc.load_page(idx)
            embedded_text = (page.get_text("text") or "").strip()
            if len(embedded_text) >= 40 or not can_batch:
                _flush_batch()
                ocr_text, edge_cnt, edge_counts = _ocr_page_single_pass(page, ocr=ocr, scale=scale)
                _record(idx, end_idx, ocr_text, edge_cnt, edge_counts)
                continue
            eff_scale = normalized_scale(page, TARGET_TOC_LONG_SIDE)
            pix = page.get_pixmap(matrix=fitz.Matrix(eff_scale, eff_scale), alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
            if pix.n == 1:
                arr = np.repeat(arr, 3, axis=2)
            batch_indices.append(idx)
            batch_arrs.append(arr)
            batch_dims.append((max(1.0, float(pix.width)), max(1.0, float(pix.height))))
            if len(batch_arrs) >= 8:
                _flush_batch()
        _flush_batch()
    finally:
        doc.close()
    log(f"[TOC_CANDIDATE_SCAN] candidates={[c['physical_page'] for c in candidates]}")
    return candidates


def keep_first_candidates_per_consecutive_run(
    candidates: list[dict[str, object]],
    keep_count: int = 3,
) -> list[dict[str, object]]:
    """对连续物理页候选分组，保留每段前 keep_count 页，并额外保留明确带有‘目录/CONTENTS’标题的候选页。"""
    if keep_count <= 0:
        return []
    ordered = sorted(candidates, key=lambda row: int(row["physical_page"]))
    kept: list[dict[str, object]] = []
    previous_page: int | None = None
    position_in_run = 0
    for row in ordered:
        physical_page = int(row["physical_page"])
        if previous_page is None or physical_page != previous_page + 1:
            position_in_run = 1
        else:
            position_in_run += 1
        matched = str(row.get("matched_block") or "")
        if position_in_run <= keep_count or EXPLICIT_TOC_TITLE_RE.search(matched):
            kept.append(row)
        previous_page = physical_page
    return kept
