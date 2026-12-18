from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]
import numpy as np


from pdf_toc_ultra.pdf_normalizer import (
    TARGET_PAGENO_LONG_SIDE,
    detect_content_bbox_norm,
    normalized_scale,
)

Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]

PAGE_NO_TOKEN_RE = re.compile(r"(?<!\d)(\d{1,5})(?!\d)")
STRICT_PAGE_NO_RE = re.compile(r"^\s*(?:p\.?|page)?\s*[-.:—–]?\s*(\d{1,5})\s*[-.—–]?\s*$", re.I)
COMPOUND_PAGE_NO_RE = re.compile(r"^\s*\d{1,2}\s*[-–—~·_]{1,3}\s*(\d{1,4})\s*$")

# Strip chapter/section/figure/table prefixes, decimals, ranges, years, and units
_NOISE_PATTERNS = [
    re.compile(r"第\s*[0-9零〇一二两三四五六七八九十百千]+\s*[章节篇部卷讲回条页]"),
    re.compile(r"\b(?:chapter|part|section|fig\.?|figure|table)\s*\d+(?:\.\d+)*", re.I),
    re.compile(r"[图表]\s*\d+(?:\s*[.\-]\s*\d+)*"),
    re.compile(r"\d+\s*\.\s*\d+(?:\s*\.\s*\d+)*"),
    re.compile(r"\d+\s*[-~～—–/／:：]\s*\d+"),
    re.compile(r"(?:18|19|20)\d{2}\s*年"),
    re.compile(
        r"\d+\s*(?:kg|mg|ug|μg|km/h|m/s²|m/s2|m/s|cm/s|mm|cm|km|nm|μm|m²|m2|m³|m3|cm²|cm3|"
        r"Hz|kHz|MHz|GHz|Pa|kPa|MPa|GPa|kcal|cal|mol|mL|ml|dB|hp|"
        r"[°℃℉%‰]|"
        r"千米|厘米|毫米|微米|纳米|英里|海里|英尺|英寸|英亩|公顷|"
        r"小时|分钟|世纪|年代|个月|"
        r"千克|毫克|公斤|毫升|"
        r"美元|万元|亿元)",
        re.I,
    ),
    # Single-char Chinese units/classifiers only when NOT starting a CJK word/title (preserves "14天文学导论", "14人类简史")
    re.compile(
        r"\d+\s*(?:万|亿|米|秒|年|月|日|岁|天|克|吨|斤|升|元|倍|个|条|种|次|人|口|颗|辆|只|号|版)(?![\u4e00-\u9fff])"
    ),
    # Short ASCII unit right after number at word boundary (e.g. "20s", "25m", "100g", "30W", "4h")
    re.compile(r"\d+\s*(?:s|m|g|h|L|N|J|W|V|A|C|K|E)\b"),
]

LEADING_HEADER_PAGE_RE = re.compile(
    r"^\s*(\d{1,4})\s*[·｜|—\-:：\s]*[\u4e00-\u9fffA-Za-z《》（）()\-—·\s]{2,18}\s*$"
)
TRAILING_HEADER_PAGE_RE = re.compile(
    r"^\s*[\u4e00-\u9fffA-Za-z《》（）()\-—·\s]{1,16}?[·｜|—\-:：\s]*(\d{1,4})\s*$"
)
_PROSE_HINT_RE = re.compile(r"(?:已经|大约|可以|如果|因此|由于|但是|然而|正在|运行了|高达|需要|表明)")

MAX_EXPECTED_PAGE_DELTA = 50

# Header and footer strips only (exclude 0.15..0.85 body margins to avoid body numbers)
PAGE_NO_CROP_REGIONS: list[tuple[str, tuple[float, float, float, float], float]] = [
    ("bottom_center", (0.22, 0.85, 0.78, 1.00), 4.2),
    ("bottom_left", (0.00, 0.85, 0.40, 1.00), 3.9),
    ("bottom_right", (0.60, 0.85, 1.00, 1.00), 3.9),
    ("top_left", (0.00, 0.00, 0.40, 0.15), 3.6),
    ("top_right", (0.60, 0.00, 1.00, 0.15), 3.6),
    ("top_center", (0.22, 0.00, 0.78, 0.15), 3.3),
]


def _clean_header_footer_text(text: str) -> str:
    cleaned = text
    for pat in _NOISE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _ocr_array_entries(arr: np.ndarray, ocr) -> list[dict[str, Any]]:
    try:
        result = ocr.ocr(arr, cls=False)
    except TypeError:
        result = ocr.ocr(arr)
    if not result:
        return []

    first = result[0]
    entries: list[dict[str, Any]] = []
    if isinstance(first, dict):
        texts = first.get("rec_texts") or []
        scores = first.get("rec_scores") or []
        boxes = first.get("rec_boxes")
        if boxes is None:
            boxes = first.get("rec_polys") or []
        for i, text in enumerate(texts):
            box = boxes[i] if i < len(boxes) else None
            entries.append({
                "text": str(text).strip(),
                "score": float(scores[i]) if i < len(scores) else 1.0,
                "box": box,
            })
        return entries

    blocks = first if isinstance(first, list) else result
    for item in blocks:
        if item is None or len(item) < 2 or item[1] is None:
            continue
        text = str(item[1][0]).strip()
        score = float(item[1][1]) if len(item[1]) > 1 else 1.0
        entries.append({"text": text, "score": score, "box": item[0]})
    return entries


def _pixmap_to_array(pix: fitz.Pixmap) -> np.ndarray:
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        arr = np.repeat(arr, 3, axis=2)
    return arr


def _ocr_crop_entries(page: fitz.Page, ocr, region: tuple[float, float, float, float], scale: float) -> list[dict[str, Any]]:
    rect = page.rect
    x0, y0, x1, y1 = region
    clip = fitz.Rect(
        rect.x0 + rect.width * x0,
        rect.y0 + rect.height * y0,
        rect.x0 + rect.width * x1,
        rect.y0 + rect.height * y1,
    )
    # Zero-OCR fast path for native text-embedded PDFs
    try:
        words = page.get_text("words", clip=clip) or []
    except Exception:
        words = []
    if words:
        grouped: dict[tuple[int, int], list[tuple[float, float, float, float, str]]] = defaultdict(list)
        for w in words:
            if len(w) >= 7 and str(w[4]).strip():
                grouped[(int(w[5]), int(w[6]))].append((float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip()))
        entries: list[dict[str, Any]] = []
        for _key, items in grouped.items():
            items.sort(key=lambda t: t[0])
            line_text = " ".join(t[4] for t in items).strip()
            if line_text and re.search(r"[\d\u4e00-\u9fffA-Za-z]", line_text):
                entries.append({
                    "text": line_text,
                    "score": 1.0,
                    "box": [min(t[0] for t in items), min(t[1] for t in items), max(t[2] for t in items), max(t[3] for t in items)],
                })
        if entries:
            return entries

    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    return _ocr_array_entries(_pixmap_to_array(pix), ocr)


def recognize_printed_page_no(
    page: fitz.Page,
    *,
    ocr,
    scale: float,
    expected_printed_page: int | None,
    max_printed_page: int,
    learned_slots: tuple[str, ...] | None = None,
) -> tuple[int | None, float, list[dict[str, Any]]]:
    if learned_slots:
        fast_cands = _extract_page_candidates_fast(
            page,
            ocr=ocr,
            slots=learned_slots,
            max_printed_page=max_printed_page,
        )
        scored: list[dict[str, Any]] = []
        for val, slot_name, base_sc in fast_cands:
            if not (1 <= val <= max_printed_page):
                continue
            expected_score = 0.0
            if expected_printed_page is not None:
                delta = abs(val - expected_printed_page)
                if delta > MAX_EXPECTED_PAGE_DELTA:
                    continue
                expected_score = max(0.0, 5.0 - min(delta, MAX_EXPECTED_PAGE_DELTA) / 10.0)
            total_sc = float(base_sc) + expected_score
            scored.append({
                "printed_page": val,
                "score": round(total_sc, 4),
                "text": str(val),
                "region": f"learned_{slot_name}",
                "ocr_score": round(min(1.0, float(base_sc)), 4),
                "strict": float(base_sc) >= 4.0,
                "expected": expected_printed_page,
            })
        if not scored:
            return None, 0.0, []
        scored.sort(key=lambda x: x["score"], reverse=True)
        best = scored[0]
        if not best.get("strict") and float(best["score"]) < 5.0:
            return None, 0.0, scored[:5]
        return int(best["printed_page"]), float(best["score"]), scored[:5]

    candidates: list[dict[str, Any]] = []
    crop_scale = normalized_scale(page, TARGET_PAGENO_LONG_SIDE)

    for region_name, region, region_weight in PAGE_NO_CROP_REGIONS:
        entries = _ocr_crop_entries(page, ocr=ocr, region=region, scale=crop_scale)
        for entry in entries:
            raw_text = str(entry["text"]).strip()
            if not raw_text:
                continue

            strict_match = STRICT_PAGE_NO_RE.match(raw_text)
            compound_match = COMPOUND_PAGE_NO_RE.match(raw_text) if not strict_match else None
            strict = False
            header_footer = False
            tokens: list[int] = []

            if strict_match:
                tokens = [int(strict_match.group(1))]
                strict = True
            elif compound_match:
                tokens = [int(compound_match.group(1))]
                strict = True
            else:
                cleaned = _clean_header_footer_text(raw_text)
                if not cleaned:
                    continue
                strict_after = STRICT_PAGE_NO_RE.match(cleaned)
                if strict_after and len(raw_text) <= 24:
                    tokens = [int(strict_after.group(1))]
                    header_footer = True
                else:
                    lead_m = LEADING_HEADER_PAGE_RE.match(cleaned) if not _PROSE_HINT_RE.search(cleaned) else None
                    trail_m = TRAILING_HEADER_PAGE_RE.match(cleaned) if not _PROSE_HINT_RE.search(cleaned) else None
                    if lead_m and ("left" in region_name or "center" in region_name):
                        tokens = [int(lead_m.group(1))]
                        header_footer = True
                    elif trail_m and ("right" in region_name or "center" in region_name):
                        tokens = [int(trail_m.group(1))]
                        header_footer = True
                    elif (
                        expected_printed_page is not None
                        and len(raw_text) <= 12
                        and not re.search(r"[。？！?!，,；;：:]", raw_text)
                        and not re.match(r"^\d+\s*[.、]", raw_text)
                    ):
                        tokens = [int(m.group(1)) for m in PAGE_NO_TOKEN_RE.finditer(cleaned)]

            if not tokens:
                continue

            for value in tokens:
                if not (1 <= value <= max_printed_page):
                    continue
                expected_score = 0.0
                if expected_printed_page is not None:
                    delta = abs(value - expected_printed_page)
                    if delta > MAX_EXPECTED_PAGE_DELTA:
                        continue
                    expected_score = max(0.0, 5.0 - min(delta, MAX_EXPECTED_PAGE_DELTA) / 10.0)

                text_penalty = 0.0
                if strict:
                    text_penalty = 0.0
                elif header_footer:
                    text_penalty = 0.25
                else:
                    text_penalty = 2.2 + (0.8 if len(tokens) > 1 else 0.0)

                score = region_weight + expected_score + min(float(entry.get("score", 1.0)), 1.0) - text_penalty
                candidates.append({
                    "printed_page": value,
                    "score": round(score, 4),
                    "text": raw_text,
                    "region": region_name,
                    "ocr_score": round(float(entry.get("score", 1.0)), 4),
                    "strict": strict or header_footer,
                    "expected": expected_printed_page,
                })

    if not candidates:
        return None, 0.0, []
    candidates.sort(key=lambda x: x["score"], reverse=True)
    best = candidates[0]
    if not best.get("strict") and float(best["score"]) < 6.0:
        return None, 0.0, candidates[:5]
    return int(best["printed_page"]), float(best["score"]), candidates[:5]


def _fill_linear_candidates(
    observations: dict[int, int | None],
    max_printed_page: int,
) -> tuple[dict[int, list[int]], list[dict[str, int]]]:
    printed_candidates: dict[int, list[int]] = defaultdict(list)
    segments: list[dict[str, int]] = []
    known_points = sorted((p, n) for p, n in observations.items() if n is not None)

    for physical, printed in known_points:
        printed_candidates[printed].append(physical)

    for (left_physical, left_printed), (right_physical, right_printed) in zip(known_points, known_points[1:]):
        physical_span = right_physical - left_physical
        printed_span = right_printed - left_printed
        if physical_span <= 0 or physical_span != printed_span:
            continue
        for step in range(physical_span + 1):
            printed = left_printed + step
            if 1 <= printed <= max_printed_page:
                printed_candidates[printed].append(left_physical + step)
        segments.append({
            "from_physical": left_physical,
            "to_physical": right_physical,
            "from_printed": left_printed,
            "to_printed": right_printed,
            "offset": left_physical - left_printed,
        })
    return printed_candidates, segments


def _dominant_segment_offset(segments: list[dict[str, int]], fallback_offset: int) -> int:
    if not segments:
        return fallback_offset
    weights: dict[int, int] = defaultdict(int)
    for seg in segments:
        span = max(1, int(seg["to_physical"]) - int(seg["from_physical"]))
        weights[int(seg["offset"])] += span
    best_offset, _ = max(weights.items(), key=lambda kv: (kv[1], -abs(kv[0] - fallback_offset)))
    return best_offset


def _interpolate_missing_pages(
    pages: dict[str, int | None],
    *,
    right_printed_page: int,
    total_pages: int,
    default_offset: int,
) -> int:
    known: list[tuple[int, int]] = [
        (p, int(pages[str(p)]))
        for p in range(1, right_printed_page + 1)
        if isinstance(pages.get(str(p)), int)
    ]
    if not known:
        return 0

    filled = 0
    for p in range(1, right_printed_page + 1):
        if pages.get(str(p)) is not None:
            continue
        # Find nearest left and right confirmed neighbors
        left_neighbor: tuple[int, int] | None = None
        right_neighbor: tuple[int, int] | None = None
        for kp, kphys in known:
            if kp < p:
                left_neighbor = (kp, kphys)
            elif kp > p:
                right_neighbor = (kp, kphys)
                break

        if left_neighbor and right_neighbor:
            lp, lphys = left_neighbor
            rp, rphys = right_neighbor
            # Prefer left local offset if it stays strictly below right physical page
            cand = lphys + (p - lp)
            if cand >= rphys:
                cand = rphys - (rp - p)
        elif left_neighbor:
            lp, lphys = left_neighbor
            cand = lphys + (p - lp)
        elif right_neighbor:
            rp, rphys = right_neighbor
            cand = rphys - (rp - p)
        else:
            cand = p + default_offset

        if 1 <= cand <= total_pages:
            pages[str(p)] = cand
            filled += 1
    return filled


def _observe_page(
    doc: fitz.Document,
    *,
    physical_page: int,
    expected_printed_page: int | None,
    total_pages: int,
    ocr,
    scale: float,
    observations: dict[int, int | None],
    candidates_by_physical: dict[str, list[dict[str, Any]]],
    logger: Logger | None,
    force_if_unknown: bool = False,
    learned_slots: tuple[str, ...] | None = None,
) -> None:
    if physical_page in observations and not (force_if_unknown and observations[physical_page] is None):
        return
    page = doc.load_page(physical_page - 1)
    max_printed_page = total_pages
    if expected_printed_page is not None:
        max_printed_page = max(max_printed_page, expected_printed_page + MAX_EXPECTED_PAGE_DELTA)
    printed, score, candidates = recognize_printed_page_no(
        page,
        ocr=ocr,
        scale=scale,
        expected_printed_page=expected_printed_page,
        max_printed_page=max_printed_page,
        learned_slots=learned_slots,
    )
    observations[physical_page] = printed
    candidates_by_physical[str(physical_page)] = candidates
    if logger:
        logger(f"[页码映射] 二分观测物理页 {physical_page}: 印刷页 {printed}, score={score:.2f}")


def _binary_observe_physical_pages(
    doc: fitz.Document,
    *,
    total_pages: int,
    ocr,
    scale: float,
    observations: dict[int, int | None],
    candidates_by_physical: dict[str, list[dict[str, Any]]],
    logger: Logger | None,
    should_stop: ShouldStop | None,
    expected_for: Callable[[int], int | None],
    max_linear_span: int,
    force_unknown_with_expected: bool = False,
    ranges: list[tuple[int, int]] | None = None,
    learned_slots: tuple[str, ...] | None = None,
) -> None:
    del max_linear_span
    raw_ranges = ranges or [(1, total_pages)]

    if learned_slots and ocr is not None:
        def _record_stitched_batch(page_list: list[int]) -> None:
            pending_pages = [
                p for p in dict.fromkeys(page_list)
                if 1 <= p <= total_pages and (p not in observations or (force_unknown_with_expected and observations[p] is None))
            ]
            if not pending_pages:
                return
            max_p = total_pages
            for p in pending_pages:
                exp_p = expected_for(p)
                if exp_p is not None:
                    max_p = max(max_p, exp_p + MAX_EXPECTED_PAGE_DELTA)
            batch_cands = _extract_pages_candidates_stitched(
                doc,
                pending_pages,
                ocr=ocr,
                slots=learned_slots,
                max_printed_page=max_p,
            )
            for p in pending_pages:
                exp_p = expected_for(p)
                scored: list[dict[str, Any]] = []
                for val, slot_name, base_sc in batch_cands.get(p, []):
                    if not (1 <= val <= max_p):
                        continue
                    exp_sc = 0.0
                    if exp_p is not None:
                        delta = abs(val - exp_p)
                        if delta > MAX_EXPECTED_PAGE_DELTA:
                            continue
                        exp_sc = max(0.0, 5.0 - min(delta, MAX_EXPECTED_PAGE_DELTA) / 10.0)
                    total_sc = float(base_sc) + exp_sc
                    scored.append({
                        "printed_page": val,
                        "score": round(total_sc, 4),
                        "text": str(val),
                        "region": f"learned_{slot_name}",
                        "ocr_score": round(min(1.0, float(base_sc)), 4),
                        "strict": float(base_sc) >= 4.0,
                        "expected": exp_p,
                    })
                scored.sort(key=lambda x: x["score"], reverse=True)
                best = scored[0] if scored else None
                if best is None or (not best.get("strict") and float(best["score"]) < 5.0):
                    observations[p] = None
                    candidates_by_physical[str(p)] = scored[:5]
                    if logger:
                        logger(f"[页码映射] 二分观测物理页 {p}: 印刷页 None, score=0.00")
                else:
                    observations[p] = int(best["printed_page"])
                    candidates_by_physical[str(p)] = scored[:5]
                    if logger:
                        logger(f"[页码映射] 二分观测物理页 {p}: 印刷页 {observations[p]}, score={float(best['score']):.2f}")

        # Round 1: sample evenly-spaced segment boundaries across all ranges in one stitched batch
        round1_pages: list[int] = []
        sub_intervals: list[tuple[int, int]] = []
        for left, right in raw_ranges:
            left = max(1, min(total_pages, int(left)))
            right = max(1, min(total_pages, int(right)))
            if left > right:
                left, right = right, left
            if left == right:
                round1_pages.append(left)
                continue
            seg_n = max(2, min(12, (right - left) // 18)) if (right - left) >= 36 else 1
            pts = sorted({left, right, *(left + (right - left) * i // seg_n for i in range(1, seg_n))})
            round1_pages.extend(pts)
            for b0, b1 in zip(pts, pts[1:]):
                sub_intervals.append((b0, b1))

        _record_stitched_batch(round1_pages)
        active: list[tuple[int, int]] = []
        for b0, b1 in sub_intervals:
            if b1 - b0 <= 1:
                continue
            lp, rp = observations.get(b0), observations.get(b1)
            if lp is not None and rp is not None and (rp - lp) == (b1 - b0):
                if logger:
                    logger(f"[页码映射] 线性区间确认: 物理页 {b0}-{b1}, 印刷页 {lp}-{rp}")
            else:
                active.append((b0, b1))

        # Rounds 2..K: batch-bisect all unresolved intervals simultaneously (auto-spills across sheets if > max_stitch_dim)
        while active:
            if should_stop and should_stop():
                raise RuntimeError("用户请求停止")
            mids = [(l + r) // 2 for l, r in active if (r - l) > 1]
            _record_stitched_batch(mids)
            next_active: list[tuple[int, int]] = []
            for l, r in active:
                if (r - l) <= 1:
                    continue
                mid = (l + r) // 2
                for a, b in ((l, mid), (mid, r)):
                    if (b - a) <= 1:
                        continue
                    la, rb = observations.get(a), observations.get(b)
                    if la is not None and rb is not None and (rb - la) == (b - a):
                        if logger:
                            logger(f"[页码映射] 线性区间确认: 物理页 {a}-{b}, 印刷页 {la}-{rb}")
                    else:
                        next_active.append((a, b))
            active = next_active
        return

    stack: list[tuple[int, int]] = []
    for left, right in raw_ranges:
        left = max(1, min(total_pages, int(left)))
        right = max(1, min(total_pages, int(right)))
        if left > right:
            left, right = right, left
        if left == right:
            _observe_page(
                doc,
                physical_page=left,
                expected_printed_page=expected_for(left),
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                force_if_unknown=force_unknown_with_expected,
                learned_slots=learned_slots,
            )
            continue
        stack.append((left, right))
        for physical_page in (left, right):
            _observe_page(
                doc,
                physical_page=physical_page,
                expected_printed_page=expected_for(physical_page),
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                force_if_unknown=force_unknown_with_expected,
                learned_slots=learned_slots,
            )

    while stack:
        if should_stop and should_stop():
            raise RuntimeError("用户请求停止")
        left, right = stack.pop()
        physical_span = right - left
        if physical_span <= 1:
            continue

        left_printed = observations.get(left)
        right_printed = observations.get(right)
        if left_printed is not None and right_printed is not None:
            printed_span = right_printed - left_printed
            if physical_span == printed_span:
                if logger:
                    logger(
                        f"[页码映射] 线性区间确认: 物理页 {left}-{right}, "
                        f"印刷页 {left_printed}-{right_printed}"
                    )
                continue

        mid = (left + right) // 2
        _observe_page(
            doc,
            physical_page=mid,
            expected_printed_page=expected_for(mid),
            total_pages=total_pages,
            ocr=ocr,
            scale=scale,
            observations=observations,
            candidates_by_physical=candidates_by_physical,
            logger=logger,
            force_if_unknown=force_unknown_with_expected,
            learned_slots=learned_slots,
        )
        stack.append((mid, right))
        stack.append((left, mid))


def _infer_body_start_from_observations(
    observations: dict[int, int | None],
    *,
    toc_start_physical_page: int,
    total_pages: int,
) -> int:
    votes: dict[int, int] = {}
    for physical, printed in observations.items():
        if printed is None or not (1 <= printed <= total_pages):
            continue
        inferred = physical - printed + 1
        if toc_start_physical_page <= inferred <= total_pages:
            weight = 4 if printed <= 10 else (2 if printed <= 50 else 1)
            votes[inferred] = votes.get(inferred, 0) + weight

    if not votes:
        raise RuntimeError("Paddle OCR未能从全局物理页观测中推断正文首页")
    best_offset, best_weight = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))
    if best_weight < 2:
        raise RuntimeError("Paddle OCR页码观测过少，无法可靠推断正文首页")
    return best_offset


def _filter_consistent_observations(
    observations: dict[int, int | None],
    *,
    body_start_physical_page: int,
    default_offset: int,
    max_printed_page: int,
    total_pages: int,
    logger: Logger | None,
    pin_body_start: bool = True,
) -> dict[int, int | None]:
    del total_pages
    filtered: dict[int, int | None] = {}
    for physical, printed in observations.items():
        if printed is None:
            filtered[physical] = None
            continue
        if physical < body_start_physical_page:
            filtered[physical] = None
            continue
        if not (1 <= printed <= max_printed_page):
            filtered[physical] = None
            continue
        offset_delta = abs((physical - printed) - default_offset)
        if offset_delta > MAX_EXPECTED_PAGE_DELTA:
            if logger:
                logger(
                    f"[页码映射] 丢弃不一致观测: 物理页 {physical} -> 印刷页 {printed}, "
                    f"offset_delta={offset_delta} > {MAX_EXPECTED_PAGE_DELTA}"
                )
            filtered[physical] = None
            continue
        filtered[physical] = printed
    if pin_body_start and body_start_physical_page not in filtered:
        filtered[body_start_physical_page] = 1
    return filtered


def _repair_front_pages_by_first_stable_triple(
    pages: dict[str, int | None],
    *,
    right_printed_page: int,
    total_pages: int,
    logger: Logger | None,
) -> dict[str, Any]:
    for printed in range(1, max(1, right_printed_page - 1)):
        p1 = pages.get(str(printed))
        p2 = pages.get(str(printed + 1))
        p3 = pages.get(str(printed + 2))
        if p1 is None or p2 is None or p3 is None:
            continue
        if p2 - p1 != 1 or p3 - p2 != 1:
            continue
        offset = p1 - printed
        if p2 - (printed + 1) != offset or p3 - (printed + 2) != offset:
            continue

        changed: list[dict[str, int | None]] = []
        for front_printed in range(1, printed):
            repaired_physical = front_printed + offset
            if not (1 <= repaired_physical <= total_pages):
                continue
            key = str(front_printed)
            old_physical = pages.get(key)
            if old_physical == repaired_physical:
                continue
            pages[key] = repaired_physical
            changed.append({
                "printed_page": front_printed,
                "old_physical_page": old_physical,
                "new_physical_page": repaired_physical,
            })

        repair = {
            "enabled": True,
            "stable_start_printed_page": printed,
            "stable_start_physical_page": p1,
            "offset": offset,
            "changed_count": len(changed),
            "changed": changed,
        }
        if logger:
            logger(
                f"[页码映射] 前段修整: 首个连续三页从印刷页 {printed} 开始, "
                f"offset={offset}, 修整前置页数={len(changed)}"
            )
        return repair

    if logger:
        logger("[页码映射] 前段修整: 未找到连续三页稳定映射，跳过")
    return {"enabled": False, "reason": "no_stable_triple"}


def build_page_map(
    *,
    pdf_path: Path,
    total_pages: int,
    toc_start_physical_page: int,
    ocr,
    scale: float,
    out_dir: Path,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    max_linear_span: int = 24,
    anchor_physical_page: int | None = None,
    anchor_printed_page: int | None = None,
    learned_slots: tuple[str, ...] | None = None,
) -> tuple[Path, int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    page_map_path = out_dir / "page_map.json"
    report_path = out_dir / "page_map_report.md"
    observations: dict[int, int | None] = {}
    candidates_by_physical: dict[str, list[dict[str, Any]]] = {}
    ocr_info = getattr(ocr, "_codex_ocr_info", {})
    if logger:
        slot_desc = f"learned_slots={learned_slots}" if learned_slots else f"crop_regions={len(PAGE_NO_CROP_REGIONS)}"
        logger(
            "[OCR] page_map model="
            f"{ocr_info.get('ocr_version', 'unknown')}, "
            f"device={ocr_info.get('device', 'unknown')}, "
            f"lang={ocr_info.get('lang', 'unknown')}, {slot_desc}"
        )

    doc = fitz.open(pdf_path)
    try:
        expected_offset: int | None = None
        pin_body_start = True
        if anchor_physical_page is not None and anchor_printed_page is not None:
            anchor_physical_page = max(1, min(total_pages, int(anchor_physical_page)))
            anchor_printed_page = max(1, int(anchor_printed_page))
            expected_offset = anchor_physical_page - anchor_printed_page
            inferred_body_start = expected_offset + 1
            continued_volume = (anchor_printed_page - anchor_physical_page) > 150
            body_start_physical_page = toc_start_physical_page if continued_volume else inferred_body_start
            if not continued_volume and not (toc_start_physical_page <= body_start_physical_page <= total_pages):
                raise RuntimeError(
                    f"中间锚点推断正文首页超出合理范围: physical={anchor_physical_page}, "
                    f"printed={anchor_printed_page}, body_start={body_start_physical_page}"
                )
            # Observe the anchor page via OCR first so bisect_ranges uses the OCR-verified offset
            _observe_page(
                doc,
                physical_page=anchor_physical_page,
                expected_printed_page=anchor_printed_page,
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                learned_slots=learned_slots,
            )
            if observations.get(anchor_physical_page) is None:
                observations[anchor_physical_page] = anchor_printed_page
            else:
                ocr_anchor_printed = int(observations[anchor_physical_page])
                if abs(ocr_anchor_printed - anchor_printed_page) <= 10 and ocr_anchor_printed != anchor_printed_page:
                    if logger:
                        logger(
                            f"[页码映射] OCR修正中间锚点: 物理页 {anchor_physical_page} "
                            f"VLM={anchor_printed_page} -> OCR={ocr_anchor_printed}"
                        )
                    anchor_printed_page = ocr_anchor_printed
                    expected_offset = anchor_physical_page - anchor_printed_page
                    if not continued_volume:
                        body_start_physical_page = max(toc_start_physical_page, expected_offset + 1)
            if continued_volume:
                bisect_ranges = [(toc_start_physical_page, total_pages)]
                pin_body_start = False
            else:
                left_start = max(1, expected_offset - 5)
                right_margin = min(5, max(1, anchor_printed_page // 10))
                right_end = min(total_pages, anchor_physical_page + anchor_printed_page - right_margin)
                bisect_ranges = [(left_start, anchor_physical_page), (anchor_physical_page, right_end)]
            if logger:
                logger(
                    f"[页码映射] 使用中间锚点: 物理页 {anchor_physical_page} -> 印刷页 {anchor_printed_page}, "
                    f"初始正文首页={body_start_physical_page}, 二分区间={bisect_ranges}"
                )
        else:
            bisect_ranges = [(1, total_pages)]
            if logger:
                logger("[页码映射] 第一轮：基于全部物理页做二分OCR观测")
            _binary_observe_physical_pages(
                doc,
                total_pages=total_pages,
                ocr=ocr,
                scale=scale,
                observations=observations,
                candidates_by_physical=candidates_by_physical,
                logger=logger,
                should_stop=should_stop,
                expected_for=lambda _physical: None,
                max_linear_span=max_linear_span,
                ranges=bisect_ranges,
                learned_slots=learned_slots,
            )
            body_start_physical_page = _infer_body_start_from_observations(
                observations,
                toc_start_physical_page=toc_start_physical_page,
                total_pages=total_pages,
            )
            observations[body_start_physical_page] = 1

        if logger:
            logger(f"[页码映射] 推断正文首页: 物理页 {body_start_physical_page}")
            logger(f"[页码映射] 第二轮：带期望页码二分细化区间 {bisect_ranges}")
        _binary_observe_physical_pages(
            doc,
            total_pages=total_pages,
            ocr=ocr,
            scale=scale,
            observations=observations,
            candidates_by_physical=candidates_by_physical,
            logger=logger,
            should_stop=should_stop,
            expected_for=lambda physical: (
                max(1, physical - expected_offset) if expected_offset is not None and physical > expected_offset else (
                    physical - body_start_physical_page + 1 if physical >= body_start_physical_page else None
                )
            ),
            max_linear_span=max_linear_span,
            force_unknown_with_expected=True,
            ranges=bisect_ranges,
            learned_slots=learned_slots,
        )
    finally:
        doc.close()

    initial_offset = expected_offset if expected_offset is not None else body_start_physical_page - 1
    ocr_observed_page_count = len(candidates_by_physical)
    if logger:
        logger(f"[页码映射] PaddleOCR实际识别物理页数: {ocr_observed_page_count}")
    max_printed_page = max(total_pages, total_pages - initial_offset)

    # Filter with wider tolerance around initial_offset, without overwriting real OCR observation on body_start
    observations = _filter_consistent_observations(
        observations,
        body_start_physical_page=max(1, body_start_physical_page - 5),
        default_offset=initial_offset,
        max_printed_page=max_printed_page,
        total_pages=total_pages,
        logger=logger,
        pin_body_start=pin_body_start and (expected_offset is None),
    )
    valid_body_points = [
        (physical, printed)
        for physical, printed in observations.items()
        if printed is not None and printed >= 1
    ]
    if not valid_body_points:
        raise RuntimeError("Paddle OCR未能建立正文页码观测点")
    right_physical_page, right_printed_page = max(valid_body_points, key=lambda item: item[0])
    printed_candidates, segments = _fill_linear_candidates(observations, right_printed_page)
    pages: dict[str, int | None] = {}
    duplicates: dict[str, list[int]] = {}

    default_offset = _dominant_segment_offset(segments, initial_offset)

    for printed in range(1, right_printed_page + 1):
        cands = sorted(set(printed_candidates.get(printed, [])))
        if not cands:
            pages[str(printed)] = None
        else:
            # If multiple candidates exist, pick the one closest to printed + default_offset
            cands.sort(key=lambda phys: (abs((phys - printed) - default_offset), phys))
            pages[str(printed)] = cands[0]
            if len(cands) > 1:
                duplicates[str(printed)] = sorted(cands)

    front_repair = _repair_front_pages_by_first_stable_triple(
        pages,
        right_printed_page=right_printed_page,
        total_pages=total_pages,
        logger=logger,
    )
    if front_repair.get("enabled") and isinstance(front_repair.get("offset"), int):
        front_offset = int(front_repair["offset"])
        body_start_physical_page = max(1, front_offset + 1)
    else:
        body_start_physical_page = max(1, default_offset + 1)

    raw_missing_before_interp = [
        printed for printed in range(1, right_printed_page + 1) if pages.get(str(printed)) is None
    ]
    interpolated_count = _interpolate_missing_pages(
        pages,
        right_printed_page=right_printed_page,
        total_pages=total_pages,
        default_offset=default_offset,
    )
    if logger and interpolated_count:
        logger(f"[页码映射] 邻近二分锚点插值补齐无页码/插图页: {interpolated_count} 页")
    missing = [printed for printed in range(1, right_printed_page + 1) if pages.get(str(printed)) is None]

    data = {
        "version": 5,
        "mode": "llm_mid_anchor_paddle_bisect_ranges"
        if anchor_physical_page is not None and anchor_printed_page is not None
        else "paddle_bisect_all_physical",
        "anchor_physical_page": anchor_physical_page,
        "anchor_printed_page": anchor_printed_page,
        "bisect_ranges": bisect_ranges,
        "body_start_physical_page": body_start_physical_page,
        "right_anchor_physical_page": right_physical_page,
        "right_anchor_printed_page": right_printed_page,
        "default_offset": default_offset,
        "max_printed_page": max_printed_page,
        "max_linear_span": max_linear_span,
        "ocr_observed_page_count": ocr_observed_page_count,
        "front_repair": front_repair,
        "interpolated_count": interpolated_count,
        "unobserved_before_interpolation": raw_missing_before_interp,
        "ocr": ocr_info,
        "pages": pages,
        "missing": missing,
    }
    page_map_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    write_page_map_report(
        report_path,
        data,
        observations=observations,
        candidates_by_physical=candidates_by_physical,
        duplicates=duplicates,
        segments=segments,
    )
    return page_map_path, body_start_physical_page, default_offset


def write_page_map_report(
    path: Path,
    data: dict,
    *,
    observations: dict[int, int | None],
    candidates_by_physical: dict[str, list[dict[str, Any]]],
    duplicates: dict[str, list[int]],
    segments: list[dict[str, int]],
) -> None:
    ocr_info = data.get("ocr") or {}
    mode_names = {
        "llm_mid_anchor_paddle_bisect_ranges": "大模型中间页锚点 + PaddleOCR二分区间",
        "paddle_bisect_all_physical": "PaddleOCR全物理页二分观测",
    }
    region_names = {
        "bottom_center": "底部中央",
        "bottom_left": "左下",
        "bottom_right": "右下",
        "top_center": "顶部中央",
        "top_left": "左上",
        "top_right": "右上",
    }
    front_repair = data.get("front_repair") or {}
    if front_repair.get("enabled"):
        front_repair_text = (
            f"已启用，稳定起始印刷页={front_repair.get('stable_start_printed_page')}，"
            f"稳定起始物理页={front_repair.get('stable_start_physical_page')}，"
            f"偏移量={front_repair.get('offset')}，修整数量={front_repair.get('changed_count')}"
        )
    else:
        front_repair_text = f"未启用，原因={front_repair.get('reason', '无')}"
    lines = [
        "# 页码映射报告",
        "",
        f"- 建立方式: {mode_names.get(str(data.get('mode')), data.get('mode'))}",
        f"- 主体偏移量: {data.get('default_offset')}",
        f"- 正文起始物理页: {data.get('body_start_physical_page')}",
        f"- 右侧锚点: 物理页={data.get('right_anchor_physical_page')}，印刷页={data.get('right_anchor_printed_page')}",
        f"- OCR版本: {ocr_info.get('ocr_version')}",
        f"- 运行设备: {ocr_info.get('device')}",
        f"- 识别语言: {ocr_info.get('lang')}",
        f"- 裁剪区域: {', '.join(region_names.get(name, name) for name, _region, _weight in PAGE_NO_CROP_REGIONS)}",
        f"- OCR实际观测页数: {data.get('ocr_observed_page_count')}",
        f"- 前段修整: {front_repair_text}",
        f"- 线性区间数: {len(segments)}",
        f"- 邻近锚点插值补齐页数: {data.get('interpolated_count', 0)}",
        f"- 最终未映射印刷页数: {len(data.get('missing') or [])}",
        f"- 重复候选印刷页数: {len(duplicates)}",
        "",
        "## 最终未映射的印刷页",
    ]
    missing = data.get("missing") or []
    lines.extend([f"- {x}" for x in missing] if missing else ["- 无"])

    lines.extend(["", "## 重复候选页"])
    if duplicates:
        lines.extend([f"- 印刷页 {k}: 物理页 {', '.join(str(x) for x in v)}" for k, v in duplicates.items()])
    else:
        lines.append("- 无")

    lines.extend(["", "## 线性映射区间"])
    if segments:
        for item in segments:
            lines.append(
                f"- 印刷页 {item['from_printed']}-{item['to_printed']}: "
                f"物理页 {item['from_physical']}-{item['to_physical']}，偏移量={item['offset']}"
            )
    else:
        lines.append("- 无")

    lines.extend(["", "## OCR观测记录"])
    for physical_page in sorted(observations):
        printed_page = observations[physical_page]
        candidates = candidates_by_physical.get(str(physical_page)) or []
        candidate_text = "; ".join(
            f"印刷页={c.get('printed_page')}@区域={region_names.get(str(c.get('region')), c.get('region'))} "
            f"得分={c.get('score')} 文本={c.get('text')!r}"
            for c in candidates[:5]
        )
        lines.append(f"- 物理页 {physical_page}: 印刷页 {printed_page}；候选: {candidate_text or '无'}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_page_map(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_printed_page(page_map: dict, printed_page: int) -> int | None:
    pages = page_map.get("pages") or {}
    value = pages.get(str(printed_page))
    return int(value) if isinstance(value, int) else None


_BAND_RECTS: dict[str, tuple[float, float, float, float]] = {
    "TOP": (0.00, 0.00, 1.00, 0.12),
    "BOTTOM": (0.00, 0.88, 1.00, 1.00),
    "LEFT": (0.00, 0.08, 0.12, 0.92),
    "RIGHT": (0.88, 0.08, 1.00, 0.92),
}


def _extract_nums_from_text(raw_text: str, max_printed_page: int) -> list[tuple[int, float]]:
    """Extract plausible printed page-number candidates and base scores from a header/footer OCR box."""
    text = (raw_text or "").strip()
    if not text:
        return []
    out: list[tuple[int, float]] = []
    m_strict = STRICT_PAGE_NO_RE.match(text)
    if m_strict:
        val = int(m_strict.group(1))
        if 1 <= val <= max_printed_page:
            return [(val, 5.0)]
    m_compound = COMPOUND_PAGE_NO_RE.match(text)
    if m_compound:
        val = int(m_compound.group(1))
        if 1 <= val <= max_printed_page:
            return [(val, 4.8)]
    cleaned = _clean_header_footer_text(text)
    if not cleaned:
        return []
    m_strict2 = STRICT_PAGE_NO_RE.match(cleaned)
    if m_strict2 and len(text) <= 24:
        val = int(m_strict2.group(1))
        if 1 <= val <= max_printed_page:
            return [(val, 4.5)]
    if not _PROSE_HINT_RE.search(cleaned):
        for pat in (LEADING_HEADER_PAGE_RE, TRAILING_HEADER_PAGE_RE):
            m = pat.match(cleaned)
            if m:
                val = int(m.group(1))
                if 1 <= val <= max_printed_page:
                    out.append((val, 4.0))
    if not out and len(text) <= 14 and not re.search(r"[。？！?!，,；;：:]", text):
        for m in PAGE_NO_TOKEN_RE.finditer(cleaned):
            val = int(m.group(1))
            if 1 <= val <= max_printed_page:
                out.append((val, 2.5))
    return out


def _prepare_stitched_page_bands(
    page: fitz.Page,
    *,
    slots: tuple[str, ...],
    max_printed_page: int,
) -> tuple[list[tuple[int, str, float]] | None, np.ndarray | None, list[tuple[str, int, int]], bool]:
    """Return (native_cands, stitched_img, spans, is_horiz). native_cands is non-None if native text succeeded."""
    rect = page.rect
    scale = normalized_scale(page, TARGET_PAGENO_LONG_SIDE)
    candidates: dict[tuple[int, str], float] = {}
    bx0, by0, bx1, by1 = detect_content_bbox_norm(page)
    bw = max(0.2, bx1 - bx0)
    bh = max(0.2, by1 - by0)
    slot_rects: dict[str, tuple[float, float, float, float]] = {
        "TOP": (bx0, by0, bx1, min(1.0, by0 + bh * 0.14)),
        "BOTTOM": (bx0, max(0.0, by1 - bh * 0.14), bx1, by1),
        "LEFT": (bx0, by0 + bh * 0.06, min(1.0, bx0 + bw * 0.14), by1 - bh * 0.06),
        "RIGHT": (max(0.0, bx1 - bw * 0.14), by0 + bh * 0.06, bx1, by1 - bh * 0.06),
    }

    for slot in slots:
        x0, y0, x1, y1 = slot_rects.get(slot, _BAND_RECTS[slot])
        clip = fitz.Rect(
            rect.x0 + rect.width * x0,
            rect.y0 + rect.height * y0,
            rect.x0 + rect.width * x1,
            rect.y0 + rect.height * y1,
        )
        try:
            words = page.get_text("words", clip=clip) or []
        except Exception:
            words = []
        if words:
            grouped: dict[tuple[int, int], list[tuple[float, str]]] = defaultdict(list)
            for w in words:
                if len(w) >= 7 and str(w[4]).strip():
                    grouped[(int(w[5]), int(w[6]))].append((float(w[0]), str(w[4]).strip()))
            for items in grouped.values():
                items.sort(key=lambda t: t[0])
                line_text = " ".join(t[1] for t in items).strip()
                for val, sc in _extract_nums_from_text(line_text, max_printed_page):
                    key = (val, slot)
                    if sc > candidates.get(key, 0.0):
                        candidates[key] = sc
    if candidates:
        native = sorted(((v, s, sc) for (v, s), sc in candidates.items()), key=lambda x: (-x[2], x[0]))[:8]
        return native, None, [], True

    band_arrays: list[tuple[str, np.ndarray]] = []
    for slot in slots:
        x0, y0, x1, y1 = slot_rects.get(slot, _BAND_RECTS[slot])
        clip = fitz.Rect(
            rect.x0 + rect.width * x0,
            rect.y0 + rect.height * y0,
            rect.x0 + rect.width * x1,
            rect.y0 + rect.height * y1,
        )
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
        band_arrays.append((slot, _pixmap_to_array(pix)))

    if not band_arrays:
        return [], None, [], True

    gap = 16
    is_horizontal_bands = all(s in ("TOP", "BOTTOM") for s, _ in band_arrays)
    if len(band_arrays) == 1:
        stitched = band_arrays[0][1]
        spans = [(band_arrays[0][0], 0, stitched.shape[0] if is_horizontal_bands else stitched.shape[1])]
    elif is_horizontal_bands:
        max_w = max(arr.shape[1] for _, arr in band_arrays)
        total_h = sum(arr.shape[0] for _, arr in band_arrays) + gap * (len(band_arrays) - 1)
        stitched = np.full((total_h, max_w, 3), 255, dtype=np.uint8)
        spans = []
        y = 0
        for slot, arr in band_arrays:
            h, w = arr.shape[:2]
            stitched[y : y + h, :w] = arr
            spans.append((slot, y, y + h))
            y += h + gap
    else:
        max_h = max(arr.shape[0] for _, arr in band_arrays)
        total_w = sum(arr.shape[1] for _, arr in band_arrays) + gap * (len(band_arrays) - 1)
        stitched = np.full((max_h, total_w, 3), 255, dtype=np.uint8)
        spans = []
        x = 0
        for slot, arr in band_arrays:
            h, w = arr.shape[:2]
            stitched[:h, x : x + w] = arr
            spans.append((slot, x, x + w))
            x += w + gap
    return None, stitched, spans, is_horizontal_bands


def _parse_stitched_entries(
    entries: list[dict[str, Any]],
    spans: list[tuple[str, int, int]],
    is_horizontal_bands: bool,
    max_printed_page: int,
    gap: int = 16,
) -> list[tuple[int, str, float]]:
    if not spans:
        return []
    candidates: dict[tuple[int, str], float] = {}
    for entry in entries:
        box = entry.get("box")
        slot_hit = spans[0][0]
        if box is not None:
            b = np.array(box, dtype=float)
            coord = (
                float(b[:, 1].mean() if b.ndim == 2 else (b[1] + b[3]) / 2.0)
                if is_horizontal_bands
                else float(b[:, 0].mean() if b.ndim == 2 else (b[0] + b[2]) / 2.0)
            )
            for sname, s0, s1 in spans:
                if s0 - gap <= coord <= s1 + gap:
                    slot_hit = sname
                    break
        ocr_conf = float(entry.get("score") or 1.0)
        for val, base_sc in _extract_nums_from_text(str(entry.get("text") or ""), max_printed_page):
            sc = base_sc + ocr_conf
            key = (val, slot_hit)
            if sc > candidates.get(key, 0.0):
                candidates[key] = sc
    return sorted(((v, s, sc) for (v, s), sc in candidates.items()), key=lambda x: (-x[2], x[0]))[:8]


def _extract_pages_candidates_stitched(
    doc: fitz.Document,
    page_nos: list[int],
    *,
    ocr,
    slots: tuple[str, ...],
    max_printed_page: int,
    max_stitch_dim: int = 2400,
    gap: int = 16,
) -> dict[int, list[tuple[int, str, float]]]:
    """Pack multiple pages' narrow bands into pixel-bounded stitched sheet(s) -> 1 OCR call per sheet."""
    results: dict[int, list[tuple[int, str, float]]] = {}
    pending: list[tuple[int, np.ndarray, list[tuple[str, int, int]], bool]] = []
    for pno in page_nos:
        native, stitched, spans, is_horiz = _prepare_stitched_page_bands(
            doc.load_page(pno - 1), slots=slots, max_printed_page=max_printed_page
        )
        if native is not None:
            results[pno] = native
        elif stitched is not None:
            pending.append((pno, stitched, spans, is_horiz))

    if not pending:
        return results

    # Group pending strips dynamically by pixel budget (never hardcode a fixed page count)
    sheets: list[list[tuple[int, np.ndarray, list[tuple[str, int, int]], bool]]] = []
    cur_sheet: list[tuple[int, np.ndarray, list[tuple[str, int, int]], bool]] = []
    cur_dim = 0
    for item in pending:
        _pno, arr, _spans, is_horiz = item
        strip_dim = arr.shape[0] if is_horiz else arr.shape[1]
        added = strip_dim if not cur_sheet else (gap + strip_dim)
        if cur_sheet and (cur_dim + added) > max_stitch_dim:
            sheets.append(cur_sheet)
            cur_sheet = [item]
            cur_dim = strip_dim
        else:
            cur_sheet.append(item)
            cur_dim += added
    if cur_sheet:
        sheets.append(cur_sheet)

    for sheet in sheets:
        is_horiz = sheet[0][3]
        if len(sheet) == 1:
            pno, arr, spans, _ = sheet[0]
            results[pno] = _parse_stitched_entries(_ocr_array_entries(arr, ocr), spans, is_horiz, max_printed_page)
            continue

        if is_horiz:
            max_w = max(item[1].shape[1] for item in sheet)
            total_h = sum(item[1].shape[0] for item in sheet) + gap * (len(sheet) - 1)
            canvas = np.full((total_h, max_w, 3), 255, dtype=np.uint8)
            sheet_index: list[tuple[int, int, int, list[tuple[str, int, int]]]] = []
            y = 0
            for pno, arr, sub_spans, _ in sheet:
                h, w = arr.shape[:2]
                canvas[y : y + h, :w] = arr
                sheet_index.append((pno, y, y + h, sub_spans))
                y += h + gap
        else:
            max_h = max(item[1].shape[0] for item in sheet)
            total_w = sum(item[1].shape[1] for item in sheet) + gap * (len(sheet) - 1)
            canvas = np.full((max_h, total_w, 3), 255, dtype=np.uint8)
            sheet_index = []
            x = 0
            for pno, arr, sub_spans, _ in sheet:
                h, w = arr.shape[:2]
                canvas[:h, x : x + w] = arr
                sheet_index.append((pno, x, x + w, sub_spans))
                x += w + gap

        entries = _ocr_array_entries(canvas, ocr)
        per_page_entries: dict[int, list[dict[str, Any]]] = {pno: [] for pno, *_ in sheet_index}
        for entry in entries:
            box = entry.get("box")
            if box is None:
                continue
            b = np.array(box, dtype=float)
            coord = (
                float(b[:, 1].mean() if b.ndim == 2 else (b[1] + b[3]) / 2.0)
                if is_horiz
                else float(b[:, 0].mean() if b.ndim == 2 else (b[0] + b[2]) / 2.0)
            )
            for pno, s0, s1, _sub in sheet_index:
                if (s0 - gap * 0.5) <= coord <= (s1 + gap * 0.5):
                    # Shift box coordinate into local strip frame for sub_span lookup
                    local_entry = dict(entry)
                    if b.ndim == 2:
                        b_loc = b.copy()
                        if is_horiz:
                            b_loc[:, 1] -= s0
                        else:
                            b_loc[:, 0] -= s0
                        local_entry["box"] = b_loc
                    else:
                        b_loc = b.copy()
                        if is_horiz:
                            b_loc[1] -= s0
                            b_loc[3] -= s0
                        else:
                            b_loc[0] -= s0
                            b_loc[2] -= s0
                        local_entry["box"] = b_loc
                    per_page_entries[pno].append(local_entry)
                    break

        for pno, _s0, _s1, sub_spans in sheet_index:
            results[pno] = _parse_stitched_entries(per_page_entries[pno], sub_spans, is_horiz, max_printed_page)
    return results


def _extract_page_candidates_fast(
    page: fitz.Page,
    *,
    ocr,
    slots: tuple[str, ...] = ("TOP", "BOTTOM"),
    max_printed_page: int = 4000,
) -> list[tuple[int, str, float]]:
    """Single-call stitched band OCR returning deduplicated (printed_num, slot, score) candidates."""
    native, stitched, spans, is_horiz = _prepare_stitched_page_bands(page, slots=slots, max_printed_page=max_printed_page)
    if native is not None:
        return native
    if stitched is None:
        return []
    return _parse_stitched_entries(_ocr_array_entries(stitched, ocr), spans, is_horiz, max_printed_page)


def detect_multivolume_skeleton(
    *,
    pdf_path: Path,
    total_pages: int,
    ocr,
    scale: float,
    logger: Logger | None = None,
    min_volume_pages: int = 25,
) -> dict[str, Any]:
    """Multi-candidate 3-page resonance + slot learning to detect volumes & missing-page gaps fast."""
    del scale, min_volume_pages
    if ocr is None or total_pages < 40:
        return {"is_multivolume": False, "volumes": [], "learned_slots": ("TOP", "BOTTOM"), "missing_warnings": [], "observed_pages": 0}

    doc = fitz.open(pdf_path)
    try:
        cand_cache: dict[tuple[int, tuple[str, ...]], list[tuple[int, str, float]]] = {}

        def _get_cands(phys: int, slots: tuple[str, ...]) -> list[tuple[int, str, float]]:
            key = (phys, slots)
            if key in cand_cache:
                return cand_cache[key]
            if not (1 <= phys <= total_pages):
                return []
            res = _extract_page_candidates_fast(
                doc.load_page(phys - 1),
                ocr=ocr,
                slots=slots,
                max_printed_page=total_pages + 500,
            )
            cand_cache[key] = res
            return res

        def _warm_clusters(cluster_centers: list[int], slots: tuple[str, ...]) -> None:
            to_fetch: list[int] = []
            seen_p: set[int] = set()
            for c in cluster_centers:
                for pno in (c - 2, c, c + 2):
                    if 1 <= pno <= total_pages and pno not in seen_p and (pno, slots) not in cand_cache:
                        seen_p.add(pno)
                        to_fetch.append(pno)
            if to_fetch:
                batch_res = _extract_pages_candidates_stitched(
                    doc, to_fetch, ocr=ocr, slots=slots, max_printed_page=total_pages + 500
                )
                for pno, res in batch_res.items():
                    cand_cache[(pno, slots)] = res

        def _probe_cluster(center: int, slots: tuple[str, ...]) -> tuple[tuple[int, int, str, int] | None, tuple[int, int, str, int] | None]:
            """Return (forward_hit, reverse_hit) as (center_phys, offset_or_sum, slot_family, votes)."""
            probe_pages = [p for p in (center - 2, center, center + 2) if 1 <= p <= total_pages]
            if len(probe_pages) < 2:
                return None, None
            fwd_votes: dict[tuple[int, str], list[tuple[int, float]]] = defaultdict(list)
            rev_votes: dict[tuple[int, str], list[tuple[int, float]]] = defaultdict(list)
            for p in probe_pages:
                seen_fwd: set[tuple[int, str]] = set()
                seen_rev: set[tuple[int, str]] = set()
                for val, slot, sc in _get_cands(p, slots):
                    fam = "SIDE" if slot in ("LEFT", "RIGHT") else slot
                    kf = (p - val, fam)
                    if kf not in seen_fwd:
                        seen_fwd.add(kf)
                        fwd_votes[kf].append((p, sc))
                    kr = (p + val, fam)
                    if kr not in seen_rev:
                        seen_rev.add(kr)
                        rev_votes[kr].append((p, sc))

            def _best(votes_map: dict[tuple[int, str], list[tuple[int, float]]]) -> tuple[int, int, str, int] | None:
                best_k = None
                best_s = (-1, -1.0)
                for k, hits in votes_map.items():
                    if len(hits) >= 2:
                        rank = (len(hits), sum(sc for _, sc in hits))
                        if rank > best_s:
                            best_s = rank
                            best_k = k
                if best_k is None:
                    return None
                return center, best_k[0], best_k[1], len(votes_map[best_k])

            return _best(fwd_votes), _best(rev_votes)

        step = min(max(45, total_pages // 8), 80)
        centers: list[int] = []
        p = min(35, max(12, total_pages // 12))
        while p < total_pages - 8:
            centers.append(p)
            p += step
        centers.append(max(1, total_pages - 10))

        # Pass 1: warm first 3 clusters with TOP+BOTTOM in one GPU batch to lock slot, then batch-warm the rest
        active_slots: tuple[str, ...] = ("TOP", "BOTTOM")
        clusters: list[tuple[int, int, str, int]] = []
        rev_clusters: list[tuple[int, int, str, int]] = []
        slot_votes: dict[str, int] = defaultdict(int)
        head_n = min(3, len(centers))
        _warm_clusters(centers[:head_n], active_slots)
        for c in centers[:head_n]:
            fwd_hit, rev_hit = _probe_cluster(c, active_slots)
            if fwd_hit is not None:
                clusters.append(fwd_hit)
                slot_votes[fwd_hit[2]] += fwd_hit[3]
            if rev_hit is not None:
                rev_clusters.append(rev_hit)
        if sum(slot_votes.values()) >= 6:
            top_fam, top_cnt = max(slot_votes.items(), key=lambda kv: kv[1])
            if top_cnt >= 0.85 * sum(slot_votes.values()) and top_fam in ("TOP", "BOTTOM"):
                active_slots = (top_fam,)
        if head_n < len(centers):
            _warm_clusters(centers[head_n:], active_slots)
            for c in centers[head_n:]:
                fwd_hit, rev_hit = _probe_cluster(c, active_slots)
                if fwd_hit is not None:
                    clusters.append(fwd_hit)
                    slot_votes[fwd_hit[2]] += fwd_hit[3]
                if rev_hit is not None:
                    rev_clusters.append(rev_hit)

        # Fallback: if TOP+BOTTOM failed to find >= 2 forward/reverse clusters, batch-warm LEFT+RIGHT side bands
        if len(clusters) < 2 and len(rev_clusters) < 2:
            active_slots = ("LEFT", "RIGHT")
            clusters = []
            rev_clusters = []
            slot_votes.clear()
            _warm_clusters(centers, active_slots)
            for c in centers:
                fwd_hit, rev_hit = _probe_cluster(c, active_slots)
                if fwd_hit is not None:
                    clusters.append(fwd_hit)
                    slot_votes[fwd_hit[2]] += fwd_hit[3]
                if rev_hit is not None:
                    rev_clusters.append(rev_hit)

        learned_slots = active_slots
        if logger and slot_votes:
            logger(f"[页码槽位学习] 锁定槽位={learned_slots}, 共鸣簇={len(clusters)}/{len(centers)}, 观测={len(cand_cache)}页")

        if len(rev_clusters) >= 2 and len(rev_clusters) > len(clusters):
            if logger:
                logger(f"[倒序拦截] 检测到页码随物理页递减 (倒序共鸣簇={len(rev_clusters)}/{len(centers)})")
            return {
                "is_multivolume": False,
                "is_reversed": True,
                "volumes": [],
                "learned_slots": learned_slots,
                "missing_warnings": [],
                "observed_pages": len(cand_cache),
            }

        if len(clusters) < 2:
            return {
                "is_multivolume": False,
                "is_reversed": False,
                "volumes": [],
                "learned_slots": learned_slots,
                "missing_warnings": [],
                "observed_pages": len(cand_cache),
            }

        # Group consecutive clusters with same offset (within +/-1)
        groups: list[dict[str, int]] = []
        for c_phys, off, _fam, _v in clusters:
            prt = c_phys - off
            if groups and abs(groups[-1]["offset"] - off) <= 1:
                groups[-1]["last_phys"] = c_phys
                groups[-1]["last_prt"] = prt
            else:
                groups.append({
                    "first_phys": c_phys,
                    "last_phys": c_phys,
                    "first_prt": prt,
                    "last_prt": prt,
                    "offset": off,
                })

        if len(groups) == 1 and groups[0]["offset"] <= 55:
            return {
                "is_multivolume": False,
                "volumes": [],
                "single_offset": int(groups[0]["offset"]),
                "learned_slots": learned_slots,
                "missing_warnings": [],
                "observed_pages": len(cand_cache),
            }

        # Distinguish missing-page shifts vs true volume resets
        missing_warnings: list[str] = []
        vol_groups: list[dict[str, int]] = [groups[0]]
        for grp in groups[1:]:
            prev = vol_groups[-1]
            if grp["first_prt"] < prev["last_prt"]:
                # True printed-page reset -> new volume!
                vol_groups.append(grp)
            else:
                delta_off = grp["offset"] - prev["offset"]
                if delta_off < 0:
                    missing_warnings.append(
                        f"物理页 {prev['last_phys']}-{grp['first_phys']} 之间疑似缺页约 {-delta_off} 页"
                    )
                prev["last_phys"] = grp["last_phys"]
                prev["last_prt"] = grp["last_prt"]

        if len(vol_groups) < 2:
            if logger:
                for w in missing_warnings:
                    logger(f"[页码预检提示] {w}")
            return {
                "is_multivolume": False,
                "volumes": [],
                "single_offset": int(vol_groups[0]["offset"]),
                "learned_slots": learned_slots,
                "missing_warnings": missing_warnings,
                "observed_pages": len(cand_cache),
            }

        # Pin exact short gap before each volume's true_body_start = offset + 1
        volumes: list[dict[str, int]] = []
        for idx, vg in enumerate(vol_groups):
            off = vg["offset"]
            body_start = max(1, min(total_pages, off + 1))
            if idx == 0:
                gap_start = 1
                gap_end = max(0, body_start - 1)
            else:
                prev_off = vol_groups[idx - 1]["offset"]
                # Walk backward from body_start - 1 (up to 25 pages) using learned_slots to find prev volume's last body page
                prev_end = max(volumes[-1]["body_start"], body_start - 15)
                found_prev = False
                for probe_p in range(body_start - 1, max(volumes[-1]["body_start"], body_start - 26), -1):
                    cands = _get_cands(probe_p, learned_slots)
                    if any(abs((probe_p - val) - prev_off) <= 1 for val, _s, _sc in cands):
                        prev_end = probe_p
                        found_prev = True
                        break
                if found_prev:
                    volumes[-1]["body_end"] = prev_end
                    volumes[-1]["prt_end"] = max(1, prev_end - prev_off)
                gap_start = prev_end + 1
                gap_end = max(gap_start - 1, body_start - 1)

            body_end = total_pages if idx == len(vol_groups) - 1 else max(body_start, vol_groups[idx + 1]["offset"] - 1)
            volumes.append({
                "volume_id": idx + 1,
                "gap_start": gap_start,
                "gap_end": gap_end,
                "body_start": body_start,
                "body_end": body_end,
                "prt_start": 1,
                "prt_end": max(1, body_end - off),
                "offset": off,
            })

        if logger:
            for w in missing_warnings:
                logger(f"[页码预检提示] {w}")
            logger(f"[多册检测] 检测到 {len(volumes)} 册合订本（槽位={learned_slots}, 共观测 {len(cand_cache)} 页）")
            for v in volumes:
                logger(
                    f"  第{v['volume_id']}册: 断层={v['gap_start']}-{v['gap_end']}, "
                    f"正文={v['body_start']}-{v['body_end']} (印刷页 {v['prt_start']}-{v['prt_end']}, offset={v['offset']})"
                )

        return {
            "is_multivolume": True,
            "volumes": volumes,
            "learned_slots": learned_slots,
            "missing_warnings": missing_warnings,
            "observed_pages": len(cand_cache),
        }
    finally:
        doc.close()


def detect_reading_order(
    pdf_path: Path,
    ocr,
    *,
    logger: Logger | None = None,
) -> tuple[bool, bool]:
    """Auto-detect (rtl_spread, reverse_order) from page-number order on a few middle sample pages."""
    if ocr is None:
        return False, False
    doc = fitz.open(pdf_path)
    try:
        n = doc.page_count
        if n < 6:
            return False, False
        spread_idxs = [
            i for i in range(n)
            if (float(doc.load_page(i).rect.width) / max(1.0, float(doc.load_page(i).rect.height))) >= 1.15
        ]
        has_spreads = len(spread_idxs) >= max(2, int(n * 0.15))

        rtl_votes = 0
        ltr_votes = 0
        rev_votes = 0
        fwd_votes = 0

        if has_spreads:
            sample_idxs = sorted({spread_idxs[len(spread_idxs) // 3], spread_idxs[len(spread_idxs) // 2], spread_idxs[(2 * len(spread_idxs)) // 3]})
            spread_vals: list[tuple[int, int]] = []
            for idx in sample_idxs:
                pg = doc.load_page(idx)
                r = pg.rect
                mid_x = (r.x0 + r.x1) / 2.0
                tmp = fitz.open()
                try:
                    tmp.insert_pdf(doc, from_page=idx, to_page=idx)
                    tmp[0].set_cropbox(fitz.Rect(r.x0, r.y0, mid_x, r.y1))
                    left_cands = _extract_page_candidates_fast(tmp[0], ocr=ocr, slots=("TOP", "BOTTOM"), max_printed_page=n * 2 + 500)
                    tmp.insert_pdf(doc, from_page=idx, to_page=idx)
                    tmp[1].set_cropbox(fitz.Rect(mid_x, r.y0, r.x1, r.y1))
                    right_cands = _extract_page_candidates_fast(tmp[1], ocr=ocr, slots=("TOP", "BOTTOM"), max_printed_page=n * 2 + 500)
                finally:
                    tmp.close()
                left_nums = {v for v, _s, _sc in left_cands[:4]}
                right_nums = {v for v, _s, _sc in right_cands[:4]}
                matched_rtl = [lv for lv in left_nums if (lv - 1) in right_nums]
                matched_ltr = [lv for lv in left_nums if (lv + 1) in right_nums]
                if matched_rtl and not matched_ltr:
                    rtl_votes += 1
                    spread_vals.append((idx + 1, min(matched_rtl)))
                elif matched_ltr and not matched_rtl:
                    ltr_votes += 1
                    spread_vals.append((idx + 1, min(matched_ltr)))
            if len(spread_vals) >= 2:
                if spread_vals[-1][1] < spread_vals[0][1]:
                    rev_votes += 2
                elif spread_vals[-1][1] > spread_vals[0][1]:
                    fwd_votes += 2
        else:
            # Check slope -1 (p + val == const) vs slope +1 (p - val == const) on 2 middle clusters
            for center in sorted({max(3, n // 3), max(3, (2 * n) // 3)}):
                p_list = [p for p in (center - 2, center, center + 2) if 1 <= p <= n]
                c_by_p = {
                    p: _extract_page_candidates_fast(doc.load_page(p - 1), ocr=ocr, slots=("TOP", "BOTTOM"), max_printed_page=n + 500)
                    for p in p_list
                }
                fwd_cnt: dict[int, int] = defaultdict(int)
                rev_cnt: dict[int, int] = defaultdict(int)
                for p, cands in c_by_p.items():
                    for val in {v for v, _s, _sc in cands[:5]}:
                        fwd_cnt[p - val] += 1
                        rev_cnt[p + val] += 1
                if max(rev_cnt.values(), default=0) >= 2 and max(rev_cnt.values(), default=0) > max(fwd_cnt.values(), default=0):
                    rev_votes += 1
                elif max(fwd_cnt.values(), default=0) >= 2:
                    fwd_votes += 1

        rtl_spread = rtl_votes >= 2 and rtl_votes > ltr_votes
        reverse_order = rev_votes >= 2 and rev_votes > fwd_votes
        if logger and (rtl_spread or reverse_order):
            logger(f"[读向探测] 自动检测到特殊读向: rtl_spread={rtl_spread}, reverse_order={reverse_order}")
        return rtl_spread, reverse_order
    finally:
        doc.close()
