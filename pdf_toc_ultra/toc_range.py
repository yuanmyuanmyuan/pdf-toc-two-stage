from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_ultra.llm_client import build_toc_start_prompt, extract_toc_start_page
from pdf_toc_ultra.toc_scan import keep_first_candidates_per_consecutive_run, scan_toc_candidate_pages


def narrow_toc_range(
    *,
    pdf_path: Path,
    range_start_page: int,
    range_end_page: int,
    work_dir: Path,
    ocr,
    scale: float,
    call_llm: Callable[[str, str, list[Path]], str],
    mode: str = "auto",
    direct_max_pages: int = 24,
    save_candidate_png: Callable[[fitz.Page, float, int, Path], None] | None = None,
    logger: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    front_page_texts: dict[int, str] | None = None,
) -> dict[str, object]:
    """Optional sub-step to narrow a pre-body/gap physical range [range_start_page, range_end_page] before S1."""
    start_p = max(1, int(range_start_page))
    end_p = max(start_p, int(range_end_page))
    span = end_p - start_p + 1
    norm_mode = (mode or "auto").strip().lower()

    if norm_mode == "direct" or (norm_mode == "auto" and span <= max(1, int(direct_max_pages))):
        if logger:
            logger(f"[目录范围] 直通模式 ({norm_mode}, {span}页): pages={start_p}-{end_p}")
        return {
            "toc_start_page": start_p,
            "toc_end_page": end_p,
            "mode_used": "direct",
            "candidate_rows": [],
            "all_candidate_physical_pages": [],
            "candidate_physical_pages": [],
            "fallback_reason": "",
        }

    all_rows = scan_toc_candidate_pages(
        pdf_path=pdf_path,
        ocr=ocr,
        scale=scale,
        search_end_idx=end_p - 1,
        profile=None,
        logger=logger,
        should_stop=should_stop,
        front_page_texts=front_page_texts,
    )
    candidate_rows = [row for row in all_rows if int(row["physical_page"]) >= start_p]
    all_candidate_physical_pages = [int(row["physical_page"]) for row in candidate_rows]
    selected_candidate_rows = (
        keep_first_candidates_per_consecutive_run(candidate_rows, keep_count=3)
        if len(candidate_rows) > 6
        else candidate_rows
    )
    candidate_physical_pages = [int(row["physical_page"]) for row in selected_candidate_rows]
    if logger:
        logger(f"[目录候选] 规则命中={all_candidate_physical_pages}")
        logger(f"[目录候选] 送往大模型={candidate_physical_pages}")

    if not candidate_physical_pages:
        reason = f"区间 {start_p}-{end_p} 内没有页面命中目录候选规则"
        return {
            "toc_start_page": start_p,
            "toc_end_page": end_p,
            "mode_used": "fallback_direct",
            "candidate_rows": candidate_rows,
            "all_candidate_physical_pages": all_candidate_physical_pages,
            "candidate_physical_pages": [],
            "fallback_reason": reason,
        }

    candidate_images: list[Path] = []
    d = fitz.open(pdf_path)
    try:
        for pno in candidate_physical_pages:
            out_png = work_dir / f"toc_start_candidate_{pno:04d}.png"
            pg = d.load_page(pno - 1)
            if save_candidate_png is not None:
                save_candidate_png(pg, scale, pno, out_png)
            else:
                pg.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).save(out_png)
            candidate_images.append(out_png)
    finally:
        d.close()

    toc_start_reply = call_llm("目录首页判断", build_toc_start_prompt(candidate_physical_pages), candidate_images)
    toc_start_physical = extract_toc_start_page(toc_start_reply, candidate_physical_pages)
    (work_dir / "toc_start_candidates.json").write_text(
        json.dumps(
            {
                "候选物理页": all_candidate_physical_pages,
                "送往大模型物理页": candidate_physical_pages,
                "大模型选择结果": toc_start_physical,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if toc_start_physical is None:
        reason = "目录首页判断模型返回 NONE，未能从规则候选页中确认目录首页"
        return {
            "toc_start_page": start_p,
            "toc_end_page": end_p,
            "mode_used": "fallback_direct",
            "candidate_rows": candidate_rows,
            "all_candidate_physical_pages": all_candidate_physical_pages,
            "candidate_physical_pages": candidate_physical_pages,
            "fallback_reason": reason,
        }

    toc_end_page = end_p
    last_cand_phys = max(all_candidate_physical_pages)
    if last_cand_phys + 2 <= end_p and last_cand_phys >= toc_start_physical:
        toc_end_page = min(toc_end_page, last_cand_phys + 1)

    return {
        "toc_start_page": toc_start_physical,
        "toc_end_page": toc_end_page,
        "mode_used": "narrow",
        "candidate_rows": candidate_rows,
        "all_candidate_physical_pages": all_candidate_physical_pages,
        "candidate_physical_pages": candidate_physical_pages,
        "fallback_reason": "",
    }
