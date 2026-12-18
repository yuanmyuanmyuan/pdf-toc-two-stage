from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_ultra.attachments import pdf_page_count, toc_item_stats
from pdf_toc_ultra.models import BookSpec, RenderProfile, VolumeSpec
from pdf_toc_ultra.ocr_runtime import FAST_OCR_SCALE
from pdf_toc_ultra.page_map import (
    build_page_map,
    detect_multivolume_skeleton,
    recognize_printed_page_no,
)
from pdf_toc_ultra.pdf_normalizer import (
    TARGET_TOC_LONG_SIDE,
    check_pdf_safety,
    detect_2up_spread_pdf,
    detect_vertical_text_pdf,
)


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]


def default_toc_threshold(total_pages: int) -> int:
    return 10 if total_pages < 200 else 20


def run_triage(
    pdf_path: Path,
    work_dir: Path,
    ocr: Any,
    *,
    force: bool = False,
    toc_threshold: int | None = None,
    scale: float = FAST_OCR_SCALE,
    max_toc_pages: int = 32,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
) -> BookSpec:
    """Stage 1 (0 API tokens): filter unsupported PDFs and build standardized BookSpec + PageMap."""
    log = logger or (lambda _m: None)
    work_dir.mkdir(parents=True, exist_ok=True)
    spec_path = work_dir / "book_spec.json"
    render_profile = RenderProfile(max_long_side=int(TARGET_TOC_LONG_SIDE), max_width=1400, scale=float(scale))

    def _reject(reason: str, total_pages: int = 0, toc_count: int = 0, numeric_toc_count: int = 0, threshold: int = 20) -> BookSpec:
        spec = BookSpec(
            pdf_path=str(pdf_path),
            total_pages=total_pages,
            status="REJECT",
            reason=reason,
            render_profile=render_profile,
            toc_count=toc_count,
            numeric_toc_count=numeric_toc_count,
            toc_threshold=threshold,
        )
        spec.save(spec_path)
        return spec

    total_pages = pdf_page_count(pdf_path)
    threshold = toc_threshold if toc_threshold is not None else default_toc_threshold(total_pages)
    toc_count, numeric_toc_count = toc_item_stats(pdf_path)

    mostly_numeric = numeric_toc_count >= threshold and numeric_toc_count / max(1, toc_count) >= 0.8
    if not force and toc_count > 0 and not mostly_numeric:
        spec = BookSpec(
            pdf_path=str(pdf_path),
            total_pages=total_pages,
            status="SKIP",
            reason=f"已有正常目录({toc_count}条)",
            render_profile=render_profile,
            toc_count=toc_count,
            numeric_toc_count=numeric_toc_count,
            toc_threshold=threshold,
        )
        spec.save(spec_path)
        return spec

    if total_pages < 7:
        return _reject("PDF页数过少(<7页)", total_pages, toc_count, numeric_toc_count, threshold)

    ok_safe, safe_reason, _ = check_pdf_safety(pdf_path)
    if not ok_safe:
        return _reject(f"安全保险拦截: {safe_reason}", total_pages, toc_count, numeric_toc_count, threshold)

    if detect_vertical_text_pdf(pdf_path):
        return _reject("入口预检拦截: 暂不支持竖排排版书籍", total_pages, toc_count, numeric_toc_count, threshold)

    if detect_2up_spread_pdf(pdf_path):
        return _reject("入口预检拦截: 暂不支持双排宽页扫描书籍", total_pages, toc_count, numeric_toc_count, threshold)

    if should_stop and should_stop():
        raise RuntimeError("用户请求停止")

    mv_info = detect_multivolume_skeleton(
        pdf_path=pdf_path,
        total_pages=total_pages,
        ocr=ocr,
        scale=scale,
        logger=log,
    )
    if mv_info.get("is_reversed"):
        return _reject("入口预检拦截: 暂不支持倒序排版书籍", total_pages, toc_count, numeric_toc_count, threshold)

    learned_slots = tuple(mv_info.get("learned_slots") or ("TOP", "BOTTOM"))
    log(f"[版式画像] 横排正常顺序, 槽位={learned_slots}")

    if mv_info.get("is_multivolume"):
        raw_vols = list(mv_info.get("volumes") or [])
        volumes: list[VolumeSpec] = []
        for idx, vol in enumerate(raw_vols, 1):
            g_start = int(vol["gap_start"])
            g_end = int(vol["gap_end"])
            b_start = int(vol["body_start"])
            b_end = int(vol["body_end"])
            offset = int(vol["offset"])
            toc_len = max(0, g_end - g_start + 1)
            if toc_len > max_toc_pages:
                return _reject(
                    f"第{idx}册目录断层过长({toc_len}页>{max_toc_pages}页)",
                    total_pages,
                    toc_count,
                    numeric_toc_count,
                    threshold,
                )
            volumes.append(
                VolumeSpec(
                    volume_index=idx,
                    toc_start=g_start,
                    toc_end=g_end,
                    body_start=b_start,
                    body_end=b_end,
                    anchor_offset=offset,
                )
            )
        pm_data = {"mode": "multivolume", "volumes": raw_vols}
        (work_dir / "page_map.json").write_text(json.dumps(pm_data, ensure_ascii=False, indent=2), encoding="utf-8")
        spec = BookSpec(
            pdf_path=str(pdf_path),
            total_pages=total_pages,
            status="PASS",
            reason=f"多册合订本({len(volumes)}册)",
            is_multivolume=True,
            learned_slots=learned_slots,
            render_profile=render_profile,
            volumes=volumes,
            page_map_file="page_map.json",
            page_map_data=pm_data,
            toc_count=toc_count,
            numeric_toc_count=numeric_toc_count,
            toc_threshold=threshold,
        )
        spec.save(spec_path)
        return spec

    # Single-volume: reuse skeleton anchor or probe +/-6 pages locally
    mid_physical = max(4, min(total_pages - 3, total_pages // 2))
    mid_printed: int | None = None
    single_off = mv_info.get("single_offset")
    if isinstance(single_off, int):
        cand_mid = mid_physical - single_off
        if 1 <= cand_mid <= total_pages + 500:
            mid_printed = cand_mid
            log(f"[页码映射] 复用单册骨架共振锚点: 物理页 {mid_physical} -> 印刷页 {mid_printed} (offset={single_off})")

    if mid_printed is None and ocr is not None:
        local_hits: list[tuple[int, int, float]] = []
        d = fitz.open(pdf_path)
        try:
            for delta in (-6, -3, 0, 3, 6):
                cand_phys = mid_physical + delta
                if not (1 <= cand_phys <= total_pages):
                    continue
                val, sc, _src = recognize_printed_page_no(
                    d.load_page(cand_phys - 1),
                    ocr,
                    scale,
                    cand_phys,
                    allowed_slots=learned_slots,
                )
                if val is not None and 1 <= val <= total_pages + 500:
                    local_hits.append((cand_phys, int(val), float(sc)))
        finally:
            d.close()
        if local_hits:
            best_phys, best_val, _ = max(local_hits, key=lambda x: x[2])
            mid_physical = best_phys
            mid_printed = best_val
            log(f"[页码映射] 本地OCR中间页兜底命中: 物理页 {mid_physical} -> 印刷页 {mid_printed}")

    if mid_printed is None:
        return _reject("本地页码锚点识别失败", total_pages, toc_count, numeric_toc_count, threshold)

    pm_path, _body_start, _offset = build_page_map(
        pdf_path=pdf_path,
        total_pages=total_pages,
        toc_start_physical_page=1,
        ocr=ocr,
        scale=scale,
        out_dir=work_dir,
        logger=log,
        should_stop=should_stop,
        anchor_physical_page=mid_physical,
        anchor_printed_page=mid_printed,
        learned_slots=learned_slots,
    )
    pm_data = json.loads(pm_path.read_text(encoding="utf-8"))
    body_start = int(pm_data.get("body_start_physical_page") or 1)
    default_offset = int(pm_data.get("default_offset") or (mid_physical - mid_printed))
    vol = VolumeSpec(
        volume_index=1,
        toc_start=1,
        toc_end=max(1, body_start - 1),
        body_start=body_start,
        body_end=total_pages,
        anchor_offset=default_offset,
    )
    spec = BookSpec(
        pdf_path=str(pdf_path),
        total_pages=total_pages,
        status="PASS",
        reason=f"单册(body_start={body_start}, offset={default_offset})",
        is_multivolume=False,
        learned_slots=learned_slots,
        render_profile=render_profile,
        volumes=[vol],
        page_map_file=pm_path.name,
        page_map_data=pm_data,
        toc_count=toc_count,
        numeric_toc_count=numeric_toc_count,
        toc_threshold=threshold,
    )
    spec.save(spec_path)
    return spec
