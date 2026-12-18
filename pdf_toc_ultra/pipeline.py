from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_ultra.llm_client import extract_toc_block
from pdf_toc_ultra.models import BookSpec, PdfJobResult, RenderProfile
from pdf_toc_ultra.pdf_normalizer import normalized_scale
from pdf_toc_ultra.toc_apply import apply_toc, parse_toc_markdown, spot_check_chapters
from pdf_toc_ultra.toc_range import narrow_toc_range
from pdf_toc_ultra.toc_recognition import fold_brief_toc_if_present, recognize_two_stage


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]
LlmCallable = Callable[[str, str, list[Path]], str]


def render_toc_pages(
    pdf_path: Path,
    physical_pages: list[int],
    out_dir: Path,
    profile: RenderProfile,
    should_stop: ShouldStop | None = None,
) -> list[Path]:
    """Render target physical pages as width-capped JPEGs for VLM recognition."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    doc = fitz.open(pdf_path)
    try:
        for pno in physical_pages:
            if should_stop and should_stop():
                raise RuntimeError("用户请求停止")
            pg = doc.load_page(pno - 1)
            eff_scale = min(
                normalized_scale(pg, float(profile.max_long_side)),
                float(profile.max_width) / max(1.0, float(pg.rect.width)),
            )
            pix = pg.get_pixmap(matrix=fitz.Matrix(eff_scale, eff_scale), alpha=False)
            if pix.n > 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            out_path = out_dir / f"toc_{pno:04d}.jpg"
            pix.pil_save(str(out_path), format="JPEG", quality=88)
            rendered.append(out_path)
    finally:
        doc.close()
    return rendered


def check_toc_quality(
    toc_items: list[tuple[int, str, int]],
    total_pages: int,
) -> tuple[bool, list[str]]:
    """Minimum quality floor check before writing bookmarks into output PDF."""
    if not toc_items:
        return False, ["未识别出有效目录条目"]
    warnings: list[str] = []
    out_of_range = sum(1 for _lvl, _t, p in toc_items if not (1 <= int(p) <= total_pages))
    if out_of_range / len(toc_items) > 0.10:
        return False, [f"页码越界比例过高({out_of_range}/{len(toc_items)})"]
    if out_of_range > 0:
        warnings.append(f"存在 {out_of_range} 条越界页码将被自动裁剪")
    return True, warnings


def _build_pdf_toc_entries(
    items: list[tuple[int, str, int]],
    total_pages: int,
    level_shift: int = 0,
    min_level: int = 1,
) -> list[list[Any]]:
    entries: list[list[Any]] = []
    prev_level = min_level
    first = True
    for level, title, phys in items:
        if not (1 <= phys <= total_pages):
            continue
        safe_level = max(min_level, int(level) + level_shift)
        if first:
            safe_level = min_level
            first = False
        elif safe_level > prev_level + 1:
            safe_level = prev_level + 1
        entries.append([safe_level, title, int(phys)])
        prev_level = safe_level
    return entries


def run_pipeline(
    spec: BookSpec,
    *,
    out_pdf: Path,
    work_dir: Path,
    call_llm: LlmCallable,
    call_content_llm: LlmCallable,
    ocr: Any = None,
    toc_range_mode: str = "auto",
    max_toc_pages: int = 32,
    max_workers: int = 32,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    relative_path: str = "",
    attachments_removed: int = 0,
) -> tuple[PdfJobResult, str]:
    """Stage 2: consume validated BookSpec, extract TOC via VLM/LLM, verify floor, and write PDF."""
    if spec.status != "PASS":
        raise RuntimeError(f"BookSpec 状态为 {spec.status}，无法进入阶段二: {spec.reason}")

    log = logger or (lambda _m: None)
    pdf_path = Path(spec.pdf_path)
    work_dir.mkdir(parents=True, exist_ok=True)
    pm_path = work_dir / spec.page_map_file

    all_clean_sections: list[str] = []
    merged_pdf_toc: list[list[Any]] = []
    all_raw_items: list[tuple[int, str, int]] = []

    for vol in spec.volumes:
        if should_stop and should_stop():
            raise RuntimeError("用户请求停止")

        vol_work = (work_dir / f"vol_{vol.volume_index:02d}") if spec.is_multivolume else work_dir
        vol_work.mkdir(parents=True, exist_ok=True)

        toc_pages = list(range(vol.toc_start, vol.toc_end + 1))
        if not spec.is_multivolume and len(toc_pages) > 0:
            rmode = (toc_range_mode or "auto").strip().lower()
            if rmode == "narrow" or (rmode == "auto" and len(toc_pages) > 24):
                narrowed = narrow_toc_range(
                    pdf_path=pdf_path,
                    ocr=ocr,
                    scale=spec.render_profile.scale,
                    body_start_physical=vol.body_start,
                    work_dir=vol_work,
                    call_llm=call_llm,
                    logger=log,
                    should_stop=should_stop,
                )
                if narrowed:
                    toc_pages = narrowed
            else:
                log(f"[目录范围] 直通模式 ({rmode}, {len(toc_pages)}页): pages={toc_pages[0]}-{toc_pages[-1]}")

        if not toc_pages:
            continue
        if len(toc_pages) > max_toc_pages:
            raise RuntimeError(f"第{vol.volume_index}册目录页数过多({len(toc_pages)}>{max_toc_pages})，已拦截")

        log(f"[两阶段目录识别] 第{vol.volume_index}册共 {len(toc_pages)} 页（长图拼接自适应切分，全局并发池={max_workers}）")
        toc_images = render_toc_pages(pdf_path, toc_pages, vol_work, spec.render_profile, should_stop=should_stop)
        toc_raw = recognize_two_stage(
            toc_images=toc_images,
            work_dir=vol_work,
            call_llm=call_llm,
            call_content_llm=call_content_llm,
            max_workers=max_workers,
            max_attempts=3,
            page_densities={},
            global_concurrency=max_workers,
        )
        toc_clean = extract_toc_block(toc_raw) or toc_raw
        vol_toc_md = vol_work / "toc_clean.md"
        vol_toc_md.write_text(toc_clean, encoding="utf-8")
        all_clean_sections.append(toc_clean)

        parsed = parse_toc_markdown(vol_toc_md)
        if not parsed:
            raise RuntimeError(f"第{vol.volume_index}册目录解析为空")
        parsed = fold_brief_toc_if_present(parsed)
        all_raw_items.extend(parsed)

        if spec.is_multivolume:
            mapped_items = [
                (lvl, title, spec.map_printed_to_physical(vol.volume_index, pno) or vol.body_start)
                for lvl, title, pno in parsed
            ]
            merged_pdf_toc.append([1, f"第{vol.volume_index}册", vol.body_start])
            merged_pdf_toc.extend(_build_pdf_toc_entries(mapped_items, spec.total_pages, level_shift=1, min_level=2))
            log(f"[多册目录] 第{vol.volume_index}册识别完成: {len(parsed)} 条")

    merged_clean = "\n\n".join(all_clean_sections)
    (work_dir / "toc_clean.md").write_text(merged_clean, encoding="utf-8")

    if spec.is_multivolume:
        ok, warnings = check_toc_quality([(lvl, t, p) for lvl, t, p in merged_pdf_toc], spec.total_pages)
        if not ok:
            raise RuntimeError("; ".join(warnings))
        doc = fitz.open(pdf_path)
        try:
            doc.set_toc(merged_pdf_toc)
            out_pdf.parent.mkdir(parents=True, exist_ok=True)
            doc.save(out_pdf)
        finally:
            doc.close()
        total_written = len(merged_pdf_toc)
        summary = f"toc_items={total_written}, volumes={len(spec.volumes)}, page_map={pm_path.name}"
    else:
        vol = spec.volumes[0]
        ok, warnings = check_toc_quality(
            [(lvl, t, spec.map_printed_to_physical(1, p) or 0) for lvl, t, p in all_raw_items],
            spec.total_pages,
        )
        if not ok:
            raise RuntimeError("; ".join(warnings))
        apply_toc(
            pdf_path=pdf_path,
            output_pdf=out_pdf,
            toc_items=all_raw_items,
            offset=vol.anchor_offset,
            page_map_path=pm_path if pm_path.exists() else None,
            front_page_texts={},
            toc_physical_pages=set(range(vol.toc_start, vol.toc_end + 1)),
        )
        matched, checked = spot_check_chapters(
            out_pdf,
            all_raw_items,
            offset=vol.anchor_offset,
            page_map_path=pm_path if pm_path.exists() else None,
            ocr=ocr,
            scale=1.3,
        )
        if checked > 0:
            log(f"[抽检] 章标题物理页校验: 命中 {matched}/{checked}")
        total_written = len(all_raw_items)
        summary = f"toc_items={total_written}, page_map={pm_path.name}, offset={vol.anchor_offset}"

    (work_dir / "process_meta.txt").write_text(
        f"source={pdf_path}\n"
        f"output={out_pdf}\n"
        f"page_count={spec.total_pages}\n"
        f"is_multivolume={spec.is_multivolume}\n"
        f"volumes={len(spec.volumes)}\n"
        f"toc_items={total_written}\n",
        encoding="utf-8",
    )
    job = PdfJobResult(
        source=str(pdf_path),
        output=str(out_pdf),
        relative=relative_path or pdf_path.name,
        status="processed",
        page_count=spec.total_pages,
        toc_count=spec.toc_count,
        toc_threshold=spec.toc_threshold,
        attachments_removed=attachments_removed,
        needs_process=True,
        work_dir=str(work_dir),
    )
    return job, summary
