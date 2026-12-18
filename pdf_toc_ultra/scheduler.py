from __future__ import annotations

import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from pdf_toc_ultra.attachments import clean_target_attachments_in_place
from pdf_toc_ultra.models import BookSpec, PdfJobResult
from pdf_toc_ultra.ocr_runtime import FAST_OCR_SCALE
from pdf_toc_ultra.pipeline import LlmCallable, run_pipeline
from pdf_toc_ultra.triage import run_triage


Logger = Callable[[str], None]
ShouldStop = Callable[[], bool]


def run_batch(
    targets: list[tuple[Path, str, Path, Path]],
    *,
    ocr: Any,
    call_llm_factory: Callable[[Path], LlmCallable],
    call_content_llm_factory: Callable[[Path], LlmCallable],
    force: bool = False,
    toc_range_mode: str = "auto",
    triage_only: bool = False,
    retain_intermediates: bool = True,
    max_workers: int = 32,
    clean_attachments: bool = False,
    logger: Logger | None = None,
    should_stop: ShouldStop | None = None,
    on_book_start: Callable[[int, int, Path], None] | None = None,
    on_book_done: Callable[[int, int, Path, Path, str, float], None] | None = None,
    on_book_skip: Callable[[int, int, Path, BookSpec], None] | None = None,
    on_book_fail: Callable[[int, int, Path, Exception], None] | None = None,
) -> list[PdfJobResult]:
    """Book-level pipelined scheduler: overlaps Book i+1 Stage 1 (OCR) with Book i Stage 2 (LLM)."""
    log = logger or (lambda _m: None)
    results: list[PdfJobResult] = []
    total = len(targets)
    if total == 0:
        return results

    def _run_one_triage(pdf_path: Path, work_dir: Path) -> BookSpec:
        return run_triage(
            pdf_path=pdf_path,
            work_dir=work_dir,
            ocr=ocr,
            force=force,
            scale=FAST_OCR_SCALE,
            logger=log,
            should_stop=should_stop,
        )

    use_overlap = (not triage_only) and total >= 2
    triage_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="triage-ocr") if use_overlap else None
    try:
        futures: dict[int, Future[BookSpec]] = {}
        if triage_pool is not None:
            for idx, (pdf_path, _rel, _out_pdf, work_dir) in enumerate(targets, 1):
                futures[idx] = triage_pool.submit(_run_one_triage, pdf_path, work_dir)

        for idx, (pdf_path, rel_path, out_pdf, work_dir) in enumerate(targets, 1):
            if should_stop and should_stop():
                raise RuntimeError("用户请求停止")
            if on_book_start:
                on_book_start(idx, total, pdf_path)

            t0 = time.perf_counter()
            try:
                spec = futures[idx].result() if idx in futures else _run_one_triage(pdf_path, work_dir)

                if spec.status == "SKIP":
                    if on_book_skip:
                        on_book_skip(idx, total, pdf_path, spec)
                    results.append(
                        PdfJobResult(
                            source=str(pdf_path),
                            output=None,
                            relative=rel_path,
                            status="skipped",
                            page_count=spec.total_pages,
                            toc_count=spec.toc_count,
                            toc_threshold=spec.toc_threshold,
                            attachments_removed=0,
                            needs_process=False,
                            error=spec.reason,
                            work_dir=str(work_dir) if retain_intermediates else None,
                        )
                    )
                    continue

                if spec.status == "REJECT":
                    raise RuntimeError(spec.reason)

                if triage_only:
                    elapsed = time.perf_counter() - t0
                    summary = f"triage={spec.reason}, volumes={len(spec.volumes)}, slots={spec.learned_slots}"
                    if on_book_done:
                        on_book_done(idx, total, pdf_path, out_pdf, summary, elapsed)
                    results.append(
                        PdfJobResult(
                            source=str(pdf_path),
                            output=None,
                            relative=rel_path,
                            status="triaged",
                            page_count=spec.total_pages,
                            toc_count=spec.toc_count,
                            toc_threshold=spec.toc_threshold,
                            attachments_removed=0,
                            needs_process=True,
                            work_dir=str(work_dir),
                        )
                    )
                    continue

                removed = clean_target_attachments_in_place(pdf_path) if clean_attachments else 0
                out_pdf.parent.mkdir(parents=True, exist_ok=True)
                job, summary = run_pipeline(
                    spec,
                    out_pdf=out_pdf,
                    work_dir=work_dir,
                    call_llm=call_llm_factory(work_dir),
                    call_content_llm=call_content_llm_factory(work_dir),
                    ocr=ocr,
                    toc_range_mode=toc_range_mode,
                    max_workers=max_workers,
                    logger=log,
                    should_stop=should_stop,
                    relative_path=rel_path,
                    attachments_removed=removed,
                )
                elapsed = time.perf_counter() - t0
                if not retain_intermediates:
                    shutil.rmtree(work_dir, ignore_errors=True)
                    job.work_dir = None
                if on_book_done:
                    on_book_done(idx, total, pdf_path, out_pdf, summary, elapsed)
                results.append(job)
            except Exception as exc:
                if not triage_only:
                    if out_pdf.exists():
                        try:
                            out_pdf.unlink()
                        except Exception:
                            pass
                    if pdf_path.exists() and pdf_path.resolve() != out_pdf.resolve():
                        try:
                            out_pdf.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(pdf_path, out_pdf)
                        except Exception:
                            pass
                    if work_dir.exists():
                        try:
                            (work_dir / "error.txt").write_text(
                                f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
                            )
                        except Exception:
                            pass
                if on_book_fail:
                    on_book_fail(idx, total, pdf_path, exc)
                results.append(
                    PdfJobResult(
                        source=str(pdf_path),
                        output=str(out_pdf) if (not triage_only and out_pdf.exists()) else None,
                        relative=rel_path,
                        status="failed",
                        page_count=0,
                        toc_count=0,
                        toc_threshold=20,
                        attachments_removed=0,
                        needs_process=True,
                        error=f"{type(exc).__name__}: {exc}",
                        work_dir=str(work_dir) if work_dir.exists() else None,
                    )
                )
    finally:
        if triage_pool is not None:
            triage_pool.shutdown(wait=True)

    return results
