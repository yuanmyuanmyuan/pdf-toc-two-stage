from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]


TARGET_TOC_LONG_SIDE = 1800.0
TARGET_PAGENO_LONG_SIDE = 2400.0
SPREAD_ASPECT_THRESHOLD = 1.15
MAX_SAFE_PAGES = 3500
MAX_SAFE_NATIVE_IMAGE_SIDE = 16000


def normalized_scale(page: fitz.Page, target_long_side: float = TARGET_TOC_LONG_SIDE) -> float:
    """Compute a normalized zoom factor so the rendered page's longest side equals target_long_side."""
    max_dim = max(1.0, float(max(page.rect.width, page.rect.height)))
    return target_long_side / max_dim


def check_pdf_safety(
    pdf_path: Path,
    *,
    max_pages: int = MAX_SAFE_PAGES,
    max_native_side: int = MAX_SAFE_NATIVE_IMAGE_SIDE,
) -> tuple[bool, str, int]:
    """Quick pre-check safety fuse against absurdly huge PDFs or extreme raw bitmaps."""
    doc = fitz.open(pdf_path)
    try:
        n = doc.page_count
        if n <= 0:
            return False, "PDF 页数为 0", 0
        if n > max_pages:
            return False, f"PDF 总页数 {n} 超过安全上限 {max_pages}", n
        # Sample up to 3 pages to guard against corrupted/extreme native bitmap dimensions
        sample_idxs = sorted({0, n // 2, n - 1})
        for idx in sample_idxs:
            pg = doc.load_page(idx)
            for img in pg.get_images(full=True):
                w, h = int(img[2] or 0), int(img[3] or 0)
                if max(w, h) > max_native_side:
                    return False, f"第 {idx + 1} 页内嵌位图尺寸异常过大 ({w}x{h} > {max_native_side})", n
        return True, "", n
    finally:
        doc.close()


@dataclass
class LogicalPdfMapping:
    orig_pdf: Path
    working_pdf: Path
    orig_page_count: int
    logical_page_count: int
    # 1-based: logical_to_orig[logical_page - 1] == orig_physical_page (1-based)
    logical_to_orig: list[int]
    is_transformed: bool = False
    has_spreads: bool = False
    is_reversed: bool = False
    is_rtl_spread: bool = False

    def to_orig_page(self, logical_page: int) -> int:
        if not self.logical_to_orig:
            return max(1, min(self.orig_page_count, logical_page))
        idx = max(0, min(len(self.logical_to_orig) - 1, int(logical_page) - 1))
        return self.logical_to_orig[idx]


def prepare_logical_pdf(
    pdf_path: Path,
    work_dir: Path,
    *,
    rtl_spread: bool = False,
    reverse_order: bool = False,
    logger: Callable[[str], None] | None = None,
) -> LogicalPdfMapping:
    """Normalize horizontal 2-up spreads (via zero-reencode CropBox) and/or reversed page order."""
    doc = fitz.open(pdf_path)
    try:
        n = doc.page_count
        spread_flags = [
            (float(doc.load_page(i).rect.width) / max(1.0, float(doc.load_page(i).rect.height))) >= SPREAD_ASPECT_THRESHOLD
            for i in range(n)
        ]
        spread_count = sum(1 for f in spread_flags if f)
        has_spreads = spread_count >= max(2, int(n * 0.15))

        if not has_spreads and not reverse_order:
            return LogicalPdfMapping(
                orig_pdf=pdf_path,
                working_pdf=pdf_path,
                orig_page_count=n,
                logical_page_count=n,
                logical_to_orig=list(range(1, n + 1)),
                is_transformed=False,
                has_spreads=False,
                is_reversed=False,
                is_rtl_spread=False,
            )

        work_dir.mkdir(parents=True, exist_ok=True)
        out_logical = work_dir / "logical_normalized.pdf"
        logical_doc = fitz.open()
        logical_to_orig: list[int] = []
        page_indices = list(range(n - 1, -1, -1)) if reverse_order else list(range(n))

        for orig_idx in page_indices:
            orig_page_no = orig_idx + 1
            if has_spreads and spread_flags[orig_idx]:
                r = doc.load_page(orig_idx).rect
                mid_x = (r.x0 + r.x1) / 2.0
                left_box = fitz.Rect(r.x0, r.y0, mid_x, r.y1)
                right_box = fitz.Rect(mid_x, r.y0, r.x1, r.y1)
                halves = [right_box, left_box] if rtl_spread else [left_box, right_box]
                for box in halves:
                    logical_doc.insert_pdf(doc, from_page=orig_idx, to_page=orig_idx)
                    logical_doc[-1].set_cropbox(box)
                    logical_to_orig.append(orig_page_no)
            else:
                logical_doc.insert_pdf(doc, from_page=orig_idx, to_page=orig_idx)
                logical_to_orig.append(orig_page_no)

        logical_doc.save(out_logical, garbage=0, deflate=False)
        logical_count = logical_doc.page_count
        logical_doc.close()

        if logger:
            logger(
                f"[逻辑页归一化] 原页数={n} -> 逻辑单页数={logical_count} "
                f"(双排页={spread_count}, 右开={rtl_spread}, 倒序={reverse_order})"
            )
        return LogicalPdfMapping(
            orig_pdf=pdf_path,
            working_pdf=out_logical,
            orig_page_count=n,
            logical_page_count=logical_count,
            logical_to_orig=logical_to_orig,
            is_transformed=True,
            has_spreads=has_spreads,
            is_reversed=reverse_order,
            is_rtl_spread=rtl_spread,
        )
    finally:
        doc.close()


def map_toc_rows_to_original(
    toc_rows: list[list[object]],
    mapping: LogicalPdfMapping,
) -> list[list[object]]:
    """Map logical-PDF PyMuPDF TOC rows back to original PDF physical page numbers."""
    if not mapping.is_transformed:
        return toc_rows
    mapped: list[list[object]] = []
    for row in toc_rows:
        lvl = int(row[0])
        title = str(row[1])
        logical_p = int(row[2])
        orig_p = mapping.to_orig_page(logical_p)
        mapped.append([lvl, title, orig_p])
    return mapped
