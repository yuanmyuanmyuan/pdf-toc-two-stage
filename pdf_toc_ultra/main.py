from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pdf_toc_ultra.attachments import (
    clear_pdf_toc_in_place,
    clean_target_attachments_in_place,
    pdf_page_count,
    toc_item_stats,
)
from pdf_toc_ultra.llm_client import (
    DEFAULT_MID_PAGE_ANCHOR_PROMPT,
    append_llm_trace,
    build_toc_start_prompt,
    chat_with_images,
    extract_mid_page_anchor_map,
    extract_toc_start_page,
    extract_toc_block,
    infer_mid_printed_page,
)
from pdf_toc_ultra.ocr_runtime import FAST_DEVICE_MODE, FAST_OCR_SCALE, FAST_OCR_VERSION, TOC_OCR_VERSION, build_ocr
from pdf_toc_ultra.page_map import (
    build_page_map,
    detect_multivolume_skeleton,
    detect_reading_order,
    recognize_printed_page_no,
)
from pdf_toc_ultra.pdf_normalizer import (
    BookLayoutProfile,
    TARGET_TOC_LONG_SIDE,
    check_pdf_safety,
    detect_2up_spread_pdf,
    detect_vertical_text_pdf,
    normalized_scale,
)
from pdf_toc_ultra.toc_apply import apply_toc, parse_toc_markdown, spot_check_chapters
from pdf_toc_ultra.toc_range import narrow_toc_range
from pdf_toc_ultra.toc_recognition import fold_brief_toc_if_present, recognize_front_matter_toc, recognize_two_stage
from pdf_toc_ultra.toc_scan import (
    keep_first_candidates_per_consecutive_run,
    scan_toc_candidate_pages,
)


_GPU_OCR_LOCK = threading.Lock()


@dataclass
class PdfJobResult:
    source: str
    output: str | None
    relative: str
    status: str
    page_count: int
    toc_count: int
    toc_threshold: int
    attachments_removed: int
    needs_process: bool
    error: str | None = None
    work_dir: str | None = None


def ensure_utf8_runtime() -> None:
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleCP(65001)
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def load_api_config_from_2json() -> dict[str, object]:
    candidates = [
        Path(__file__).with_name("llm.json"),
        Path.cwd() / "llm.json",
        Path(__file__).with_name("gui_config.json"),
        Path.cwd() / "gui_config.json",
        Path(__file__).with_name("2.json"),
        Path.cwd() / "2.json",
    ]
    cfg: dict[str, object] = {}
    source: str | None = None
    for p in candidates:
        if not p.exists():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        got_any = False
        for key in ("api_base", "api_key", "model"):
            v = raw.get(key)
            if isinstance(v, str) and v.strip():
                cfg.setdefault(key, v.strip())
                got_any = True
        retain_intermediates = raw.get("retain_intermediates")
        if isinstance(retain_intermediates, bool):
            cfg.setdefault("retain_intermediates", retain_intermediates)
            got_any = True
        llm_timeout_sec = raw.get("llm_timeout_sec")
        if isinstance(llm_timeout_sec, int) and llm_timeout_sec > 0:
            cfg.setdefault("llm_timeout_sec", llm_timeout_sec)
            got_any = True
        max_workers = raw.get("max_workers")
        if isinstance(max_workers, int) and max_workers > 0:
            cfg.setdefault("max_workers", max_workers)
            got_any = True
        if got_any and source is None:
            source = str(p)
    if source:
        cfg["_source"] = source
    return cfg


def load_content_api_config() -> dict[str, str]:
    path = Path(__file__).with_name("llm.json")
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    key_map = {
        "api_base": "content_api_base",
        "api_key": "content_api_key",
        "model": "content_model",
    }
    return {
        target: value.strip()
        for target, source in key_map.items()
        if isinstance((value := raw.get(source)), str) and value.strip()
    }


def toc_threshold_for_pages(page_count: int) -> int:
    return max(3, math.ceil(page_count / 100) * 3)


def format_elapsed(seconds: float) -> str:
    total = max(0.0, float(seconds))
    whole = int(total)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def bool_zh(value: bool) -> str:
    return "是" if value else "否"


def status_zh(status: str) -> str:
    return {
        "processed": "已处理",
        "preprocessed": "已预处理",
        "skipped": "跳过",
        "failed": "失败",
    }.get(status, status)


def reason_zh(reason: str) -> str:
    return {
        "no_toc": "无目录",
        "toc_too_many": "目录条目接近或超过PDF页数",
        "toc_mostly_numeric": "目录中大量条目标题为纯数字",
        "toc_too_few": "目录条目太少",
        "ok": "目录正常",
        "forced": "已启用强制重新处理",
    }.get(reason, reason)


def should_process_toc(page_count: int, toc_count: int, numeric_toc_count: int = 0) -> tuple[bool, str, int]:
    del page_count
    threshold = max(20, math.ceil(toc_count * 0.8))
    if toc_count <= 0:
        return True, "no_toc", threshold
    if numeric_toc_count >= threshold:
        return True, "toc_mostly_numeric", threshold
    return False, "ok", threshold


def _write_text(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _safe_dir_name(stem: str) -> str:
    cleaned = stem.rstrip(" .")
    return cleaned or "untitled"


def output_pdf_path(out_root: Path, relative_pdf: str) -> Path:
    return out_root / Path(relative_pdf).name


def book_work_dir(out_root: Path, relative_pdf: str) -> Path:
    return out_root / "附件" / _safe_dir_name(Path(relative_pdf).stem)


def _save_watermarked_candidate_png(
    page: fitz.Page,
    scale: float,
    physical_page: int,
    out_path: Path,
) -> None:
    """Render candidate TOC page with a clear top red banner showing PHYSICAL_PAGE = <N>."""
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    banner_h = max(28, min(52, int(round(pix.height * 0.04))))
    with fitz.open() as canvas_doc:
        canvas_page = canvas_doc.new_page(
            width=float(pix.width),
            height=float(pix.height + banner_h),
        )
        banner_rect = fitz.Rect(0, 0, float(pix.width), float(banner_h))
        canvas_page.draw_rect(banner_rect, color=(0.82, 0.10, 0.10), fill=(0.82, 0.10, 0.10))
        font_size = max(10.0, min(24.0, banner_h * 0.56))
        font_size = min(font_size, max(6.0, pix.width / 14.0))
        canvas_page.insert_textbox(
            banner_rect,
            f"PHYSICAL_PAGE = {physical_page}",
            fontsize=font_size,
            fontname="helv",
            color=(1.0, 1.0, 1.0),
            align=fitz.TEXT_ALIGN_CENTER,
        )
        img_rect = fitz.Rect(0, float(banner_h), float(pix.width), float(pix.height + banner_h))
        canvas_page.insert_image(img_rect, pixmap=pix)
        canvas_page.get_pixmap(alpha=False).save(out_path)


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Reorganize TOC of PDF")
        self.geometry("1060x900")
        self.stop_event = threading.Event()

        self.pdf_var = tk.StringVar()
        self.input_dir_var = tk.StringVar()
        self.out_dir_var = tk.StringVar()
        api_cfg = load_api_config_from_2json()
        self.api_base_var = tk.StringVar(value=api_cfg.get("api_base", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
        self.api_key_var = tk.StringVar(value=api_cfg.get("api_key", ""))
        self.model_var = tk.StringVar(value=api_cfg.get("model", "qwen3-vl-plus"))
        self.llm_timeout_var = tk.StringVar(value=str(api_cfg.get("llm_timeout_sec", 900)))
        self._max_workers = int(api_cfg.get("max_workers", 16) or 16)
        self.retain_intermediates_var = tk.BooleanVar(value=bool(api_cfg.get("retain_intermediates", True)))
        self.force_reprocess_var = tk.BooleanVar(value=False)
        content_cfg = load_content_api_config()
        self.content_api_base_var = tk.StringVar(
            value=content_cfg.get("api_base", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        )
        self.content_api_key_var = tk.StringVar(value=content_cfg.get("api_key", ""))
        self.content_model_var = tk.StringVar(value=content_cfg.get("model", "qwen3.7-flash"))
        self.status_var = tk.StringVar(value="就绪")
        self.api_cfg_source = api_cfg.get("_source", "")
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(12, weight=1)

        ttk.Label(root, text="单个PDF").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(root, textvariable=self.pdf_var, width=90).grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Button(root, text="选择", command=self.pick_pdf).grid(row=0, column=2, padx=(8, 0), pady=4)

        ttk.Label(root, text="整个目录").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(root, textvariable=self.input_dir_var, width=90).grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Button(root, text="选择", command=self.pick_input_dir).grid(row=1, column=2, padx=(8, 0), pady=4)

        ttk.Label(root, text="输出根目录").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(root, textvariable=self.out_dir_var, width=90).grid(row=2, column=1, sticky="ew", pady=4)
        ttk.Button(root, text="选择", command=self.pick_out_dir).grid(row=2, column=2, padx=(8, 0), pady=4)

        ttk.Label(root, text="一阶段API地址").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.api_base_var, width=90).grid(row=3, column=1, sticky="ew", pady=2)
        ttk.Label(root, text="一阶段API密钥").grid(row=4, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.api_key_var, width=90, show="*").grid(row=4, column=1, sticky="ew", pady=2)
        ttk.Label(root, text="一阶段模型").grid(row=5, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.model_var, width=36).grid(row=5, column=1, sticky="w", pady=2)
        ttk.Label(root, text="读取超时（秒）").grid(row=6, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.llm_timeout_var, width=12).grid(row=6, column=1, sticky="w", pady=2)

        ttk.Label(root, text="二阶段API地址").grid(row=7, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.content_api_base_var, width=90).grid(row=7, column=1, sticky="ew", pady=2)
        ttk.Label(root, text="二阶段API密钥").grid(row=8, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.content_api_key_var, width=90, show="*").grid(row=8, column=1, sticky="ew", pady=2)
        ttk.Label(root, text="二阶段模型").grid(row=9, column=0, sticky="w", pady=2)
        ttk.Entry(root, textvariable=self.content_model_var, width=36).grid(row=9, column=1, sticky="w", pady=2)

        option_row = ttk.Frame(root)
        option_row.grid(row=10, column=1, sticky="w", pady=(8, 2))
        self.force_reprocess_check = ttk.Checkbutton(
            option_row,
            text="强制清除现有目录并重新处理",
            variable=self.force_reprocess_var,
        )
        self.force_reprocess_check.pack(side="left")
        self.retain_intermediates_check = ttk.Checkbutton(
            option_row,
            text="保留中间件（调试）",
            variable=self.retain_intermediates_var,
        )
        self.retain_intermediates_check.pack(side="left", padx=(18, 0))

        btn_row = ttk.Frame(root)
        btn_row.grid(row=11, column=1, sticky="w", pady=(2, 4))
        self.inventory_btn = ttk.Button(btn_row, text="清单判断", command=self.start_inventory_check)
        self.inventory_btn.pack(side="left")
        self.start_btn = ttk.Button(btn_row, text="开始处理", command=self.start_processing)
        self.start_btn.pack(side="left", padx=(8, 0))
        self.preprocess_btn = ttk.Button(btn_row, text="预处理", command=self.start_preprocess)
        self.preprocess_btn.pack(side="left", padx=(8, 0))
        self.recall_btn = ttk.Button(btn_row, text="回迁成功件", command=self.start_recall)
        self.recall_btn.pack(side="left", padx=(8, 0))
        ttk.Button(btn_row, text="保存配置", command=self.save_config).pack(side="left", padx=(8, 0))
        ttk.Button(btn_row, text="加载配置", command=self.load_config).pack(side="left", padx=(8, 0))
        self.stop_btn = ttk.Button(btn_row, text="停止", command=self.stop_run, state="disabled")
        self.stop_btn.pack(side="left", padx=(12, 0))
        self.log_text = tk.Text(root, wrap="word", height=18)
        self.log_text.grid(row=12, column=0, columnspan=3, sticky="nsew", pady=(6, 4))
        ttk.Label(root, textvariable=self.status_var).grid(row=13, column=0, columnspan=3, sticky="w")
        if self.api_cfg_source:
            self.append_log(f"[信息] 已加载API配置文件：{self.api_cfg_source}")

    def append_log(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{stamp}] {msg}\n")
        self.log_text.see("end")
        self.update_idletasks()

    def pick_pdf(self) -> None:
        p = filedialog.askopenfilename(title="选择PDF", filetypes=[("PDF", "*.pdf"), ("All", "*.*")])
        if p:
            self.pdf_var.set(p)

    def pick_input_dir(self) -> None:
        p = filedialog.askdirectory(title="选择输入目录")
        if p:
            self.input_dir_var.set(p)

    def pick_out_dir(self) -> None:
        p = filedialog.askdirectory(title="选择输出根目录")
        if p:
            self.out_dir_var.set(p)

    def _save_config(self, *, write_log: bool) -> None:
        p = Path(__file__).with_name("llm.json")
        cfg: dict[str, object] = {}
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update(raw)
            except Exception:
                pass
        cfg.update(
            {
                "api_base": self.api_base_var.get().strip(),
                "api_key": self.api_key_var.get().strip(),
                "model": self.model_var.get().strip(),
                "llm_timeout_sec": self._llm_timeout_sec(),
                "retain_intermediates": self.retain_intermediates_var.get(),
            }
        )
        for transient_path_key in ("pdf", "input_dir", "out_dir"):
            cfg.pop(transient_path_key, None)
        cfg.update(
            {
                "content_api_base": self.content_api_base_var.get().strip(),
                "content_api_key": self.content_api_key_var.get().strip(),
                "content_model": self.content_model_var.get().strip(),
            }
        )
        p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        if write_log:
            self.append_log(f"[配置] 已保存：{p}")

    def save_config(self) -> None:
        try:
            self._save_config(write_log=True)
        except Exception as exc:
            messagebox.showerror("配置错误", str(exc))

    def load_config(self) -> None:
        p = filedialog.askopenfilename(title="加载配置", filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if not p:
            return
        cfg = json.loads(Path(p).read_text(encoding="utf-8"))
        self.api_base_var.set(str(cfg.get("api_base", self.api_base_var.get())))
        self.api_key_var.set(str(cfg.get("api_key", self.api_key_var.get())))
        self.model_var.set(str(cfg.get("model", self.model_var.get())))
        self.content_api_base_var.set(str(cfg.get("content_api_base", self.content_api_base_var.get())))
        self.content_api_key_var.set(str(cfg.get("content_api_key", self.content_api_key_var.get())))
        self.content_model_var.set(str(cfg.get("content_model", self.content_model_var.get())))
        self.llm_timeout_var.set(str(cfg.get("llm_timeout_sec", self.llm_timeout_var.get())))
        self.retain_intermediates_var.set(bool(cfg.get("retain_intermediates", True)))
        self.append_log(f"[配置] 已加载：{p}")

    def stop_run(self) -> None:
        self.stop_event.set()
        self.stop_btn.configure(state="disabled")
        self.status_var.set("正在停止...")

    def _llm_timeout_sec(self) -> int:
        try:
            value = int(self.llm_timeout_var.get().strip())
        except ValueError as exc:
            raise RuntimeError("大模型读取超时必须是整数秒") from exc
        if value <= 0:
            raise RuntimeError("大模型读取超时必须大于 0 秒")
        return value

    def _on_close(self) -> None:
        try:
            self._save_config(write_log=False)
        except Exception:
            pass
        self.destroy()

    def _set_running(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        self.start_btn.configure(state=state)
        self.inventory_btn.configure(state=state)
        self.preprocess_btn.configure(state=state)
        self.recall_btn.configure(state=state)
        self.retain_intermediates_check.configure(state=state)
        self.force_reprocess_check.configure(state=state)
        self.stop_btn.configure(state="normal" if running else "disabled")

    def _collect_targets(self) -> tuple[list[Path], bool, Path | None]:
        pdf_path = Path(self.pdf_var.get().strip()) if self.pdf_var.get().strip() else None
        input_dir = Path(self.input_dir_var.get().strip()) if self.input_dir_var.get().strip() else None
        if pdf_path and pdf_path.exists() and pdf_path.is_file():
            return [pdf_path], False, None
        if input_dir and input_dir.exists() and input_dir.is_dir():
            return sorted(input_dir.rglob("*.pdf")), True, input_dir
        raise RuntimeError("请选择单个PDF或整个目录")

    def start_inventory_check(self) -> None:
        try:
            pdfs, _batch_mode, _input_dir = self._collect_targets()
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        if not pdfs:
            messagebox.showerror("参数错误", "未找到可判断的PDF")
            return

        force_reprocess = self.force_reprocess_var.get()
        self._set_running(True)
        self.stop_event.clear()
        self.status_var.set("正在进行清单判断...")
        self.append_log(
            f"[清单判断开始] PDF总数={len(pdfs)}，强制重新处理={bool_zh(force_reprocess)}"
        )

        def worker() -> None:
            pending: list[tuple[Path, int, int, int, int, str]] = []
            skipped = 0
            errors: list[tuple[Path, str]] = []
            try:
                for index, pdf in enumerate(pdfs, 1):
                    if self.stop_event.is_set():
                        raise RuntimeError("用户请求停止")
                    try:
                        page_count = pdf_page_count(pdf)
                        toc_count, numeric_toc_count = toc_item_stats(pdf)
                        needs_process, reason, threshold = should_process_toc(
                            page_count, toc_count, numeric_toc_count
                        )
                        if force_reprocess:
                            needs_process = True
                            reason = "forced"
                        if needs_process:
                            pending.append((pdf, page_count, toc_count, numeric_toc_count, threshold, reason))
                        else:
                            skipped += 1
                    except Exception as exc:
                        errors.append((pdf, str(exc)))
                        self.after(
                            0,
                            self.append_log,
                            f"[清单判断错误] ({index}/{len(pdfs)}) {pdf}: {exc}",
                        )

                self.after(
                    0,
                    self.append_log,
                    f"[清单判断完成] PDF总数={len(pdfs)}，需要处理={len(pending)}，跳过={skipped}，判断失败={len(errors)}",
                )
                if pending:
                    self.after(0, self.append_log, "[需要处理的PDF]")
                    for list_index, (pdf, pages, toc_count, numeric_toc_count, threshold, reason) in enumerate(pending, 1):
                        self.after(
                            0,
                            self.append_log,
                            f"  {list_index}. {pdf}（页数={pages}，目录条目={toc_count}，纯数字条目={numeric_toc_count}/{threshold}，原因={reason_zh(reason)}）",
                        )
                else:
                    self.after(0, self.append_log, "[需要处理的PDF] 无")
                self.after(0, self._finish_inventory_ok, len(pending), skipped, len(errors))
            except Exception as exc:
                self.after(0, self._finish_err, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def start_processing(self) -> None:
        out_root = Path(self.out_dir_var.get().strip()) if self.out_dir_var.get().strip() else None
        if out_root is None:
            messagebox.showerror("参数错误", "必须填写输出根目录")
            return
        try:
            pdfs, batch_mode, input_dir = self._collect_targets()
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        if not pdfs:
            messagebox.showerror("参数错误", "未找到可处理的PDF")
            return
        output_names: dict[str, list[Path]] = {}
        for pdf in pdfs:
            output_names.setdefault(pdf.stem.casefold(), []).append(pdf)
        duplicate_groups = [paths for paths in output_names.values() if len(paths) > 1]
        if duplicate_groups:
            duplicate_text = "\n".join(str(path) for paths in duplicate_groups for path in paths)
            messagebox.showerror(
                "输出名称冲突",
                "不同位置存在同名PDF，统一放在输出根目录时会互相覆盖：\n" + duplicate_text,
            )
            return
        try:
            self._save_config(write_log=False)
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return

        self._set_running(True)
        self.stop_event.clear()
        self.status_var.set("运行中...")
        force_reprocess = self.force_reprocess_var.get()
        self.append_log(f"[开始] 文件数={len(pdfs)}，强制重新处理={bool_zh(force_reprocess)}")

        def worker() -> None:
            jobs: list[PdfJobResult] = []
            started_at = time.perf_counter()

            try:
                out_root.mkdir(parents=True, exist_ok=True)
                pending: list[tuple[Path, str, int, int, int, int, str]] = []
                self.after(0, self.status_var.set, "正在判断需要处理的PDF...")
                self.after(0, self.append_log, f"[预判开始] 正在检查 {len(pdfs)} 个PDF")
                for index, pdf in enumerate(pdfs, 1):
                    if self.stop_event.is_set():
                        raise RuntimeError("用户请求停止")
                    rel_path = pdf.name if not batch_mode or input_dir is None else str(pdf.relative_to(input_dir))
                    try:
                        page_count = pdf_page_count(pdf)
                        toc_count, numeric_toc_count = toc_item_stats(pdf)
                        needs_process, reason, threshold = should_process_toc(
                            page_count, toc_count, numeric_toc_count
                        )
                        if force_reprocess:
                            needs_process = True
                            reason = "forced"
                        if needs_process:
                            pending.append((pdf, rel_path, page_count, toc_count, numeric_toc_count, threshold, reason))
                        else:
                            jobs.append(
                                PdfJobResult(
                                    source=str(pdf),
                                    output=None,
                                    relative=rel_path,
                                    status="skipped",
                                    page_count=page_count,
                                    toc_count=toc_count,
                                    toc_threshold=threshold,
                                    attachments_removed=0,
                                    needs_process=False,
                                )
                            )
                    except Exception as exc:
                        jobs.append(
                            PdfJobResult(
                                source=str(pdf),
                                output=None,
                                relative=rel_path,
                                status="failed",
                                page_count=0,
                                toc_count=0,
                                toc_threshold=0,
                                attachments_removed=0,
                                needs_process=False,
                                error=f"预判失败: {exc}",
                            )
                        )
                        self.after(0, self.append_log, f"[预判错误] ({index}/{len(pdfs)}) {pdf}: {exc}")

                self.after(
                    0,
                    self.append_log,
                    f"[预判完成] PDF总数={len(pdfs)}，需要处理={len(pending)}，跳过={sum(1 for j in jobs if j.status == 'skipped')}，预判失败={sum(1 for j in jobs if j.status == 'failed')}",
                )
                if pending:
                    self.after(0, self.append_log, "[需要处理的PDF]")
                    for list_index, (pdf, _rel, pages, toc_count, numeric_toc_count, threshold, reason) in enumerate(pending, 1):
                        self.after(
                            0,
                            self.append_log,
                            f"  {list_index}. {pdf}（页数={pages}，目录条目={toc_count}，纯数字条目={numeric_toc_count}/{threshold}，原因={reason_zh(reason)}）",
                        )
                else:
                    self.after(0, self.append_log, "[需要处理的PDF] 无")
                self.after(0, self.status_var.set, f"开始处理 {len(pending)} 个PDF...")

                prepared_gui: list[
                    tuple[int, Path, str, int, int, int, int, str, Path, Path]
                ] = []
                for index, (pdf, rel_path, page_count, toc_count, numeric_toc_count, threshold, reason) in enumerate(pending, 1):
                    out_pdf = output_pdf_path(out_root, rel_path)
                    out_pdf.parent.mkdir(parents=True, exist_ok=True)
                    work_dir = book_work_dir(out_root, rel_path)
                    work_dir.mkdir(parents=True, exist_ok=True)
                    prepared_gui.append(
                        (index, pdf, rel_path, page_count, toc_count, numeric_toc_count, threshold, reason, out_pdf, work_dir)
                    )

                use_dual_line_gui = len(prepared_gui) >= 2
                gpu_pool_gui = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lineA-gpu") if use_dual_line_gui else None
                try:
                    gpu_futures_gui = (
                        {
                            index: gpu_pool_gui.submit(self._prepare_book_gpu, pdf, work_dir, page_count)
                            for index, pdf, _rel, page_count, _tc, _ntc, _th, _rsn, _out_pdf, work_dir in prepared_gui
                        }
                        if gpu_pool_gui is not None
                        else {}
                    )
                    for index, pdf, rel_path, page_count, toc_count, numeric_toc_count, threshold, reason, out_pdf, work_dir in prepared_gui:
                        if self.stop_event.is_set():
                            raise RuntimeError("用户请求停止")
                        self.after(0, self.append_log, f"[开始处理] ({index}/{len(pending)}) {pdf}")
                        attachments_removed = 0
                        try:
                            attachments_removed = clean_target_attachments_in_place(pdf)
                            if attachments_removed:
                                self.after(0, self.append_log, f"[附件清理] {pdf.name}: removed={attachments_removed}")
                            else:
                                self.after(0, self.append_log, f"[附件清理] {pdf.name}: none")

                            self.after(
                                0,
                                self.append_log,
                                f"[目录判断] {pdf.name}: 目录条目={toc_count}，纯数字条目={numeric_toc_count}/{threshold}，原因={reason_zh(reason)}，需要处理=是",
                            )

                            result = self._process_pdf(
                                pdf,
                                out_pdf,
                                work_dir,
                                page_count,
                                threshold,
                                gpu_prep_future=gpu_futures_gui.get(index),
                            )
                            retained_work_dir: str | None = None
                            if self.retain_intermediates_var.get():
                                retained_work_dir = str(work_dir)
                                self.after(0, self.append_log, f"[中间件保留] {retained_work_dir}")
                            else:
                                shutil.rmtree(work_dir, ignore_errors=True)
                            jobs.append(
                                PdfJobResult(
                                    source=str(pdf),
                                    output=str(out_pdf),
                                    relative=rel_path,
                                    status="processed",
                                    page_count=page_count,
                                    toc_count=toc_count,
                                    toc_threshold=threshold,
                                    attachments_removed=attachments_removed,
                                    needs_process=True,
                                    work_dir=retained_work_dir,
                                )
                            )
                            self.after(0, self.append_log, f"[完成] {pdf.name} -> {result}")
                        except Exception as exc:
                            if out_pdf.exists():
                                try:
                                    out_pdf.unlink()
                                except Exception:
                                    pass
                            if pdf.exists() and pdf.resolve() != out_pdf.resolve():
                                try:
                                    shutil.copy2(pdf, out_pdf)
                                except Exception:
                                    pass
                            if work_dir.exists():
                                try:
                                    (work_dir / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
                                except Exception:
                                    pass
                            retained_work_dir = str(work_dir) if work_dir.exists() else None
                            if retained_work_dir and not self.retain_intermediates_var.get():
                                shutil.rmtree(work_dir, ignore_errors=True)
                                retained_work_dir = None
                            jobs.append(
                                PdfJobResult(
                                    source=str(pdf),
                                    output=None,
                                    relative=rel_path,
                                    status="failed",
                                    page_count=page_count,
                                    toc_count=toc_count,
                                    toc_threshold=threshold,
                                    attachments_removed=attachments_removed,
                                    needs_process=True,
                                    error=str(exc),
                                    work_dir=retained_work_dir,
                                )
                            )
                            self.after(0, self.append_log, f"[错误] {pdf.name}: {exc}")
                            if retained_work_dir:
                                self.after(0, self.append_log, f"[中间件保留] {retained_work_dir}")
                finally:
                    if gpu_pool_gui is not None:
                        gpu_pool_gui.shutdown(wait=True)

                elapsed_seconds = time.perf_counter() - started_at
                elapsed_text = format_elapsed(elapsed_seconds)
                report_jobs = [job for job in jobs if job.status != "skipped"]
                for job in report_jobs:
                    pdf_output_dir = book_work_dir(out_root, job.relative)
                    pdf_output_dir.mkdir(parents=True, exist_ok=True)
                    self._write_reports(
                        pdf_output_dir / "process_report.txt",
                        pdf_output_dir / "process_manifest.json",
                        [job],
                        pdf_output_dir,
                        task_name="处理",
                        elapsed_seconds=elapsed_seconds,
                    )
                self.after(0, self.append_log, f"[总耗时] 处理用时={elapsed_text} ({elapsed_seconds:.1f}s)")
                self.after(0, self.append_log, f"[报告] 已写入 {len(report_jobs)} 个实际处理PDF文件夹；跳过文件不创建文件夹")
                self.after(0, self._finish_ok, str(out_root), elapsed_text)
            except Exception as exc:
                elapsed_seconds = time.perf_counter() - started_at
                self.after(0, self.append_log, f"[总耗时] 处理用时={format_elapsed(elapsed_seconds)} ({elapsed_seconds:.1f}s)")
                self.after(0, self._finish_err, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def start_preprocess(self) -> None:
        out_root = Path(self.out_dir_var.get().strip()) if self.out_dir_var.get().strip() else None
        if out_root is None:
            messagebox.showerror("参数错误", "预处理时必须填写输出根目录")
            return
        try:
            pdfs, batch_mode, input_dir = self._collect_targets()
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        if not pdfs:
            messagebox.showerror("参数错误", "未找到可预处理的PDF")
            return

        self._set_running(True)
        self.stop_event.clear()
        self.status_var.set("预处理中...")
        self.append_log(f"[预处理开始] 文件数={len(pdfs)}")

        def worker() -> None:
            jobs: list[PdfJobResult] = []
            summary_path = out_root / "preprocess_report.txt"
            manifest_path = out_root / "preprocess_manifest.json"
            started_at = time.perf_counter()

            try:
                out_root.mkdir(parents=True, exist_ok=True)
                for index, pdf in enumerate(pdfs, 1):
                    if self.stop_event.is_set():
                        raise RuntimeError("用户请求停止")
                    rel_path = pdf.name if not batch_mode or input_dir is None else str(pdf.relative_to(input_dir))
                    self.after(0, self.append_log, f"[预处理] ({index}/{len(pdfs)}) {pdf}")
                    try:
                        page_count = pdf_page_count(pdf)
                        threshold = toc_threshold_for_pages(page_count)
                        attachments_removed = clean_target_attachments_in_place(pdf)
                        if attachments_removed:
                            self.after(0, self.append_log, f"[附件清理] {pdf.name}: removed={attachments_removed}")
                        else:
                            self.after(0, self.append_log, f"[附件清理] {pdf.name}: none")

                        toc_count, numeric_toc_count = toc_item_stats(pdf)
                        needs_process, reason, threshold = should_process_toc(
                            page_count, toc_count, numeric_toc_count
                        )
                        self.after(
                            0,
                            self.append_log,
                            f"[预处理结果] {pdf.name}: 页数={page_count}，目录条目={toc_count}，纯数字条目={numeric_toc_count}/{threshold}，原因={reason_zh(reason)}，需要处理={bool_zh(needs_process)}",
                        )

                        jobs.append(
                            PdfJobResult(
                                source=str(pdf),
                                output=None,
                                relative=rel_path,
                                status="preprocessed",
                                page_count=page_count,
                                toc_count=toc_count,
                                toc_threshold=threshold,
                                attachments_removed=attachments_removed,
                                needs_process=needs_process,
                            )
                        )
                    except Exception as exc:
                        jobs.append(
                            PdfJobResult(
                                source=str(pdf),
                                output=None,
                                relative=rel_path,
                                status="failed",
                                page_count=0,
                                toc_count=0,
                                toc_threshold=0,
                                attachments_removed=0,
                                needs_process=False,
                                error=str(exc),
                            )
                        )
                        self.after(0, self.append_log, f"[预处理错误] {pdf.name}: {exc}")

                elapsed_seconds = time.perf_counter() - started_at
                elapsed_text = format_elapsed(elapsed_seconds)
                self._write_reports(summary_path, manifest_path, jobs, out_root, task_name="预处理", elapsed_seconds=elapsed_seconds)
                self.after(0, self.append_log, f"[总耗时] 预处理用时={elapsed_text} ({elapsed_seconds:.1f}s)")
                self.after(0, self.append_log, f"[预处理报告] {summary_path}")
                self.after(0, self._finish_preprocess_ok, str(out_root), elapsed_text)
            except Exception as exc:
                elapsed_seconds = time.perf_counter() - started_at
                self.after(0, self.append_log, f"[总耗时] 预处理用时={format_elapsed(elapsed_seconds)} ({elapsed_seconds:.1f}s)")
                self.after(0, self._finish_err, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _prepare_book_gpu(self, working_pdf: Path, work_dir: Path, page_count: int) -> dict[str, object]:
        """Line A (GPU producer): anchor + candidate scan + build_page_map for batch dual-line pipelining."""
        def log(msg: str) -> None:
            self.after(0, self.append_log, f"[{working_pdf.name}] {msg}")

        ok_safe, safe_reason, _ = check_pdf_safety(working_pdf)
        if not ok_safe:
            raise RuntimeError(f"安全保险拦截: {safe_reason}")
        if detect_vertical_text_pdf(working_pdf):
            raise RuntimeError("入口预检拦截: 暂不支持竖排排版书籍")
        if detect_2up_spread_pdf(working_pdf):
            raise RuntimeError("入口预检拦截: 暂不支持双排宽页扫描书籍")
        ocr_ver_pre = str(getattr(self, "_ocr_version", FAST_OCR_VERSION) or FAST_OCR_VERSION)
        ocr_pre, _ = build_ocr("ch", ocr_ver_pre, FAST_DEVICE_MODE)
        with _GPU_OCR_LOCK:
            rtl_spread, reverse_order = detect_reading_order(working_pdf, ocr_pre, logger=log)
        if rtl_spread or reverse_order:
            raise RuntimeError(f"入口预检拦截: 暂不支持右开或倒序排版书籍 (右开={rtl_spread}, 倒序={reverse_order})")

        def call_llm_line_a(stage: str, prompt: str, image_paths: list[Path]) -> str:
            trace_path = work_dir / "llm_trace.md"
            api_base = self.api_base_var.get().strip()
            model = self.model_var.get().strip()
            reply = chat_with_images(
                api_base=api_base,
                api_key=self.api_key_var.get().strip(),
                model=model,
                prompt=prompt,
                image_paths=image_paths,
                timeout_sec=self._llm_timeout_sec(),
                enable_thinking=False,
                use_global_semaphore=False,
            )
            append_llm_trace(
                trace_path=trace_path,
                stage=stage,
                api_base=api_base,
                model=model,
                prompt=prompt,
                reply=reply,
                image_paths=image_paths,
                event="响应",
            )
            return reply

        total_pages = page_count
        if total_pages < 7:
            raise RuntimeError("PDF页数过少，无法按M-3/M/M+3建立中间页锚点")

        scan_lang = "ch"
        ocr_ver = str(getattr(self, "_ocr_version", FAST_OCR_VERSION) or FAST_OCR_VERSION)
        ocr_toc, toc_device = build_ocr(scan_lang, ocr_ver, FAST_DEVICE_MODE)
        ocr_scan = ocr_toc
        self.after(0, self.append_log, f"[OCR] model={ocr_ver}, toc-device={toc_device}, scan-device={toc_device}, lang={scan_lang}")

        with _GPU_OCR_LOCK:
            mv_info = detect_multivolume_skeleton(
                pdf_path=working_pdf,
                total_pages=total_pages,
                ocr=ocr_scan,
                scale=FAST_OCR_SCALE,
                logger=log,
            )
        layout_profile = BookLayoutProfile(
            reverse_order=False,
            is_vertical_text=False,
            learned_slots=tuple(mv_info.get("learned_slots") or ("TOP", "BOTTOM")),
            single_offset=mv_info.get("single_offset") if isinstance(mv_info.get("single_offset"), int) else None,
        )
        log(f"[版式画像] 横排正常顺序, 槽位={layout_profile.learned_slots}")
        if mv_info.get("is_multivolume"):
            return {
                "is_multivolume": True,
                "volumes": mv_info["volumes"],
                "layout_profile": layout_profile,
                "total_pages": total_pages,
            }

        mid_physical = max(4, min(total_pages - 3, total_pages // 2))
        mid_printed: int | None = None
        if layout_profile.single_offset is not None:
            cand_mid_printed = mid_physical - layout_profile.single_offset
            if 1 <= cand_mid_printed <= total_pages + 500:
                mid_printed = cand_mid_printed
                log(f"[页码映射] 复用单册骨架共振锚点: 物理页 {mid_physical} -> 印刷页 {mid_printed} (offset={layout_profile.single_offset})")
        if mid_printed is None and ocr_scan is not None:
            local_hits: list[tuple[int, int, float]] = []
            with _GPU_OCR_LOCK:
                d = fitz.open(working_pdf)
                try:
                    for delta in (-6, -3, 0, 3, 6):
                        cand_phys = mid_physical + delta
                        if not (1 <= cand_phys <= total_pages):
                            continue
                        printed_val, score, _ = recognize_printed_page_no(
                            d.load_page(cand_phys - 1),
                            ocr=ocr_scan,
                            scale=FAST_OCR_SCALE,
                            expected_printed_page=None,
                            max_printed_page=total_pages + 500,
                        )
                        if printed_val is not None and score >= 4.0:
                            local_hits.append((cand_phys, printed_val, score))
                finally:
                    d.close()
            if len(local_hits) >= 2:
                offset_groups: dict[int, list[tuple[int, int, float]]] = {}
                for phys_p, prt_p, sc in local_hits:
                    offset_groups.setdefault(phys_p - prt_p, []).append((phys_p, prt_p, sc))
                best_offset, best_group = max(
                    offset_groups.items(),
                    key=lambda item: (len(item[1]), sum(x[2] for x in item[1])),
                )
                if len(best_group) >= 2:
                    mid_printed = mid_physical - best_offset
                    log(f"[页码映射] 本地窄带OCR中间锚点命中: 物理页 {mid_physical} -> 印刷页 {mid_printed} (offset={best_offset}, 命中={len(best_group)}页)")

        if mid_printed is None:
            anchor_images: list[Path] = []
            d = fitz.open(working_pdf)
            try:
                for physical_page in (mid_physical - 3, mid_physical, mid_physical + 3):
                    p = work_dir / f"mid_anchor_{physical_page:04d}.png"
                    d.load_page(physical_page - 1).get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False).save(p)
                    anchor_images.append(p)
            finally:
                d.close()
            anchor_reply = call_llm_line_a("中间页页码锚点识别", DEFAULT_MID_PAGE_ANCHOR_PROMPT, anchor_images)
            anchor_page_map = extract_mid_page_anchor_map(anchor_reply)
            mid_printed = infer_mid_printed_page(anchor_page_map)
            log(f"[页码映射] 中间锚点: 物理页 {mid_physical} -> 印刷页 {mid_printed}, 三页结果={anchor_page_map}")

        inferred_body_start = mid_physical - mid_printed + 1
        if mid_printed > mid_physical:
            inferred_body_start = min(total_pages, max(2, min(40, total_pages // 5)))
        elif not (1 <= inferred_body_start <= total_pages):
            raise RuntimeError(
                f"大模型中间页锚点推断出的正文首页不合理：物理页{mid_physical}->印刷页{mid_printed}, 正文首页={inferred_body_start}"
            )
        body_start_physical = inferred_body_start
        front_page_texts: dict[int, str] = {}
        with _GPU_OCR_LOCK:
            candidate_rows = scan_toc_candidate_pages(
                pdf_path=working_pdf,
                ocr=ocr_toc,
                scale=FAST_OCR_SCALE,
                search_end_idx=body_start_physical - 2,
                profile=None,
                logger=log,
                should_stop=self.stop_event.is_set,
                front_page_texts=front_page_texts,
            )
        all_candidate_physical_pages = [int(row["physical_page"]) for row in candidate_rows]
        selected_candidate_rows = (
            keep_first_candidates_per_consecutive_run(candidate_rows, keep_count=3)
            if len(candidate_rows) > 6
            else candidate_rows
        )
        candidate_physical_pages = [int(row["physical_page"]) for row in selected_candidate_rows]
        candidate_images: list[Path] = []
        d = fitz.open(working_pdf)
        try:
            for physical_page in candidate_physical_pages:
                p = work_dir / f"toc_start_candidate_{physical_page:04d}.png"
                _save_watermarked_candidate_png(d.load_page(physical_page - 1), FAST_OCR_SCALE, physical_page, p)
                candidate_images.append(p)
        finally:
            d.close()

        with _GPU_OCR_LOCK:
            page_map_path, pm_body_start, page_offset = build_page_map(
                pdf_path=working_pdf,
                total_pages=total_pages,
                toc_start_physical_page=1,
                ocr=ocr_scan,
                scale=FAST_OCR_SCALE,
                out_dir=work_dir,
                logger=log,
                should_stop=self.stop_event.is_set,
                anchor_physical_page=mid_physical,
                anchor_printed_page=mid_printed,
                learned_slots=layout_profile.learned_slots,
            )
        return {
            "ocr_scan": ocr_scan,
            "layout_profile": layout_profile,
            "body_start_physical": body_start_physical,
            "front_page_texts": front_page_texts,
            "candidate_rows": candidate_rows,
            "all_candidate_physical_pages": all_candidate_physical_pages,
            "selected_candidate_rows": selected_candidate_rows,
            "candidate_physical_pages": candidate_physical_pages,
            "candidate_images": candidate_images,
            "page_map_result": (page_map_path, pm_body_start, page_offset),
        }

    def _process_multivolume_pdf(
        self,
        working_pdf: Path,
        out_pdf: Path,
        work_dir: Path,
        total_pages: int,
        threshold: int,
        volumes: list[dict[str, int]],
        call_llm: Callable[[str, str, list[Path]], str],
        call_content_llm: Callable[[str, str, list[Path]], str],
        log: Callable[[str], None],
    ) -> str:
        t_mv0 = time.perf_counter()
        vol_tocs: list[tuple[dict[str, int], list[tuple[int, str, int]]]] = []
        d = fitz.open(working_pdf)
        try:
            for vol in volumes:
                vid = int(vol["volume_id"])
                g_start = int(vol["gap_start"])
                g_end = int(vol["gap_end"])
                if g_end < g_start:
                    vol_tocs.append((vol, []))
                    continue
                if g_end - g_start + 1 > 30:
                    g_start = max(g_start, g_end - 29)
                    log(f"[多册目录] 第{vid}册断层过长，自动收窄至正文前 30 页: {g_start}-{g_end}")
                vol_dir = work_dir / f"vol_{vid:02d}"
                vol_dir.mkdir(parents=True, exist_ok=True)
                vol_images: list[Path] = []
                for pno in range(g_start, g_end + 1):
                    p = vol_dir / f"toc_{pno:04d}.jpg"
                    pg = d.load_page(pno - 1)
                    eff_scale = normalized_scale(pg, TARGET_TOC_LONG_SIDE)
                    pix = pg.get_pixmap(matrix=fitz.Matrix(eff_scale, eff_scale), alpha=False)
                    if pix.n > 3:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    pix.save(p, jpg_quality=85)
                    vol_images.append(p)
                log(f"[多册目录] 第{vid}册断层直通 S1: pages={g_start}-{g_end} ({len(vol_images)}页)")
                try:
                    t_v0 = time.perf_counter()
                    toc_reply = self._recognize_toc_images(
                        vol_images, "", vol_dir, call_llm, call_content_llm
                    )
                    toc_text = extract_toc_block(toc_reply)
                    if not toc_text.strip():
                        vol_tocs.append((vol, []))
                        continue
                    toc_md = vol_dir / "toc_clean.md"
                    toc_md.write_text(toc_text.strip() + "\n", encoding="utf-8")
                    items = fold_brief_toc_if_present(parse_toc_markdown(toc_md))
                    log(f"[多册目录] 第{vid}册识别完成: {len(items)} 条 ({time.perf_counter() - t_v0:.1f}s)")
                    vol_tocs.append((vol, items))
                except Exception as exc:
                    log(f"[多册目录] 第{vid}册断层未检出独立目录 ({exc})，将尝试复用前册总目录")
                    vol_tocs.append((vol, []))
        finally:
            d.close()

        non_empty = [items for _v, items in vol_tocs if items]
        if not non_empty:
            raise RuntimeError("多册合订本各断层均未识别出有效目录")

        toc_rows: list[list[object]] = []
        if len(non_empty) == 1 and vol_tocs[0][1] and len(volumes) >= 2:
            # Master TOC at Volume 1 with page-number reset across volumes
            cur_idx = 0
            prev_prt = 0
            for lvl, title, prt in vol_tocs[0][1]:
                if prev_prt >= 30 and prt <= 15 and cur_idx + 1 < len(volumes):
                    cur_idx += 1
                    log(f"[多册映射] 检测到总目录页码重置 ({prev_prt} -> {prt})，切换至第{volumes[cur_idx]['volume_id']}册 offset={volumes[cur_idx]['offset']}")
                vol = volumes[cur_idx]
                phys = max(int(vol["gap_start"]), min(int(vol["body_end"]), int(prt) + int(vol["offset"])))
                toc_rows.append([max(1, int(lvl)), title, phys])
                prev_prt = int(prt)
        else:
            for vol, items in vol_tocs:
                if not items:
                    continue
                vid = int(vol["volume_id"])
                toc_rows.append([1, f"第{vid}册", int(vol["body_start"])])
                for lvl, title, prt in items:
                    phys = max(int(vol["gap_start"]), min(int(vol["body_end"]), int(prt) + int(vol["offset"])))
                    toc_rows.append([max(2, int(lvl) + 1), title, phys])

        target_source_pdf = working_pdf

        page_map_path = work_dir / "page_map.json"
        page_map_path.write_text(
            json.dumps(
                {
                    "mode": "multivolume",
                    "total_pages": total_pages,
                    "volumes": volumes,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        prev_lvl = 0
        for row in toc_rows:
            lvl = max(1, min(int(row[0]), prev_lvl + 1))
            row[0] = lvl
            prev_lvl = lvl

        tmp_out = out_pdf.with_suffix(out_pdf.suffix + ".tmp")
        if tmp_out.exists():
            tmp_out.unlink()
        doc = fitz.open(target_source_pdf)
        try:
            doc.set_toc(toc_rows)
            doc.save(tmp_out, garbage=0, deflate=False)
        finally:
            doc.close()
        tmp_out.replace(out_pdf)

        _write_text(
            work_dir / "process_meta.txt",
            [
                f"source={working_pdf}",
                f"output={out_pdf}",
                f"page_count={total_pages}",
                f"toc_threshold={threshold}",
                f"toc_method=multivolume_short_gap",
                f"volumes={len(volumes)}",
                f"page_map={page_map_path.name}",
                f"toc_items={len(toc_rows)}",
                f"multivolume_elapsed={time.perf_counter() - t_mv0:.1f}s",
            ],
        )
        return f"toc_items={len(toc_rows)}, volumes={len(volumes)}, page_map={page_map_path.name}"

    def _process_pdf(
        self,
        working_pdf: Path,
        out_pdf: Path,
        work_dir: Path,
        page_count: int,
        threshold: int,
        gpu_prep_future: Future[dict[str, object]] | None = None,
    ) -> str:
        def log(msg: str) -> None:
            self.after(0, self.append_log, f"[{working_pdf.name}] {msg}")

        ok_safe, safe_reason, _ = check_pdf_safety(working_pdf)
        if not ok_safe:
            raise RuntimeError(f"安全保险拦截: {safe_reason}")
        if detect_vertical_text_pdf(working_pdf):
            raise RuntimeError("入口预检拦截: 暂不支持竖排排版书籍")
        if detect_2up_spread_pdf(working_pdf):
            raise RuntimeError("入口预检拦截: 暂不支持双排宽页扫描书籍")
        ocr_ver_pre = str(getattr(self, "_ocr_version", FAST_OCR_VERSION) or FAST_OCR_VERSION)
        ocr_pre, _ = build_ocr("ch", ocr_ver_pre, FAST_DEVICE_MODE)
        with _GPU_OCR_LOCK:
            rtl_spread, reverse_order = detect_reading_order(working_pdf, ocr_pre, logger=log)
        if rtl_spread or reverse_order:
            raise RuntimeError(f"入口预检拦截: 暂不支持右开或倒序排版书籍 (右开={rtl_spread}, 倒序={reverse_order})")

        def ensure_not_stopped() -> None:
            if self.stop_event.is_set():
                raise RuntimeError("用户请求停止")

        def call_llm(stage: str, prompt: str, image_paths: list[Path]) -> str:
            trace_path = work_dir / "llm_trace.md"
            api_base = self.api_base_var.get().strip()
            model = self.model_var.get().strip()
            append_llm_trace(
                trace_path=trace_path,
                stage=stage,
                api_base=api_base,
                model=model,
                prompt=prompt,
                reply="请求已发送，等待服务端返回。",
                image_paths=image_paths,
                event="请求",
            )
            try:
                reply = chat_with_images(
                    api_base=api_base,
                    api_key=self.api_key_var.get().strip(),
                    model=model,
                    prompt=prompt,
                    image_paths=image_paths,
                    timeout_sec=self._llm_timeout_sec(),
                    enable_thinking=False,
                )
            except Exception as exc:
                append_llm_trace(
                    trace_path=trace_path,
                    stage=stage,
                    api_base=api_base,
                    model=model,
                    prompt=prompt,
                    reply=f"{type(exc).__name__}: {exc}",
                    image_paths=image_paths,
                    event="异常",
                )
                raise
            append_llm_trace(
                trace_path=trace_path,
                stage=stage,
                api_base=api_base,
                model=model,
                prompt=prompt,
                reply=reply,
                image_paths=image_paths,
                event="响应",
            )
            return reply

        def call_content_llm(stage: str, prompt: str, image_paths: list[Path]) -> str:
            trace_path = work_dir / "llm_trace.md"
            api_base = self.content_api_base_var.get().strip()
            api_key = self.content_api_key_var.get().strip()
            model = self.content_model_var.get().strip()
            if not api_base or not api_key or not model:
                raise RuntimeError("请完整填写二阶段API地址、API密钥和模型")
            append_llm_trace(
                trace_path=trace_path,
                stage=stage,
                api_base=api_base,
                model=model,
                prompt=prompt,
                reply="请求已发送，等待服务端返回。",
                image_paths=image_paths,
                event="请求",
            )
            try:
                reply = chat_with_images(
                    api_base=api_base,
                    api_key=api_key,
                    model=model,
                    prompt=prompt,
                    image_paths=image_paths,
                    timeout_sec=self._llm_timeout_sec(),
                    enable_thinking=False,
                )
            except Exception as exc:
                append_llm_trace(
                    trace_path=trace_path,
                    stage=stage,
                    api_base=api_base,
                    model=model,
                    prompt=prompt,
                    reply=f"{type(exc).__name__}: {exc}",
                    image_paths=image_paths,
                    event="异常",
                )
                raise
            append_llm_trace(
                trace_path=trace_path,
                stage=stage,
                api_base=api_base,
                model=model,
                prompt=prompt,
                reply=reply,
                image_paths=image_paths,
                event="响应",
            )
            return reply

        doc = fitz.open(working_pdf)
        try:
            total_pages = doc.page_count
        finally:
            doc.close()

        page_map_pool: ThreadPoolExecutor | None = None
        page_map_future: Future[tuple[Path, int, int]] | None = None
        precomputed_page_map: tuple[Path, int, int] | None = None
        if gpu_prep_future is not None:
            prep = gpu_prep_future.result()
            layout_profile = prep.get("layout_profile") if isinstance(prep.get("layout_profile"), BookLayoutProfile) else BookLayoutProfile()
            if prep.get("is_multivolume"):
                return self._process_multivolume_pdf(
                    working_pdf=working_pdf,
                    out_pdf=out_pdf,
                    work_dir=work_dir,
                    total_pages=int(prep.get("total_pages") or total_pages),
                    threshold=threshold,
                    volumes=prep["volumes"],
                    call_llm=call_llm,
                    call_content_llm=call_content_llm,
                    log=log,
                )
            ocr_scan = prep["ocr_scan"]
            body_start_physical = int(prep["body_start_physical"])
            front_page_texts = prep["front_page_texts"]
            candidate_rows = prep["candidate_rows"]
            all_candidate_physical_pages = prep["all_candidate_physical_pages"]
            selected_candidate_rows = prep["selected_candidate_rows"]
            candidate_physical_pages = prep["candidate_physical_pages"]
            candidate_images = prep["candidate_images"]
            precomputed_page_map = prep["page_map_result"]
            candidate_report_path = work_dir / "toc_start_candidates.json"
            self.after(0, self.append_log, f"[目录候选] 规则命中={all_candidate_physical_pages}")
            self.after(0, self.append_log, f"[目录候选] 送往大模型={candidate_physical_pages}")
        else:
            scan_lang = "ch"
            ocr_ver = str(getattr(self, "_ocr_version", FAST_OCR_VERSION) or FAST_OCR_VERSION)
            ocr_toc, toc_device = build_ocr(scan_lang, ocr_ver, FAST_DEVICE_MODE)
            ocr_scan = ocr_toc
            scan_device = toc_device
            self.after(0, self.append_log, f"[OCR] model={ocr_ver}, toc-device={toc_device}, scan-device={scan_device}, lang={scan_lang}")

            if total_pages < 7:
                raise RuntimeError("PDF页数过少，无法按M-3/M/M+3建立中间页锚点")

            ensure_not_stopped()
            with _GPU_OCR_LOCK:
                mv_info = detect_multivolume_skeleton(
                    pdf_path=working_pdf,
                    total_pages=total_pages,
                    ocr=ocr_scan,
                    scale=FAST_OCR_SCALE,
                    logger=log,
                )
            layout_profile = BookLayoutProfile(
                reverse_order=False,
                is_vertical_text=False,
                learned_slots=tuple(mv_info.get("learned_slots") or ("TOP", "BOTTOM")),
                single_offset=mv_info.get("single_offset") if isinstance(mv_info.get("single_offset"), int) else None,
            )
            log(f"[版式画像] 横排正常顺序, 槽位={layout_profile.learned_slots}")
            if mv_info.get("is_multivolume"):
                return self._process_multivolume_pdf(
                    working_pdf=working_pdf,
                    out_pdf=out_pdf,
                    work_dir=work_dir,
                    total_pages=total_pages,
                    threshold=threshold,
                    volumes=mv_info["volumes"],
                    call_llm=call_llm,
                    call_content_llm=call_content_llm,
                    log=log,
                )

            mid_physical = max(4, min(total_pages - 3, total_pages // 2))
            mid_printed: int | None = None
            anchor_page_map: dict[str, int | None] = {}
            single_off = mv_info.get("single_offset")
            if isinstance(single_off, int):
                cand_mid_printed = mid_physical - single_off
                if 1 <= cand_mid_printed <= total_pages + 500:
                    mid_printed = cand_mid_printed
                    self.after(
                        0,
                        self.append_log,
                        f"[页码映射] 复用单册骨架共振锚点: 物理页 {mid_physical} -> 印刷页 {mid_printed} (offset={single_off})",
                    )
            if mid_printed is None and ocr_scan is not None:
                local_hits: list[tuple[int, int, float]] = []
                with _GPU_OCR_LOCK:
                    d = fitz.open(working_pdf)
                    try:
                        for delta in (-6, -3, 0, 3, 6):
                            cand_phys = mid_physical + delta
                            if not (1 <= cand_phys <= total_pages):
                                continue
                            printed_val, score, _ = recognize_printed_page_no(
                                d.load_page(cand_phys - 1),
                                ocr=ocr_scan,
                                scale=FAST_OCR_SCALE,
                                expected_printed_page=None,
                                max_printed_page=total_pages + 500,
                            )
                            if printed_val is not None and score >= 4.0:
                                local_hits.append((cand_phys, printed_val, score))
                    finally:
                        d.close()
                if len(local_hits) >= 2:
                    offset_groups: dict[int, list[tuple[int, int, float]]] = {}
                    for phys_p, prt_p, sc in local_hits:
                        offset_groups.setdefault(phys_p - prt_p, []).append((phys_p, prt_p, sc))
                    best_offset, best_group = max(
                        offset_groups.items(),
                        key=lambda item: (len(item[1]), sum(x[2] for x in item[1])),
                    )
                    if len(best_group) >= 2:
                        mid_printed = mid_physical - best_offset
                        self.after(
                            0,
                            self.append_log,
                            f"[页码映射] 本地窄带OCR中间锚点命中: 物理页 {mid_physical} -> 印刷页 {mid_printed} (offset={best_offset}, 命中={len(best_group)}页)",
                        )

            if mid_printed is None:
                anchor_images: list[Path] = []
                d = fitz.open(working_pdf)
                try:
                    for physical_page in (mid_physical - 3, mid_physical, mid_physical + 3):
                        p = work_dir / f"mid_anchor_{physical_page:04d}.png"
                        pg = d.load_page(physical_page - 1)
                        eff_scale = normalized_scale(pg, TARGET_TOC_LONG_SIDE)
                        pg.get_pixmap(matrix=fitz.Matrix(eff_scale, eff_scale), alpha=False).save(p)
                        anchor_images.append(p)
                finally:
                    d.close()

                anchor_reply = call_llm("中间页页码锚点识别", DEFAULT_MID_PAGE_ANCHOR_PROMPT, anchor_images)
                anchor_page_map = extract_mid_page_anchor_map(anchor_reply)
                mid_printed = infer_mid_printed_page(anchor_page_map)
                self.after(0, self.append_log, f"[页码映射] 中间锚点: 物理页 {mid_physical} -> 印刷页 {mid_printed}, 三页结果={anchor_page_map}")

            inferred_body_start = mid_physical - mid_printed + 1
            if mid_printed > mid_physical:
                inferred_body_start = min(total_pages, max(2, min(40, total_pages // 5)))
                self.after(
                    0,
                    self.append_log,
                    f"[正文] 检测到续卷(offset={mid_physical - mid_printed})，使用前段扫描上界={inferred_body_start}",
                )
            elif not (1 <= inferred_body_start <= total_pages):
                raise RuntimeError(
                    "大模型中间页锚点推断出的正文首页不合理："
                    f"物理页{mid_physical}->印刷页{mid_printed}, 正文首页={inferred_body_start}"
                )
            else:
                self.after(0, self.append_log, f"[正文] 锚点推断正文首页={inferred_body_start}")

            body_start_physical = inferred_body_start
            front_page_texts = {}
            range_mode = str(getattr(self, "_toc_range_mode", "auto") or "auto").strip().lower()
            use_direct_range = range_mode == "direct" or (range_mode == "auto" and (body_start_physical - 1) <= 24)
            if use_direct_range:
                candidate_rows = []
                all_candidate_physical_pages = []
                selected_candidate_rows = []
                candidate_physical_pages = []
                candidate_images = []
                candidate_report_path = work_dir / "toc_start_candidates.json"
                self.after(0, self.append_log, f"[目录范围] 直通模式 ({range_mode}, {body_start_physical - 1}页): pages=1-{body_start_physical - 1}")
            else:
                with _GPU_OCR_LOCK:
                    candidate_rows = scan_toc_candidate_pages(
                        pdf_path=working_pdf,
                        ocr=ocr_toc,
                        scale=FAST_OCR_SCALE,
                        search_end_idx=body_start_physical - 2,
                        profile=None,
                        logger=log,
                        should_stop=self.stop_event.is_set,
                        front_page_texts=front_page_texts,
                    )
                all_candidate_physical_pages = [int(row["physical_page"]) for row in candidate_rows]
                selected_candidate_rows = (
                    keep_first_candidates_per_consecutive_run(candidate_rows, keep_count=3)
                    if len(candidate_rows) > 6
                    else candidate_rows
                )
                candidate_physical_pages = [int(row["physical_page"]) for row in selected_candidate_rows]
                candidate_report_path = work_dir / "toc_start_candidates.json"
                candidate_report_path.write_text(
                    json.dumps(
                        {
                            "正文首页": body_start_physical,
                            "规则命中的全部候选页": candidate_rows,
                            "送往大模型的候选页": selected_candidate_rows,
                            "大模型判定目录首页": None,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                self.after(0, self.append_log, f"[目录候选] 规则命中={all_candidate_physical_pages}")
                self.after(0, self.append_log, f"[目录候选] 送往大模型={candidate_physical_pages}")

                candidate_images = []
                d = fitz.open(working_pdf)
                try:
                    for physical_page in candidate_physical_pages:
                        p = work_dir / f"toc_start_candidate_{physical_page:04d}.png"
                        _save_watermarked_candidate_png(
                            d.load_page(physical_page - 1),
                            FAST_OCR_SCALE,
                            physical_page,
                            p,
                        )
                        candidate_images.append(p)
                finally:
                    d.close()

            def _build_page_map_locked(**kwargs: Any):
                with _GPU_OCR_LOCK:
                    return build_page_map(**kwargs)

            page_map_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="page-map")
            page_map_future = page_map_pool.submit(
                _build_page_map_locked,
                pdf_path=working_pdf,
                total_pages=total_pages,
                toc_start_physical_page=1,
                ocr=ocr_scan,
                scale=FAST_OCR_SCALE,
                out_dir=work_dir,
                logger=log,
                should_stop=self.stop_event.is_set,
                anchor_physical_page=mid_physical,
                anchor_printed_page=mid_printed,
                learned_slots=layout_profile.learned_slots,
            )
        try:
            toc_start_reply = ""
            toc_start_physical = None
            fallback_reason = ""
            if candidate_physical_pages:
                ensure_not_stopped()
                toc_start_prompt = build_toc_start_prompt(candidate_physical_pages)
                toc_start_reply = call_llm("目录首页判断", toc_start_prompt, candidate_images)
                try:
                    toc_start_physical = extract_toc_start_page(toc_start_reply, candidate_physical_pages)
                    if not (1 <= toc_start_physical < body_start_physical):
                        raise RuntimeError(
                            f"大模型判定的目录首页不合理：目录首页={toc_start_physical}, "
                            f"正文首页={body_start_physical}"
                        )
                except RuntimeError as exc:
                    toc_start_physical = None
                    fallback_reason = str(exc)
            else:
                fallback_reason = f"正文首页 {body_start_physical} 之前没有页面命中目录候选规则"
            candidate_report_path.write_text(
                json.dumps(
                    {
                        "正文首页": body_start_physical,
                        "规则命中的全部候选页": candidate_rows,
                        "送往大模型的候选页": selected_candidate_rows,
                        "大模型原始回复": toc_start_reply,
                        "大模型判定目录首页": toc_start_physical,
                        "兜底原因": fallback_reason,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            toc_start_idx = toc_start_physical - 1 if toc_start_physical is not None else 0
            toc_end_idx = body_start_physical - 2
            if not fallback_reason and all_candidate_physical_pages:
                last_cand_phys = max(all_candidate_physical_pages)
                # Keep 1 trailing buffer page after last candidate hit, trimming long non-TOC prefaces before body
                if last_cand_phys + 2 < body_start_physical and last_cand_phys >= toc_start_idx:
                    toc_end_idx = min(toc_end_idx, last_cand_phys)

            if fallback_reason:
                log(f"[目录兜底] {fallback_reason}")
                log(f"[目录兜底] 将正文前全部页面 1-{body_start_physical - 1} 一次发送给视觉模型识别并整理")
                (work_dir / "toc_fallback.json").write_text(
                    json.dumps({"触发原因": fallback_reason, "正文首页": body_start_physical,
                                "发送物理页码": list(range(1, body_start_physical)), "状态": "等待识别"},
                               ensure_ascii=False, indent=2), encoding="utf-8",
                )
            else:
                log(f"[目录] 大模型判定目录首页={toc_start_physical}")

            toc_images: list[Path] = []
            d = fitz.open(working_pdf)
            try:
                for pno in range(toc_start_idx, toc_end_idx + 1):
                    ensure_not_stopped()
                    p = work_dir / f"toc_{pno + 1:04d}.jpg"
                    pg = d.load_page(pno)
                    eff_scale = normalized_scale(pg, TARGET_TOC_LONG_SIDE)
                    pix = pg.get_pixmap(matrix=fitz.Matrix(eff_scale, eff_scale), alpha=False)
                    if pix.n > 3:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    pix.save(p, jpg_quality=85)
                    toc_images.append(p)
            finally:
                d.close()
            ensure_not_stopped()
            page_densities = {
                int(row["physical_page"]): int(row.get("edge_page_no_count") or 0)
                for row in candidate_rows
                if "physical_page" in row
            }
            reextracted_two_stage = False
            if fallback_reason:
                actual_toc_pages = list(range(toc_start_idx + 1, toc_end_idx + 2))
                toc_reply = self._recognize_toc_images(
                    toc_images,
                    "",
                    work_dir,
                    call_llm,
                    call_content_llm,
                    page_densities=page_densities,
                )
                reextracted_two_stage = True
                (work_dir / "toc_fallback.json").write_text(
                    json.dumps(
                        {
                            "触发原因": fallback_reason,
                            "正文首页": body_start_physical,
                            "发送物理页码": actual_toc_pages,
                            "状态": "两阶段并发兜底完成",
                            "实际目录物理页码": actual_toc_pages,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            else:
                actual_toc_pages = list(range(toc_start_idx + 1, toc_end_idx + 2))
                log(f"[目录] pages={toc_start_idx + 1}-{toc_end_idx + 1}, images={len(toc_images)}")
                toc_reply = self._recognize_toc_images(
                    toc_images,
                    "",
                    work_dir,
                    call_llm,
                    call_content_llm,
                    page_densities=page_densities,
                )
            ensure_not_stopped()
            toc_text = extract_toc_block(toc_reply)
            if not toc_text.strip():
                raise RuntimeError("目录块为空")
            toc_md = work_dir / "toc_clean.md"
            toc_md.write_text(toc_text.strip() + "\n", encoding="utf-8")
            toc_items = fold_brief_toc_if_present(parse_toc_markdown(toc_md))
            if not toc_items:
                raise RuntimeError("无法解析目录Markdown")

            if precomputed_page_map is not None:
                page_map_path, body_start_physical, page_offset = precomputed_page_map
            else:
                assert page_map_future is not None
                page_map_path, body_start_physical, page_offset = page_map_future.result()
            self.after(
                0,
                self.append_log,
                f"[页码映射] page_map={page_map_path.name}, body_start={body_start_physical}, offset={page_offset}",
            )
        finally:
            if page_map_pool is not None:
                page_map_pool.shutdown(wait=True)

        tmp_out = out_pdf.with_suffix(out_pdf.suffix + ".tmp")
        if tmp_out.exists():
            tmp_out.unlink()
        try:
            apply_toc(
                pdf_path=working_pdf,
                toc_items=toc_items,
                output_pdf=tmp_out,
                offset=page_offset,
                page_map_path=page_map_path,
                front_page_texts=front_page_texts,
                toc_physical_pages=set(actual_toc_pages),
            )
            tmp_out.replace(out_pdf)
            with _GPU_OCR_LOCK:
                matched_ch, checked_ch = spot_check_chapters(
                    out_pdf,
                    toc_items,
                    offset=page_offset,
                    page_map_path=page_map_path,
                    ocr=ocr_scan,
                    scale=FAST_OCR_SCALE,
                )
            if checked_ch > 0:
                log(f"[抽检] 章标题物理页校验: 命中 {matched_ch}/{checked_ch}")
            review_summary = work_dir / "toc_review_summary.md"
            if review_summary.exists():
                shutil.copy2(review_summary, work_dir / "toc_summary.md")
        except Exception:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except Exception:
                    pass
            raise

        _write_text(
            work_dir / "process_meta.txt",
            [
                f"source={working_pdf}",
                f"output={out_pdf}",
                f"page_count={page_count}",
                f"toc_threshold={threshold}",
                f"toc_start={toc_start_idx + 1}",
                f"toc_end={toc_end_idx + 1}",
                f"toc_start_candidates={candidate_physical_pages}",
                f"toc_method={'front_matter_fallback_two_stage' if (fallback_reason and reextracted_two_stage) else ('front_matter_fallback' if fallback_reason else 'candidate_two_stage')}",
                f"toc_physical_pages={actual_toc_pages}",
                f"page_map={page_map_path.name}",
                f"body_start={body_start_physical}",
                f"page_offset={page_offset}",
                f"toc_items={len(toc_items)}",
            ],
        )
        return f"toc_items={len(toc_items)}, page_map={page_map_path.name}, offset={page_offset}"

    def _recognize_toc_images(
        self,
        toc_images: list[Path],
        toc_prompt: str,
        work_dir: Path,
        call_llm: Callable[[str, str, list[Path]], str],
        call_content_llm: Callable[[str, str, list[Path]], str],
        page_densities: dict[int, int] | None = None,
    ) -> str:
        """按页密度均衡拆组并发识别目录，再按物理页顺序合并、整理。"""
        del toc_prompt
        global_concurrency = max(1, int(getattr(self, "_global_concurrency", 32) or 32))
        self.after(
            0,
            self.append_log,
            f"[两阶段目录识别] 共 {len(toc_images)} 页（长图拼接自适应切分，全局并发池={global_concurrency}）",
        )
        return recognize_two_stage(
            toc_images=toc_images,
            work_dir=work_dir,
            call_llm=call_llm,
            call_content_llm=call_content_llm,
            max_workers=global_concurrency,
            max_attempts=3,
            page_densities=page_densities,
            global_concurrency=global_concurrency,
        )

    def _write_reports(
        self,
        summary_path: Path,
        manifest_path: Path,
        jobs: list[PdfJobResult],
        out_root: Path,
        task_name: str = "处理",
        elapsed_seconds: float | None = None,
    ) -> None:
        status_counts: dict[str, int] = {}
        for job in jobs:
            status_counts[job.status] = status_counts.get(job.status, 0) + 1
        attachments_removed = sum(j.attachments_removed for j in jobs)
        needs_process = sum(1 for j in jobs if j.needs_process)
        no_need_process = sum(1 for j in jobs if j.status != "failed" and not j.needs_process)
        detail_jobs = jobs
        if task_name == "预处理":
            detail_jobs = [j for j in jobs if j.needs_process or j.status == "failed"]
        lines = [
            f"任务={task_name}",
            f"输出根目录={out_root}",
            f"文件总数={len(jobs)}",
            f"需要处理数量={needs_process}",
            f"无需处理数量={no_need_process}",
            f"清理附件数量={attachments_removed}",
            "",
            "统计:",
        ]
        if elapsed_seconds is not None:
            lines.extend([
                f"总耗时秒数={elapsed_seconds:.1f}",
                f"总耗时={format_elapsed(elapsed_seconds)}",
                "",
            ])
        for status, count in sorted(status_counts.items()):
            lines.append(f"{status_zh(status)}={count}")
        lines.append("")
        lines.append("需要处理文件:" if task_name == "预处理" else "文件明细:")
        for j in detail_jobs:
            lines.append(
                f"- 状态={status_zh(j.status)} 源文件={j.source} 相对路径={j.relative} "
                f"页数={j.page_count} 目录条目={j.toc_count}/{j.toc_threshold} "
                f"清理附件数量={j.attachments_removed} 需要处理={bool_zh(j.needs_process)}"
            )
            if j.error:
                lines.append(f"  错误={j.error}")
            if j.work_dir:
                lines.append(f"  中间件目录={j.work_dir}")
        _write_text(summary_path, lines)
        chinese_jobs = [
            {
                "状态": status_zh(j.status),
                "源文件": j.source,
                "输出文件": j.output,
                "相对路径": j.relative,
                "页数": j.page_count,
                "目录条目数": j.toc_count,
                "目录条目阈值": j.toc_threshold,
                "清理附件数量": j.attachments_removed,
                "需要处理": j.needs_process,
                "错误": j.error,
                "中间件目录": j.work_dir,
            }
            for j in jobs
        ]
        manifest_path.write_text(
            json.dumps(
                {
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "root": str(out_root),
                    "elapsed_seconds": round(elapsed_seconds, 1) if elapsed_seconds is not None else None,
                    "elapsed_hms": format_elapsed(elapsed_seconds) if elapsed_seconds is not None else None,
                    "jobs": [asdict(j) for j in jobs],
                    "创建时间": datetime.now().isoformat(timespec="seconds"),
                    "任务": task_name,
                    "输出根目录": str(out_root),
                    "文件总数": len(jobs),
                    "需要处理数量": needs_process,
                    "无需处理数量": no_need_process,
                    "清理附件数量": attachments_removed,
                    "总耗时秒数": round(elapsed_seconds, 1) if elapsed_seconds is not None else None,
                    "总耗时": format_elapsed(elapsed_seconds) if elapsed_seconds is not None else None,
                    "文件明细": chinese_jobs,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def start_recall(self) -> None:
        out_root = Path(self.out_dir_var.get().strip()) if self.out_dir_var.get().strip() else None
        if out_root is None or not out_root.exists():
            messagebox.showerror("参数错误", "请先填写并完成输出根目录处理")
            return
        manifest_paths = sorted(out_root.rglob("process_manifest.json"))
        if not manifest_paths:
            messagebox.showerror("参数错误", "未找到各PDF文件夹中的处理清单")
            return
        jobs: list[dict[str, object]] = []
        manifest_errors: list[str] = []
        for manifest_path in manifest_paths:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for job in manifest.get("jobs") or []:
                    if isinstance(job, dict):
                        row = dict(job)
                        row["_manifest_dir"] = str(manifest_path.parent)
                        jobs.append(row)
            except Exception as exc:
                manifest_errors.append(f"{manifest_path}: {exc}")
        if manifest_errors:
            messagebox.showerror("参数错误", "部分处理清单读取失败：\n" + "\n".join(manifest_errors))
            return
        allowed_sources: set[str] | None = None
        try:
            selected_pdfs, _batch_mode, _input_dir = self._collect_targets()
            allowed_sources = {str(path.resolve()).casefold() for path in selected_pdfs}
        except Exception:
            pass

        recall_pairs: dict[str, tuple[Path, Path]] = {}
        for job in jobs:
            source_value = job.get("source")
            manifest_dir_value = job.get("_manifest_dir")
            if not source_value or not manifest_dir_value:
                continue
            src = Path(str(source_value))
            if allowed_sources is not None and str(src.resolve()).casefold() not in allowed_sources:
                continue
            manifest_dir = Path(str(manifest_dir_value))
            recorded_output = Path(str(job["output"])) if job.get("output") else None
            canonical_output = manifest_dir / src.name
            root_output = out_root / src.name
            if recorded_output is not None and recorded_output.exists():
                out = recorded_output
            elif root_output.exists():
                out = root_output
            elif canonical_output.exists():
                out = canonical_output
            else:
                continue
            recall_pairs[str(src.resolve()).casefold()] = (src, out)

        if not recall_pairs:
            messagebox.showinfo("回迁", "没有可回迁的成功输出件")
            return

        self.append_log(f"[回迁清单] 找到 {len(recall_pairs)} 个实际存在的成功输出件")
        count = 0
        errors: list[str] = []
        for src, out in recall_pairs.values():
            try:
                if not out.exists():
                    raise FileNotFoundError(out)
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out, src)
                count += 1
                self.append_log(f"[回迁] {out} -> {src}")
            except Exception as exc:
                errors.append(f"{src}: {exc}")
                self.append_log(f"[回迁失败] {src}: {exc}")

        self.append_log(f"[回迁完成] success={count}, failed={len(errors)}")
        if errors:
            messagebox.showwarning("回迁完成", f"部分回迁失败：{len(errors)}")
        else:
            messagebox.showinfo("回迁完成", f"已回迁 {count} 个成功输出件")

    def _finish_preprocess_ok(self, out_path: str, elapsed_text: str | None = None) -> None:
        self._set_running(False)
        self.status_var.set("预处理完成")
        if elapsed_text:
            self.append_log(f"[预处理完成] 输出目录：{out_path}，总耗时：{elapsed_text}")
        else:
            self.append_log(f"[预处理完成] 输出目录：{out_path}")

    def _finish_inventory_ok(self, pending: int, skipped: int, errors: int) -> None:
        self._set_running(False)
        self.status_var.set(f"清单判断完成：需要处理 {pending} 个PDF")
        self.append_log(f"[清单判断结束] 需要处理={pending}，跳过={skipped}，失败={errors}")

    def _finish_ok(self, out_path: str, elapsed_text: str | None = None) -> None:
        self._set_running(False)
        self.status_var.set("完成")
        if elapsed_text:
            self.append_log(f"[完成] 输出：{out_path}，总耗时：{elapsed_text}")
        else:
            self.append_log(f"[完成] 输出：{out_path}")

    def _finish_err(self, err: str) -> None:
        self._set_running(False)
        self.status_var.set("失败")
        self.append_log(f"[错误] {err}")
        messagebox.showerror("运行失败", err)


class _SimpleVar:
    def __init__(self, value: object = "") -> None:
        self._value = value

    def get(self) -> object:
        return self._value


class _HeadlessApp(App):
    def __init__(self, cfg: dict[str, object], retain_intermediates: bool = True, force_rebuild: bool = False) -> None:
        self.stop_event = threading.Event()
        self.api_base_var = _SimpleVar(str(cfg.get("api_base", "https://dashscope.aliyuncs.com/compatible-mode/v1")))
        self.api_key_var = _SimpleVar(str(cfg.get("api_key", "")))
        self.model_var = _SimpleVar(str(cfg.get("model", "qwen3-vl-plus")))
        self.content_api_base_var = _SimpleVar(
            str(cfg.get("content_api_base", cfg.get("api_base", "https://dashscope.aliyuncs.com/compatible-mode/v1")))
        )
        self.content_api_key_var = _SimpleVar(str(cfg.get("content_api_key", cfg.get("api_key", ""))))
        self.content_model_var = _SimpleVar(str(cfg.get("content_model", "qwen3.7-flash")))
        self._timeout = int(cfg.get("llm_timeout_sec", 900) or 900)
        self._max_workers = int(cfg.get("max_workers", 32) or 32)
        self._global_concurrency = int(cfg.get("global_concurrency", 32) or 32)
        self._ocr_version = str(cfg.get("ocr_version", FAST_OCR_VERSION) or FAST_OCR_VERSION)
        self._toc_range_mode = str(cfg.get("toc_range_mode", "auto") or "auto")
        self.retain_intermediates_var = _SimpleVar(retain_intermediates)
        self.force_rebuild_toc_var = _SimpleVar(force_rebuild)

    def _llm_timeout_sec(self) -> int:
        return self._timeout

    def append_log(self, msg: str) -> None:
        print(msg, flush=True)

    def after(self, _delay: int, fn: Callable[..., object], *args: object) -> None:
        fn(*args)


def _run_cli(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if args.config:
        cfg_path = Path(args.config).resolve()
        if not cfg_path.exists():
            print(f"[错误] 配置文件不存在: {cfg_path}", file=sys.stderr)
            return 2
        cfg: dict[str, object] = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    else:
        cfg = load_api_config_from_2json()
        # Also pick up content_* keys from llm.json if present
        for cand in (Path(__file__).with_name("llm.json"), Path.cwd() / "llm.json"):
            if cand.exists():
                raw = json.loads(cand.read_text(encoding="utf-8-sig"))
                for k in ("content_api_base", "content_api_key", "content_model"):
                    if isinstance(raw.get(k), str) and raw[k].strip():
                        cfg.setdefault(k, raw[k].strip())
                break

    if not str(cfg.get("api_key", "")).strip():
        print("[错误] 未找到有效的 api_key，请通过 --config 指定 llm.json 或在工作目录放置 llm.json", file=sys.stderr)
        return 2

    if input_path.is_file() and input_path.suffix.lower() == ".pdf":
        pdfs = [input_path]
        base_dir = input_path.parent
    elif input_path.is_dir():
        pdfs = sorted(input_path.rglob("*.pdf"))
        base_dir = input_path
    else:
        print(f"[错误] 无效的输入路径: {input_path}", file=sys.stderr)
        return 2

    if not pdfs:
        print(f"[提示] 未找到任何 PDF 文件: {input_path}")
        return 0

    if args.ocr_version:
        cfg["ocr_version"] = args.ocr_version
    if args.max_workers:
        cfg["max_workers"] = args.max_workers
    if args.toc_range_mode:
        cfg["toc_range_mode"] = args.toc_range_mode
    retain = not args.no_keep_intermediates
    runner = _HeadlessApp(cfg, retain_intermediates=retain, force_rebuild=args.force)
    failed = 0

    prepared_cli: list[tuple[int, Path, Path, Path, int]] = []
    for idx, pdf in enumerate(pdfs, 1):
        rel_path = str(pdf.relative_to(base_dir))
        try:
            page_count = pdf_page_count(pdf)
            toc_count, numeric_toc_count = toc_item_stats(pdf)
            needs_proc = args.force or toc_count == 0 or (numeric_toc_count >= 20 and numeric_toc_count / max(1, toc_count) >= 0.8)
            if not needs_proc:
                print(f"[跳过] {pdf.name}: 已有正常目录（{toc_count} 条），如需重做请加 --force", flush=True)
                continue
            out_pdf = output_pdf_path(out_root, rel_path)
            out_pdf.parent.mkdir(parents=True, exist_ok=True)
            work_dir = book_work_dir(out_root, rel_path)
            work_dir.mkdir(parents=True, exist_ok=True)
            prepared_cli.append((idx, pdf, out_pdf, work_dir, page_count))
        except Exception as exc:
            print(f"[失败] {pdf.name}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            failed += 1

    use_dual_line = len(prepared_cli) >= 2
    gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lineA-gpu") if use_dual_line else None
    try:
        gpu_futures = (
            {
                idx: gpu_pool.submit(runner._prepare_book_gpu, pdf, work_dir, page_count)
                for idx, pdf, _out_pdf, work_dir, page_count in prepared_cli
            }
            if gpu_pool is not None
            else {}
        )
        for idx, pdf, out_pdf, work_dir, page_count in prepared_cli:
            print(f"\n[{idx}/{len(pdfs)}] 处理: {pdf.name}", flush=True)
            try:
                t0 = time.perf_counter()
                result = runner._process_pdf(
                    pdf,
                    out_pdf,
                    work_dir,
                    page_count,
                    20,
                    gpu_prep_future=gpu_futures.get(idx),
                )
                elapsed = time.perf_counter() - t0
                if not retain:
                    shutil.rmtree(work_dir, ignore_errors=True)
                print(f"[成功] {pdf.name} -> {out_pdf} ({result}, {elapsed:.1f}s)", flush=True)
            except Exception as exc:
                if out_pdf.exists():
                    try:
                        out_pdf.unlink()
                    except Exception:
                        pass
                if pdf.exists() and pdf.resolve() != out_pdf.resolve():
                    try:
                        shutil.copy2(pdf, out_pdf)
                    except Exception:
                        pass
                if work_dir.exists():
                    try:
                        (work_dir / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
                    except Exception:
                        pass
                print(f"[失败] {pdf.name}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                failed += 1
    finally:
        if gpu_pool is not None:
            gpu_pool.shutdown(wait=True)

    return 1 if failed else 0


def main(argv: list[str] | None = None) -> None:
    ensure_utf8_runtime()
    parser = argparse.ArgumentParser(
        prog="python -m pdf_toc_ultra",
        description="PDF 目录两阶段识别工具（不传参数时启动图形界面，传入 --input/--output 时以无界面命令行模式运行）",
    )
    parser.add_argument("--input", "-i", help="单本 PDF 路径或待处理 PDF 根目录（CLI 模式）")
    parser.add_argument("--output", "-o", help="输出根目录（CLI 模式必填）")
    parser.add_argument("--config", "-c", help="llm.json 配置文件路径（默认读取当前目录或包目录的 llm.json）")
    parser.add_argument("--force", action="store_true", help="强制清除已有目录并重新识别")
    parser.add_argument("--no-keep-intermediates", action="store_true", help="处理完成后不保留 .work_* 中间件目录")
    parser.add_argument(
        "--ocr-version",
        choices=("PP-OCRv4", "PP-OCRv5_mobile", "PP-OCRv5_server"),
        default=None,
        help="前端 OCR 模型版本：PP-OCRv4（默认）、PP-OCRv5_mobile 或 PP-OCRv5_server",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="一阶段目录并发组数上限（默认 16）",
    )
    parser.add_argument(
        "--toc-range-mode",
        choices=("auto", "direct", "narrow"),
        default="auto",
        help="目录范围策略：auto（<=24页直通，否则缩窄）、direct（整段直通S1）、narrow（先缩窄再S1）",
    )
    args = parser.parse_args(argv)

    if args.input:
        if not args.output:
            parser.error("CLI 模式下必须同时指定 --output / -o")
        sys.exit(_run_cli(args))

    App().mainloop()


if __name__ == "__main__":
    main()
