from __future__ import annotations

import os
import threading
from typing import Tuple

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("FLAGS_enable_pir_in_executor", "0")

import paddle
from paddleocr import PaddleOCR

FAST_OCR_LANG = "ch"
FAST_OCR_VERSION = "PP-OCRv4"
TOC_OCR_VERSION = "PP-OCRv4"
FAST_OCR_SCALE = 1.3
FAST_MAX_TOC_PAGES = 25
FAST_DEVICE_MODE = "auto"

_OCR_CACHE: dict[tuple[str, str, str], Tuple[PaddleOCR, str]] = {}
_OCR_CACHE_LOCK = threading.Lock()


def _build_ocr_with_device(lang: str, ocr_version: str, device: str) -> PaddleOCR:
    extra_kwargs: dict[str, str] = {}
    resolved_version = ocr_version
    if ocr_version == "PP-OCRv5_mobile":
        resolved_version = "PP-OCRv5"
        extra_kwargs["text_detection_model_name"] = "PP-OCRv5_mobile_det"
        extra_kwargs["text_recognition_model_name"] = "PP-OCRv5_mobile_rec"
    elif ocr_version == "PP-OCRv5_server":
        resolved_version = "PP-OCRv5"
        extra_kwargs["text_detection_model_name"] = "PP-OCRv5_server_det"
        extra_kwargs["text_recognition_model_name"] = "PP-OCRv5_server_rec"
    try:
        ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang=lang,
            ocr_version=resolved_version,
            device=device,
            enable_mkldnn=False,
            **extra_kwargs,
        )
    except TypeError:
        ocr = PaddleOCR(
            use_angle_cls=True,
            lang=lang,
            ocr_version=resolved_version,
            show_log=False,
            device=device,
            enable_mkldnn=False,
        )
    try:
        setattr(
            ocr,
            "_codex_ocr_info",
            {
                "ocr_version": ocr_version,
                "device": device,
                "lang": lang,
            },
        )
    except Exception:
        pass
    return ocr


def build_ocr(lang: str, ocr_version: str, device_mode: str = "auto") -> Tuple[PaddleOCR, str]:
    mode = (device_mode or "auto").lower()
    cache_key = (lang, ocr_version, mode)
    with _OCR_CACHE_LOCK:
        cached = _OCR_CACHE.get(cache_key)
        if cached is not None:
            return cached

        has_cuda = bool(getattr(paddle.device, "is_compiled_with_cuda", lambda: False)())
        if mode == "gpu":
            preferred = ["gpu:0", "gpu"]
        elif mode == "cpu":
            preferred = ["cpu"]
        else:
            preferred = (["gpu:0", "gpu"] if has_cuda else []) + ["cpu"]

        lang_candidates = [lang]
        if lang == "chinese_cht":
            lang_candidates.append("ch")

        last_err: Exception | None = None
        for candidate_lang in lang_candidates:
            for dev in preferred:
                try:
                    built = (_build_ocr_with_device(candidate_lang, ocr_version, dev), dev)
                    _OCR_CACHE[cache_key] = built
                    return built
                except AssertionError as exc:
                    if "ocr_version must in" in str(exc) and ocr_version == "PP-OCRv5":
                        built = (_build_ocr_with_device(candidate_lang, "PP-OCRv4", dev), dev)
                        _OCR_CACHE[cache_key] = built
                        return built
                    last_err = exc
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
        if last_err is not None:
            raise last_err
        raise RuntimeError("No valid device candidate for OCR initialization.")
