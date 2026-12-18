import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pdf_toc_ultra.models import BookSpec, RenderProfile, VolumeSpec
from pdf_toc_ultra.pipeline import check_toc_quality
from pdf_toc_ultra.triage import run_triage


class DecoupledArchitectureTests(unittest.TestCase):
    def test_book_spec_roundtrip_and_mapping(self) -> None:
        spec = BookSpec(
            pdf_path="book.pdf",
            total_pages=200,
            status="PASS",
            reason="ok",
            is_multivolume=False,
            learned_slots=("TOP",),
            render_profile=RenderProfile(max_long_side=2000, max_width=1400, scale=1.6),
            volumes=[VolumeSpec(1, 1, 10, 11, 200, 10)],
            page_map_data={"pages": {"1": 11, "50": 62}},
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "book_spec.json"
            spec.save(p)
            loaded = BookSpec.load(p)
        self.assertEqual(loaded.status, "PASS")
        self.assertEqual(loaded.learned_slots, ("TOP",))
        self.assertEqual(loaded.map_printed_to_physical(1, 1), 11)
        self.assertEqual(loaded.map_printed_to_physical(1, 50), 62)
        self.assertEqual(loaded.map_printed_to_physical(1, 20), 30)

    def test_check_toc_quality_floor(self) -> None:
        ok_empty, _ = check_toc_quality([], 100)
        self.assertFalse(ok_empty)
        ok_bad, _ = check_toc_quality([(1, "Ch1", 999), (1, "Ch2", 0)], 100)
        self.assertFalse(ok_bad)
        ok_good, warnings = check_toc_quality([(1, "Ch1", 10), (1, "Ch2", 20)], 100)
        self.assertTrue(ok_good)
        self.assertEqual(warnings, [])

    def test_triage_skip_and_reject_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp) / "work"
            pdf = Path(tmp) / "dummy.pdf"
            pdf.write_bytes(b"%PDF-1.4")

            with patch("pdf_toc_ultra.triage.pdf_page_count", return_value=120), patch(
                "pdf_toc_ultra.triage.toc_item_stats", return_value=(30, 0)
            ):
                spec_skip = run_triage(pdf, work_dir, ocr=None, force=False)
            self.assertEqual(spec_skip.status, "SKIP")

            with patch("pdf_toc_ultra.triage.pdf_page_count", return_value=4), patch(
                "pdf_toc_ultra.triage.toc_item_stats", return_value=(0, 0)
            ):
                spec_short = run_triage(pdf, work_dir, ocr=None, force=True)
            self.assertEqual(spec_short.status, "REJECT")
            self.assertIn("页数过少", spec_short.reason)


if __name__ == "__main__":
    unittest.main()
