from pathlib import Path
from contextlib import ExitStack
import json
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from pdf_toc_ultra.toc_recognition import (
    extract_final_toc,
    recognize_front_matter_toc,
)


class FallbackTests(unittest.TestCase):
    def run_reply(self, reply):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        images = [root / f"toc_{page:04d}.png" for page in range(1, 6)]
        client = Mock(return_value=reply)
        result = recognize_front_matter_toc(images, root, client)
        return result, root, images, client

    def test_all_images_sent_once_and_discontinuous_toc_preserved(self):
        content = "绪论 .... 1\n  神经检查 .... 3\n附录 .... 50"
        (wrapped, pages), root, images, client = self.run_reply(
            '<TOC_STATUS>FOUND</TOC_STATUS><TOC_PAGES>[2, 4]</TOC_PAGES>'
            f'<TOC_CONTENT>{content}</TOC_CONTENT><TOC_SUMMARY>神经病学。</TOC_SUMMARY>'
        )
        self.assertEqual(pages, [2, 4])
        self.assertEqual(extract_final_toc(wrapped), content)
        client.assert_called_once()
        self.assertEqual(client.call_args.args[2], images)
        self.assertIn("第 5 张图片 = PDF物理第 5 页", client.call_args.args[1])
        self.assertTrue((root / "toc_fallback_reply.md").exists())
        self.assertIn("神经病学。", (root / "toc_review_summary.md").read_text(encoding="utf-8"))

    def test_not_found_stops(self):
        with self.assertRaisesRegex(RuntimeError, "未找到目录.*只有前言正文"):
            self.run_reply('<TOC_STATUS>NOT_FOUND</TOC_STATUS><TOC_REASON>只有前言正文</TOC_REASON>')

    def test_invalid_physical_pages_rejected(self):
        for pages in ('[]', '[0]', '[6]', '[true]', '["2"]', '{}', 'not json'):
            with self.subTest(pages=pages), self.assertRaises(RuntimeError):
                self.run_reply(
                    f'<TOC_STATUS>FOUND</TOC_STATUS><TOC_PAGES>{pages}</TOC_PAGES>'
                    '<TOC_CONTENT>绪论 .... 1</TOC_CONTENT>'
                )

    def test_truncated_content_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "缺少完整"):
            self.run_reply('<TOC_STATUS>FOUND</TOC_STATUS><TOC_PAGES>[2]</TOC_PAGES><TOC_CONTENT>绪论 .... 1')

    def test_empty_front_matter_makes_no_request(self):
        client = Mock()
        with self.assertRaisesRegex(RuntimeError, "正文首页之前没有页面"):
            recognize_front_matter_toc([], Path("."), client)
        client.assert_not_called()


class MainRoutingTests(unittest.TestCase):
    def exercise_main(self, candidates, selection=None):
        # Exercise the actual main workflow with a tiny PDF and mocked OCR/API;
        # no GUI window, GPU model or paid service is started.
        import pdf_toc_ultra.main as main

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "source.pdf"
        output = root / "output.pdf"
        with main.fitz.open() as doc:
            for _ in range(10):
                doc.new_page(width=72, height=72)
            doc.save(source)
        app = Mock()
        app.stop_event.is_set.return_value = False
        for name in ('api_base_var', 'model_var', 'api_key_var'):
            getattr(app, name).get.return_value = "offline-test"
        app._recognize_toc_images.return_value = '<TOC_CONTENT_START>绪论 .... 1<TOC_CONTENT_END>'
        replies = ['<PAGE_CHECK_START>\nM-3=UNKNOWN\nM=2\nM+3=5\n<PAGE_CHECK_END>']
        if candidates:
            replies.append(selection)
        replies.append(
            '<TOC_STATUS>FOUND</TOC_STATUS><TOC_PAGES>[2]</TOC_PAGES>'
            '<TOC_CONTENT>绪论 .... 1</TOC_CONTENT><TOC_SUMMARY>教材目录。</TOC_SUMMARY>'
        )
        with ExitStack() as stack:
            stack.enter_context(patch.object(main, 'build_ocr', return_value=(None, 'mock')))
            stack.enter_context(patch.object(main, 'build_page_map', return_value=(root / 'page_map.json', 4, 3)))
            stack.enter_context(patch.object(main, 'scan_toc_candidate_pages', return_value=candidates))
            client = stack.enter_context(patch.object(main, 'chat_with_images', side_effect=replies))
            stack.enter_context(patch.object(main, 'apply_toc', side_effect=lambda **kw: shutil.copyfile(kw['pdf_path'], kw['output_pdf'])))
            main.App._process_pdf(app, source, output, root, 10, 0)
        self.assertTrue(output.exists())
        return root, app, client

    def test_empty_candidates_use_all_prebody_images(self):
        root, app, client = self.exercise_main([])
        app._recognize_toc_images.assert_not_called()
        self.assertEqual(len(client.call_args.kwargs['image_paths']), 3)
        report = json.loads((root / 'toc_fallback.json').read_text(encoding='utf-8'))
        self.assertEqual(report['发送物理页码'], [1, 2, 3])
        self.assertEqual(report['实际目录物理页码'], [2])

    def test_invalid_selection_uses_fallback(self):
        for selection in ('无法确定', '<TOC_START_PAGE>3</TOC_START_PAGE>'):
            with self.subTest(selection=selection):
                root, app, client = self.exercise_main([{'physical_page': 2}], selection)
                self.assertTrue((root / 'toc_fallback.json').exists())
                self.assertEqual(client.call_count, 3)
                app._recognize_toc_images.assert_not_called()

    def test_valid_selection_keeps_two_stage_path(self):
        root, app, client = self.exercise_main([{'physical_page': 2}], '<TOC_START_PAGE>2</TOC_START_PAGE>')
        app._recognize_toc_images.assert_called_once()
        self.assertEqual(client.call_count, 2)
        self.assertFalse((root / 'toc_fallback.json').exists())

    def test_transport_error_does_not_trigger_larger_request(self):
        with self.assertRaisesRegex(RuntimeError, 'network unavailable'):
            self.exercise_main([{'physical_page': 2}], RuntimeError('network unavailable'))

    def test_multipage_sparse_fallback_reextracts_via_two_stage(self):
        import pdf_toc_ultra.main as main

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "source.pdf"
        output = root / "output.pdf"
        with main.fitz.open() as doc:
            for _ in range(18):
                doc.new_page(width=72, height=72)
            doc.save(source)
        app = Mock()
        app.stop_event.is_set.return_value = False
        for name in ('api_base_var', 'model_var', 'api_key_var'):
            getattr(app, name).get.return_value = "offline-test"
        app._recognize_toc_images.return_value = (
            "<TOC_CONTENT_START>第1章 绪论 .... 1\n  1.1 背景 .... 2<TOC_CONTENT_END>"
        )
        replies = [
            "<PAGE_CHECK_START>\nM-3=UNKNOWN\nM=2\nM+3=5\n<PAGE_CHECK_END>",
            (
                "<TOC_STATUS>FOUND</TOC_STATUS><TOC_PAGES>[2, 3, 4, 5]</TOC_PAGES>"
                "<TOC_CONTENT>第1章 绪论 .... 1\n第2章 方法 .... 10</TOC_CONTENT>"
            ),
        ]
        with ExitStack() as stack:
            stack.enter_context(patch.object(main, 'build_ocr', return_value=(None, 'mock')))
            stack.enter_context(patch.object(main, 'build_page_map', return_value=(root / 'page_map.json', 8, 7)))
            stack.enter_context(patch.object(main, 'scan_toc_candidate_pages', return_value=[]))
            stack.enter_context(patch.object(main, 'chat_with_images', side_effect=replies))
            stack.enter_context(patch.object(main, 'apply_toc', side_effect=lambda **kw: shutil.copyfile(kw['pdf_path'], kw['output_pdf'])))
            main.App._process_pdf(app, source, output, root, 18, 0)
        app._recognize_toc_images.assert_called_once()
        passed_imgs = app._recognize_toc_images.call_args.args[0]
        self.assertEqual([p.name for p in passed_imgs], ["toc_0002.jpg", "toc_0003.jpg", "toc_0004.jpg", "toc_0005.jpg"])
        report = json.loads((root / 'toc_fallback.json').read_text(encoding='utf-8'))
        self.assertEqual(report['状态'], '两阶段补全完成')


if __name__ == "__main__":
    unittest.main()
