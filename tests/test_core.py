import unittest
from tempfile import TemporaryDirectory

from src.analyzers.openai_analyzer import OpenAIAnalyzer
from src.extractors.youtube_extractor import YouTubeSubtitleExtractorAlt
from src.utils.file_manager import FileManager
from src.utils.error_handler import ErrorHandler
from main import YouTubeSummarizer


class YouTubeExtractorTests(unittest.TestCase):
    def setUp(self):
        self.extractor = YouTubeSubtitleExtractorAlt()

    def test_extract_video_id_from_supported_urls(self):
        cases = {
            "https://www.youtube.com/watch?v=AJpK3YTTKZ4": "AJpK3YTTKZ4",
            "https://youtu.be/AJpK3YTTKZ4?t=10": "AJpK3YTTKZ4",
            "https://www.youtube.com/embed/AJpK3YTTKZ4": "AJpK3YTTKZ4",
            "https://www.youtube.com/shorts/AJpK3YTTKZ4": "AJpK3YTTKZ4",
            "https://www.youtube.com/live/AJpK3YTTKZ4": "AJpK3YTTKZ4",
        }

        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(self.extractor.extract_video_id(url), expected)

    def test_rejects_invalid_video_id(self):
        self.assertIsNone(self.extractor.extract_video_id("https://example.com/AJpK3YTTKZ4"))
        self.assertIsNone(self.extractor.extract_video_id("https://www.youtube.com/watch?v=short"))

    def test_retry_eventually_returns_result(self):
        extractor = YouTubeSubtitleExtractorAlt(max_retries=2, retry_base_delay=0)
        attempts = {"count": 0}

        def flaky_operation():
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("temporary failure")
            return "ok"

        self.assertEqual(extractor._with_retry(flaky_operation, "测试请求"), "ok")
        self.assertEqual(attempts["count"], 2)


class ErrorHandlerTests(unittest.TestCase):
    def test_validate_url_accepts_supported_youtube_forms(self):
        handler = ErrorHandler()
        self.assertTrue(handler.validate_url("https://www.youtube.com/watch?v=AJpK3YTTKZ4"))
        self.assertTrue(handler.validate_url("https://youtu.be/AJpK3YTTKZ4"))
        self.assertTrue(handler.validate_url("https://www.youtube.com/shorts/AJpK3YTTKZ4"))
        self.assertFalse(handler.validate_url("https://example.com/watch?v=AJpK3YTTKZ4"))


class OpenAIAnalyzerHelpersTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = OpenAIAnalyzer.__new__(OpenAIAnalyzer)

    def test_extract_json_from_fenced_response(self):
        text = '```json\n{"title": "标题", "key_points": "要点"}\n```'
        self.assertEqual(
            self.analyzer._extract_json_text(text),
            '{"title": "标题", "key_points": "要点"}'
        )

    def test_normalize_result_converts_strings_to_lists(self):
        result = self.analyzer._normalize_result({
            "title": "标题",
            "summary": "总结",
            "key_points": "要点",
            "sections": "章节内容",
            "topics": "主题",
        })

        self.assertEqual(result["key_points"], ["要点"])
        self.assertEqual(result["topics"], ["主题"])
        self.assertEqual(result["sections"], [{"title": "内容整理", "content": "章节内容"}])

    def test_split_text_keeps_all_content(self):
        text = "第一句。" * 200
        chunks = self.analyzer._split_text(text, 100)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), text)

    def test_translate_content_splits_and_combines_chunks(self):
        calls = []
        analyzer = OpenAIAnalyzer.__new__(OpenAIAnalyzer)
        analyzer.translation_chunk_chars = 10
        analyzer.max_tokens = 4000
        analyzer.last_error = None
        analyzer._looks_like_html = lambda text: False

        def fake_chat(messages, temperature, max_tokens):
            calls.append(messages[-1]["content"])
            return f"译文{len(calls)}"

        analyzer._chat = fake_chat

        result = analyzer.translate_content_to_chinese("abcdefg. hijklm.")

        self.assertEqual(result, "译文1\n\n译文2")
        self.assertEqual(len(calls), 2)


class YouTubeSummarizerTests(unittest.TestCase):
    def test_is_chinese_language(self):
        summarizer = YouTubeSummarizer.__new__(YouTubeSummarizer)

        self.assertTrue(summarizer._is_chinese_language("zh-CN"))
        self.assertTrue(summarizer._is_chinese_language("zh-Hant"))
        self.assertFalse(summarizer._is_chinese_language("en"))
        self.assertFalse(summarizer._is_chinese_language("ja"))


class FileManagerCacheTests(unittest.TestCase):
    def test_load_cached_subtitles_prefers_chinese(self):
        with TemporaryDirectory() as temp_dir:
            manager = FileManager(archive_dir=temp_dir)
            manager.save_subtitles("AJpK3YTTKZ4", "english", "en")
            manager.save_subtitles("AJpK3YTTKZ4", "中文", "zh-CN")

            subtitles, language, filepath = manager.load_cached_subtitles("AJpK3YTTKZ4")

            self.assertEqual(subtitles, "中文")
            self.assertEqual(language, "zh-CN")
            self.assertTrue(filepath.endswith("AJpK3YTTKZ4_zh-CN.txt"))


if __name__ == "__main__":
    unittest.main()
