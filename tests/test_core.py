import unittest
from tempfile import TemporaryDirectory

from src.analyzers.openai_analyzer import OpenAIAnalyzer
from src.prompts import Prompts
from src.extractors.youtube_extractor import YouTubeSubtitleExtractorAlt
from src.utils.file_manager import FileManager
from src.utils.error_handler import ErrorHandler
from main import YouTubeSummarizer
from quality_harness import evaluate_alignment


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

    def test_normalize_result_accepts_section_title_alias(self):
        result = self.analyzer._normalize_result({
            "title": "标题",
            "summary": "这是一段足够长的总结，用于说明视频主要内容、观点、案例和结论，避免结果被判定为空报告。",
            "key_points": ["要点一", "要点二", "要点三"],
            "sections": [{"section_title": "第一章", "content": ["内容一", "内容二"]}],
            "topics": ["主题一", "主题二", "主题三"],
            "style": "讲解型",
        })

        self.assertEqual(result["sections"], [{"title": "第一章", "content": "内容一；内容二"}])

    def test_split_text_keeps_all_content(self):
        text = "第一句。" * 200
        chunks = self.analyzer._split_text(text, 100)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), text)

    def test_analyze_retries_until_complete_result(self):
        analyzer = OpenAIAnalyzer.__new__(OpenAIAnalyzer)
        analyzer.chunk_chars = 6000
        analyzer.max_tokens = 4000
        analyzer.temperature = 0.7
        analyzer.analysis_max_retries = 2
        analyzer.last_error = None
        analyzer._looks_like_html = lambda text: False
        calls = []

        complete_json = """
        {
          "title": "标题",
          "summary": "这是一段足够长的总结，用于说明视频主要内容、观点、案例和结论，避免结果被判定为空报告，并确保质量检查能够通过。它还补充说明每个章节之间的逻辑关系，以及观众能够从视频中获得的核心启发。",
          "key_points": ["要点一", "要点二", "要点三"],
          "sections": [
            {"title": "第一章", "content": "内容一"},
            {"title": "第二章", "content": "内容二"},
            {"title": "第三章", "content": "内容三"}
          ],
          "topics": ["主题一", "主题二", "主题三"],
          "style": "讲解型"
        }
        """

        def fake_chat(messages, temperature, max_tokens, response_format=None):
            calls.append(temperature)
            return "{bad json" if len(calls) == 1 else complete_json

        analyzer._chat = fake_chat

        result = analyzer.analyze_content("字幕内容")

        self.assertEqual(result["title"], "标题")
        self.assertEqual(calls, [0.7, 0.0])

    def test_analyze_rejects_incomplete_result(self):
        analyzer = OpenAIAnalyzer.__new__(OpenAIAnalyzer)
        analyzer.chunk_chars = 6000
        analyzer.max_tokens = 4000
        analyzer.temperature = 0.7
        analyzer.analysis_max_retries = 1
        analyzer.last_error = None
        analyzer._looks_like_html = lambda text: False
        analyzer._chat = lambda messages, temperature, max_tokens, response_format=None: "{}"

        result = analyzer.analyze_content("字幕内容")

        self.assertIsNone(result)
        self.assertIn("未得到完整报告", analyzer.last_error)

    def test_parse_analysis_response_rejects_non_object_json(self):
        result = self.analyzer._parse_analysis_response('"只是一段字符串"')

        self.assertIsNone(result)

    def test_parse_jsonish_response_recovers_malformed_sections(self):
        text = '''{
          "title": "标题",
          "summary": "这是一段足够长的总结，用于说明视频主要内容、观点、案例和结论，避免结果被判定为空报告。它还补充说明每个章节之间的逻辑关系，以及观众能够从视频中获得的核心启发。",
          "key_points": [
            "要点一",
            "要点二",
            "要点三"
          ],
          "sections": [
            {
              "title": "章节一",
              "content": "内容一",
            {
              "title": "章节二",
              "content": "内容二",
            {
              "title": "章节三",
              "content": "内容三"
          ],
          "topics": ["主题一", "主题二", "主题三"],
          "style": "讲解型"
        }'''

        result = self.analyzer._parse_analysis_response(text)

        self.assertIsNotNone(result)
        self.assertEqual(len(result["key_points"]), 3)
        self.assertEqual(len(result["sections"]), 3)
        self.assertEqual(len(result["topics"]), 3)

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

    def test_translate_video_metadata_translates_japanese_text(self):
        analyzer = OpenAIAnalyzer.__new__(OpenAIAnalyzer)
        analyzer.max_tokens = 4000
        analyzer._looks_like_html = lambda text: False
        translations = {
            Prompts.translate_short_user("视频标题", "劇場アニメ「青春ブタ野郎」"): "剧场版动画《青春猪头少年》",
            Prompts.translate_short_user("视频简介", "アニメ公開"): "动画公开",
        }
        analyzer._chat = lambda messages, max_tokens, temperature: translations.get(messages[-1]["content"], "")

        result = analyzer.translate_video_metadata_to_chinese({
            "original_title": "劇場アニメ「青春ブタ野郎」",
            "description": "アニメ公開",
        })

        self.assertEqual(result["translated_title"], "剧场版动画《青春猪头少年》")
        self.assertEqual(result["translated_description"], "动画公开")

    def test_analysis_prompt_includes_video_metadata(self):
        analyzer = OpenAIAnalyzer.__new__(OpenAIAnalyzer)
        analyzer._stringify_value = OpenAIAnalyzer._stringify_value.__get__(analyzer, OpenAIAnalyzer)

        metadata_context = analyzer._format_metadata_context({
            "original_title": "Original Title",
            "translated_title": "中文标题",
            "description": "Original description",
            "translated_description": "中文简介",
            "author_name": "Channel",
        })
        prompt = Prompts.analysis_user("字幕内容", metadata_context)

        self.assertIn("原始标题: Original Title", prompt)
        self.assertIn("中文标题: 中文标题", prompt)
        self.assertIn("中文简介: 中文简介", prompt)

    def test_generate_markdown_content_includes_video_metadata(self):
        analyzer = OpenAIAnalyzer.__new__(OpenAIAnalyzer)
        analyzer._stringify_value = OpenAIAnalyzer._stringify_value.__get__(analyzer, OpenAIAnalyzer)
        analyzer._build_markdown_metadata_section = OpenAIAnalyzer._build_markdown_metadata_section.__get__(analyzer, OpenAIAnalyzer)
        analysis = {
            "title": "报告标题",
            "summary": "总结",
            "key_points": [],
            "sections": [],
            "topics": [],
            "style": "",
        }

        markdown = analyzer.generate_markdown_content(
            analysis,
            video_metadata={
                "original_title": "Original Title",
                "translated_title": "中文标题",
                "description": "Original description",
                "translated_description": "中文简介",
                "author_name": "Channel",
            },
        )

        self.assertIn("## 视频信息", markdown)
        self.assertIn("**原始标题**: Original Title", markdown)
        self.assertIn("**中文标题**: 中文标题", markdown)
        self.assertIn("中文简介", markdown)
        self.assertNotIn("### 视频简介", markdown)


class YouTubeSummarizerTests(unittest.TestCase):
    def test_is_chinese_language(self):
        summarizer = YouTubeSummarizer.__new__(YouTubeSummarizer)

        self.assertTrue(summarizer._is_chinese_language("zh-CN"))
        self.assertTrue(summarizer._is_chinese_language("zh-Hant"))
        self.assertFalse(summarizer._is_chinese_language("en"))
        self.assertFalse(summarizer._is_chinese_language("ja"))


class QualityHarnessTests(unittest.TestCase):
    def test_alignment_detects_markdown_matches_analysis(self):
        analysis = {
            "title": "标题",
            "summary": "这是一段总结",
            "key_points": ["要点一", "要点二"],
            "sections": [
                {"title": "章节一", "content": "内容一"},
                {"title": "章节二", "content": "内容二"},
            ],
            "topics": ["主题一", "主题二"],
        }
        markdown = """# 标题

## 核心观点总结

这是一段总结

## 关键信息

- 要点一
- 要点二

## 分章节内容

### 章节一

内容一

### 章节二

内容二

## 主要话题

主题一、主题二
"""

        result = evaluate_alignment(analysis, markdown)

        self.assertTrue(result["passed"])

    def test_alignment_detects_missing_markdown_section(self):
        analysis = {
            "title": "标题",
            "summary": "这是一段总结",
            "key_points": ["要点一"],
            "sections": [{"title": "章节一", "content": "内容一"}],
            "topics": ["主题一"],
        }
        markdown = """# 标题

## 核心观点总结

这是一段总结

## 关键信息

- 要点一

## 主要话题

主题一
"""

        result = evaluate_alignment(analysis, markdown)

        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["section_count_aligned"])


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

    def test_save_and_load_video_metadata(self):
        with TemporaryDirectory() as temp_dir:
            manager = FileManager(archive_dir=temp_dir)
            metadata = {
                "video_id": "AJpK3YTTKZ4",
                "original_title": "Original Title",
                "translated_title": "中文标题",
            }

            filepath = manager.save_video_metadata("AJpK3YTTKZ4", metadata)
            loaded = manager.load_video_metadata("AJpK3YTTKZ4")

            self.assertTrue(filepath.endswith("AJpK3YTTKZ4_metadata.json"))
            self.assertEqual(loaded, metadata)

    def test_save_subtitles_can_include_video_titles(self):
        with TemporaryDirectory() as temp_dir:
            manager = FileManager(archive_dir=temp_dir)

            filepath = manager.save_subtitles(
                "AJpK3YTTKZ4",
                "字幕正文",
                "ja",
                metadata={
                    "original_title": "Original Title",
                    "translated_title": "中文标题",
                    "author_name": "Channel",
                },
            )

            content = manager.read_file(filepath)
            self.assertTrue(content.startswith("视频信息\n原始标题: Original Title\n中文标题: 中文标题"))
            self.assertIn("字幕内容\n字幕正文", content)


if __name__ == "__main__":
    unittest.main()
