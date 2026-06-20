import unittest
from unittest.mock import MagicMock

from src.correctors.base import CorrectionContext, BaseCorrector


class CorrectionContextTests(unittest.TestCase):
    def test_default_values(self):
        ctx = CorrectionContext(video_id="abc123")
        self.assertEqual(ctx.video_id, "abc123")
        self.assertIsNone(ctx.video_metadata)
        self.assertIsNone(ctx.original_lang_subtitles)
        self.assertIsNone(ctx.subtitle_language)
        self.assertEqual(ctx.discovered_nouns, [])

    def test_discovered_nouns_mutable(self):
        ctx = CorrectionContext(video_id="abc123")
        ctx.discovered_nouns.append("ChatGPT")
        self.assertEqual(ctx.discovered_nouns, ["ChatGPT"])

    def test_full_construction(self):
        ctx = CorrectionContext(
            video_id="abc123",
            video_metadata={"original_title": "Test"},
            original_lang_subtitles="some text",
            subtitle_language="en",
            discovered_nouns=["ChatGPT"]
        )
        self.assertEqual(ctx.video_metadata["original_title"], "Test")
        self.assertEqual(ctx.original_lang_subtitles, "some text")
        self.assertEqual(ctx.subtitle_language, "en")


class BaseCorrectorTests(unittest.TestCase):
    def test_cannot_instantiate_directly(self):
        with self.assertRaises(TypeError):
            BaseCorrector()

    def test_concrete_subclass_works(self):
        class DummyCorrector(BaseCorrector):
            @property
            def name(self) -> str:
                return "dummy"

            def correct(self, text: str, context: CorrectionContext) -> str:
                return text

        corrector = DummyCorrector()
        self.assertEqual(corrector.name, "dummy")
        ctx = CorrectionContext(video_id="abc")
        self.assertEqual(corrector.correct("hello", ctx), "hello")
        self.assertTrue(corrector.is_available(ctx))


class AlgorithmicCorrectorTests(unittest.TestCase):
    def test_corrects_split_proper_noun(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector()
        ctx = CorrectionContext(
            video_id="abc",
            video_metadata={"original_title": "Using ChatGPT for coding", "description": ""}
        )
        text = "In this video we use Chachi PT for coding."
        result = corrector.correct(text, ctx)
        self.assertIn("ChatGPT", result)
        self.assertNotIn("Chachi PT", result)

    def test_corrects_multiword_proper_noun(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector()
        ctx = CorrectionContext(
            video_id="abc",
            video_metadata={"original_title": "Google Play Store review", "description": ""}
        )
        text = "Let's check the Googol Play Store review."
        result = corrector.correct(text, ctx)
        self.assertIn("Google Play Store", result)

    def test_returns_original_when_no_metadata(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector()
        ctx = CorrectionContext(video_id="abc")
        text = "Some subtitle text"
        result = corrector.correct(text, ctx)
        self.assertEqual(result, text)

    def test_returns_original_when_no_proper_nouns(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector()
        ctx = CorrectionContext(
            video_id="abc",
            video_metadata={"original_title": "a simple video", "description": ""}
        )
        text = "Some subtitle text"
        result = corrector.correct(text, ctx)
        self.assertEqual(result, text)

    def test_not_available_without_metadata(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector()
        ctx = CorrectionContext(video_id="abc")
        self.assertFalse(corrector.is_available(ctx))

    def test_available_with_metadata(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector()
        ctx = CorrectionContext(
            video_id="abc",
            video_metadata={"original_title": "Test"}
        )
        self.assertTrue(corrector.is_available(ctx))

    def test_populates_discovered_nouns_in_context(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector()
        ctx = CorrectionContext(
            video_id="abc",
            video_metadata={"original_title": "ChatGPT and Claude", "description": ""}
        )
        corrector.correct("some text", ctx)
        self.assertIn("ChatGPT", ctx.discovered_nouns)
        self.assertIn("Claude", ctx.discovered_nouns)

    def test_configurable_threshold(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector(match_threshold=0.99)
        ctx = CorrectionContext(
            video_id="abc",
            video_metadata={"original_title": "ChatGPT", "description": ""}
        )
        text = "Chachi PT is great"
        result = corrector.correct(text, ctx)
        self.assertNotIn("ChatGPT", result)

    def test_extract_proper_nouns_filters_stopwords(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector()
        nouns = corrector._extract_proper_nouns({
            "original_title": "The Quick Brown Fox and ChatGPT",
            "description": ""
        })
        self.assertIn("ChatGPT", nouns)
        self.assertNotIn("The", nouns)


class CorrectorPipelineTests(unittest.TestCase):
    def test_runs_correctors_in_order(self):
        from src.correctors.pipeline import CorrectorPipeline

        class UpperCorrector(BaseCorrector):
            @property
            def name(self): return "upper"
            def correct(self, text, context):
                return text.upper()

        class ReverseCorrector(BaseCorrector):
            @property
            def name(self): return "reverse"
            def correct(self, text, context):
                return text[::-1]

        pipeline = CorrectorPipeline([UpperCorrector(), ReverseCorrector()])
        ctx = CorrectionContext(video_id="abc")
        result = pipeline.run("hello", ctx)
        self.assertEqual(result, "OLLEH")

    def test_skips_unavailable_correctors(self):
        from src.correctors.pipeline import CorrectorPipeline

        class NeverAvailable(BaseCorrector):
            @property
            def name(self): return "never"
            def is_available(self, context): return False
            def correct(self, text, context):
                return text + " NEVER"

        class AlwaysAvailable(BaseCorrector):
            @property
            def name(self): return "always"
            def correct(self, text, context):
                return text + " ALWAYS"

        pipeline = CorrectorPipeline([NeverAvailable(), AlwaysAvailable()])
        ctx = CorrectionContext(video_id="abc")
        result = pipeline.run("hello", ctx)
        self.assertEqual(result, "hello ALWAYS")

    def test_empty_pipeline_returns_original(self):
        from src.correctors.pipeline import CorrectorPipeline
        pipeline = CorrectorPipeline([])
        ctx = CorrectionContext(video_id="abc")
        result = pipeline.run("hello", ctx)
        self.assertEqual(result, "hello")

    def test_from_config_builds_known_strategies(self):
        from src.correctors.pipeline import CorrectorPipeline
        pipeline = CorrectorPipeline.from_config(
            ['algorithmic'],
            analyzer=None, extractor=None, file_manager=None
        )
        self.assertEqual(len(pipeline.correctors), 1)
        self.assertEqual(pipeline.correctors[0].name, "algorithmic")

    def test_from_config_ignores_unknown_strategies(self):
        from src.correctors.pipeline import CorrectorPipeline
        pipeline = CorrectorPipeline.from_config(
            ['algorithmic', 'nonexistent'],
            analyzer=None, extractor=None, file_manager=None
        )
        self.assertEqual(len(pipeline.correctors), 1)

    def test_from_config_with_none_returns_empty(self):
        from src.correctors.pipeline import CorrectorPipeline
        pipeline = CorrectorPipeline.from_config(
            ['none'],
            analyzer=None, extractor=None, file_manager=None
        )
        self.assertEqual(len(pipeline.correctors), 0)


class CrossReferenceCorrectorTests(unittest.TestCase):
    def test_name_is_cross_reference(self):
        from src.correctors.cross_reference import CrossReferenceCorrector
        corrector = CrossReferenceCorrector(MagicMock(), MagicMock())
        self.assertEqual(corrector.name, "cross_reference")

    def test_not_available_for_chinese_subtitles(self):
        from src.correctors.cross_reference import CrossReferenceCorrector
        corrector = CrossReferenceCorrector(MagicMock(), MagicMock())
        ctx = CorrectionContext(video_id="abc", subtitle_language="zh-CN")
        self.assertFalse(corrector.is_available(ctx))

    def test_available_for_english_subtitles(self):
        from src.correctors.cross_reference import CrossReferenceCorrector
        corrector = CrossReferenceCorrector(MagicMock(), MagicMock())
        ctx = CorrectionContext(video_id="abc", subtitle_language="en")
        self.assertTrue(corrector.is_available(ctx))

    def test_not_available_without_language(self):
        from src.correctors.cross_reference import CrossReferenceCorrector
        corrector = CrossReferenceCorrector(MagicMock(), MagicMock())
        ctx = CorrectionContext(video_id="abc")
        self.assertFalse(corrector.is_available(ctx))

    def test_does_not_modify_text(self):
        from src.correctors.cross_reference import CrossReferenceCorrector
        extractor = MagicMock()
        extractor.get_original_language.return_value = None
        extractor.get_available_transcripts.return_value = []
        file_manager = MagicMock()
        file_manager.load_cached_subtitles.return_value = (None, None, None)
        corrector = CrossReferenceCorrector(extractor, file_manager)
        ctx = CorrectionContext(video_id="abc", subtitle_language="en")
        text = "original subtitle text"
        result = corrector.correct(text, ctx)
        self.assertEqual(result, text)

    def test_fills_original_lang_subtitles_in_context(self):
        from src.correctors.cross_reference import CrossReferenceCorrector
        extractor = MagicMock()
        extractor.get_available_transcripts.return_value = ["ja"]
        file_manager = MagicMock()
        file_manager.load_cached_subtitles.return_value = ("japanese text", "ja", "/path")
        corrector = CrossReferenceCorrector(extractor, file_manager)
        ctx = CorrectionContext(video_id="abc", subtitle_language="en")
        corrector.correct("some text", ctx)
        self.assertEqual(ctx.original_lang_subtitles, "japanese text")

    def test_skips_if_context_already_has_original_subtitles(self):
        from src.correctors.cross_reference import CrossReferenceCorrector
        extractor = MagicMock()
        file_manager = MagicMock()
        corrector = CrossReferenceCorrector(extractor, file_manager)
        ctx = CorrectionContext(
            video_id="abc",
            subtitle_language="en",
            original_lang_subtitles="already set"
        )
        corrector.correct("some text", ctx)
        extractor.get_available_transcripts.assert_not_called()


class ModelCorrectorPromptTests(unittest.TestCase):
    def test_correct_subtitle_user_basic(self):
        from src.prompts import Prompts
        prompt = Prompts.correct_subtitle_user(
            chunk_index=1, total_chunks=2,
            subtitle_text="Chachi PT is great"
        )
        self.assertIn("1/2", prompt)
        self.assertIn("Chachi PT is great", prompt)
        self.assertIn("<subtitle>", prompt)

    def test_correct_subtitle_user_with_metadata(self):
        from src.prompts import Prompts
        prompt = Prompts.correct_subtitle_user(
            chunk_index=1, total_chunks=1,
            subtitle_text="some text",
            video_metadata={"original_title": "ChatGPT Review", "description": "A review"}
        )
        self.assertIn("ChatGPT Review", prompt)
        self.assertIn("<video_info>", prompt)

    def test_correct_subtitle_user_with_discovered_nouns(self):
        from src.prompts import Prompts
        prompt = Prompts.correct_subtitle_user(
            chunk_index=1, total_chunks=1,
            subtitle_text="some text",
            discovered_nouns=["ChatGPT", "Claude"]
        )
        self.assertIn("ChatGPT", prompt)
        self.assertIn("Claude", prompt)
        self.assertIn("<known_nouns>", prompt)

    def test_correct_subtitle_user_with_original_subtitles(self):
        from src.prompts import Prompts
        prompt = Prompts.correct_subtitle_user(
            chunk_index=1, total_chunks=1,
            subtitle_text="some text",
            original_lang_subtitles="original language text"
        )
        self.assertIn("original language text", prompt)
        self.assertIn("<original>", prompt)

    def test_correct_subtitle_system_exists(self):
        from src.prompts import Prompts
        self.assertTrue(hasattr(Prompts, 'CORRECT_SUBTITLE_SYSTEM'))
        self.assertIn("纠错", Prompts.CORRECT_SUBTITLE_SYSTEM)


class ModelCorrectorTests(unittest.TestCase):
    def test_name_is_model(self):
        from src.correctors.model_corrector import ModelCorrector
        corrector = ModelCorrector(analyzer=None)
        self.assertEqual(corrector.name, "model")

    def test_not_available_without_analyzer(self):
        from src.correctors.model_corrector import ModelCorrector
        corrector = ModelCorrector(analyzer=None)
        ctx = CorrectionContext(video_id="abc")
        self.assertFalse(corrector.is_available(ctx))

    def test_available_with_analyzer(self):
        from src.correctors.model_corrector import ModelCorrector
        mock_analyzer = MagicMock()
        corrector = ModelCorrector(analyzer=mock_analyzer)
        ctx = CorrectionContext(video_id="abc")
        self.assertTrue(corrector.is_available(ctx))

    def test_correct_calls_analyzer_chat(self):
        from src.correctors.model_corrector import ModelCorrector
        mock_analyzer = MagicMock()
        mock_analyzer._chat.return_value = "corrected text"
        mock_analyzer.max_tokens = 4000
        corrector = ModelCorrector(analyzer=mock_analyzer, chunk_chars=4000)
        ctx = CorrectionContext(video_id="abc")
        result = corrector.correct("original text", ctx)
        self.assertEqual(result, "corrected text")
        mock_analyzer._chat.assert_called_once()

    def test_correct_falls_back_on_empty_response(self):
        from src.correctors.model_corrector import ModelCorrector
        mock_analyzer = MagicMock()
        mock_analyzer._chat.return_value = None
        mock_analyzer.max_tokens = 4000
        corrector = ModelCorrector(analyzer=mock_analyzer, chunk_chars=4000)
        ctx = CorrectionContext(video_id="abc")
        result = corrector.correct("original text", ctx)
        self.assertEqual(result, "original text")


if __name__ == "__main__":
    unittest.main()
