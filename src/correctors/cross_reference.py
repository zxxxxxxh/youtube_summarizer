import logging
from typing import Optional

from src.correctors.base import BaseCorrector, CorrectionContext

logger = logging.getLogger(__name__)


class CrossReferenceCorrector(BaseCorrector):
    """将多语言字幕信息注入 context，供后续策略使用。

    不直接修改文本，而是将原始语言字幕填充到
    context.original_lang_subtitles 中。
    """

    name = "cross_reference"

    def __init__(self, extractor=None, file_manager=None):
        self.extractor = extractor
        self.file_manager = file_manager

    def is_available(self, context: CorrectionContext) -> bool:
        return (context.subtitle_language is not None
                and not context.subtitle_language.startswith('zh'))

    def correct(self, text: str, context: CorrectionContext) -> str:
        if context.original_lang_subtitles:
            return text
        original_text = self._load_original_subtitles(context)
        if original_text:
            context.original_lang_subtitles = original_text
        return text

    def _load_original_subtitles(self, context: CorrectionContext) -> Optional[str]:
        """从 extractor 和 file_manager 加载原始语言字幕。

        迁移自 main.py 中的 Phase A/B 逻辑。
        """
        if not self.extractor or not self.file_manager:
            return None

        video_id = context.video_id
        language = context.subtitle_language

        # Phase A: 下载视频原始语言字幕并缓存
        original_lang = self.extractor.get_original_language(video_id, language)
        if original_lang:
            loaded, _, _ = self.file_manager.load_cached_subtitles(
                video_id, preferred_languages=[original_lang]
            )
            if loaded:
                return loaded
            # 未缓存，尝试下载
            original_subtitles = self.extractor.download_transcript(video_id, original_lang)
            if original_subtitles:
                original_subtitles = self.extractor._clean_subtitles(original_subtitles)
                self.file_manager.save_subtitles(video_id, original_subtitles, original_lang)
                return original_subtitles

        # Phase B: 遍历可用字幕语言加载非选中非中文缓存字幕
        available = self.extractor.get_available_transcripts(video_id)
        for lang_code in available:
            if lang_code != language and not lang_code.startswith('zh'):
                loaded, _, _ = self.file_manager.load_cached_subtitles(
                    video_id, preferred_languages=[lang_code]
                )
                if loaded:
                    return loaded

        return None
