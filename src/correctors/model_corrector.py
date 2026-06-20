import logging
from typing import Optional, Dict, Any

from src.correctors.base import BaseCorrector, CorrectionContext
from src.prompts import Prompts

logger = logging.getLogger(__name__)


class ModelCorrector(BaseCorrector):
    """使用 LLM 对字幕进行深度纠错，作为独立预处理步骤"""

    name = "model"

    def __init__(self, analyzer=None, chunk_chars: int = 4000, temperature: float = 0.3):
        self.analyzer = analyzer
        self.chunk_chars = chunk_chars
        self.temperature = temperature

    def is_available(self, context: CorrectionContext) -> bool:
        return self.analyzer is not None

    def correct(self, text: str, context: CorrectionContext) -> str:
        if not self.analyzer:
            return text

        chunks = self._split_text(text, self.chunk_chars)
        corrected_chunks = []

        for i, chunk in enumerate(chunks, 1):
            try:
                prompt = Prompts.correct_subtitle_user(
                    chunk_index=i,
                    total_chunks=len(chunks),
                    subtitle_text=chunk,
                    video_metadata=context.video_metadata,
                    original_lang_subtitles=context.original_lang_subtitles,
                    discovered_nouns=context.discovered_nouns
                )
                result = self.analyzer._chat(
                    messages=[
                        {"role": "system", "content": Prompts.CORRECT_SUBTITLE_SYSTEM},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=min(self.chunk_chars * 2, self.analyzer.max_tokens)
                )
                corrected_chunks.append(result if result else chunk)
            except Exception as e:
                logger.warning(f"模型纠错第 {i} 段失败: {e}，保留原文")
                corrected_chunks.append(chunk)

        return "\n\n".join(corrected_chunks)

    @staticmethod
    def _split_text(text: str, max_chars: int) -> list:
        """按字符数分块，优先在句号/空格处断开。"""
        if len(text) <= max_chars:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                split_at = max(
                    text.rfind('。', start, end),
                    text.rfind('.', start, end),
                    text.rfind(' ', start, end)
                )
                if split_at > start + max_chars * 0.6:
                    end = split_at + 1
            chunks.append(text[start:end].strip())
            start = end

        return [chunk for chunk in chunks if chunk]
