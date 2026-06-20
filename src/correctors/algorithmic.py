import re
import logging
from difflib import SequenceMatcher
from typing import Dict, Any, List

from src.correctors.base import BaseCorrector, CorrectionContext

logger = logging.getLogger(__name__)


class AlgorithmicCorrector(BaseCorrector):
    """基于模糊匹配的算法预纠正，零模型调用。"""

    name = "algorithmic"

    def __init__(self, match_threshold: float = 0.65,
                 short_word_threshold: float = 0.85,
                 min_word_length: int = 2):
        self.match_threshold = match_threshold
        self.short_word_threshold = short_word_threshold
        self.min_word_length = min_word_length

    def correct(self, text: str, context: CorrectionContext) -> str:
        if not context.video_metadata:
            return text
        nouns = self._extract_proper_nouns(context.video_metadata)
        if not nouns:
            return text
        corrected = self._apply_corrections(text, nouns)
        context.discovered_nouns.extend(nouns)
        return corrected

    def is_available(self, context: CorrectionContext) -> bool:
        return context.video_metadata is not None

    def _apply_corrections(self, text: str, proper_nouns: List[str]) -> str:
        """一次性收集所有替换位置，去重叠后从后向前替换。"""
        replacements = []
        for noun in proper_nouns:
            replacements.extend(self._find_fuzzy_matches(text, noun))

        replacements.sort(key=lambda r: r[0])
        filtered = []
        last_end = -1
        for start, end, original, replacement in replacements:
            if start >= last_end:
                filtered.append((start, end, original, replacement))
                last_end = end

        for start, end, original, replacement in reversed(filtered):
            logger.info(f"字幕纠错: {original} → {replacement}")
            text = text[:start] + replacement + text[end:]

        return text

    def _find_fuzzy_matches(self, text: str, correct_noun: str) -> list:
        """查找文本中与 correct_noun 模糊匹配的位置。"""
        if len(correct_noun) < 3:
            return []

        threshold = self.match_threshold
        if len(correct_noun) <= 3:
            threshold = self.short_word_threshold

        matches = []
        noun_words = correct_noun.split()

        # 1. 多词专有名词匹配
        if len(noun_words) > 1:
            num_words = len(noun_words)
            pattern = r'([A-Za-z][A-Za-z0-9\'\-]*)(\s+([A-Za-z][A-Za-z0-9\'\-]*)){%d}' % (num_words - 1)
            for m in re.finditer(pattern, text):
                phrase = m.group(0)
                if phrase == correct_noun:
                    continue
                compact = phrase.replace(' ', '')
                correct_compact = correct_noun.replace(' ', '')
                if abs(len(compact) - len(correct_compact)) > max(2, len(correct_compact) * 0.4):
                    continue
                ratio = SequenceMatcher(None, compact.lower(), correct_compact.lower()).ratio()
                if ratio >= threshold:
                    matches.append((m.start(), m.end(), phrase, correct_noun))

        # 2. 单词专有名词匹配
        min_len = max(2, len(correct_noun) - max(2, int(len(correct_noun) * 0.3)))
        max_len = len(correct_noun) + max(2, int(len(correct_noun) * 0.3))
        pattern = r'[A-Za-z][A-Za-z0-9\'\-]{%d,%d}' % (min_len - 1, max_len - 1)
        for m in re.finditer(pattern, text):
            word = m.group(0)
            if word == correct_noun:
                continue
            if abs(len(word) - len(correct_noun)) > max(2, len(correct_noun) * 0.4):
                continue
            ratio = SequenceMatcher(None, word.lower(), correct_noun.lower()).ratio()
            if ratio >= threshold:
                matches.append((m.start(), m.end(), word, correct_noun))

        # 3. 分裂词匹配（如 ChatGPT 匹配 Chachi PT）
        if len(noun_words) == 1 and len(correct_noun) >= 5:
            for m in re.finditer(r'([A-Z][A-Za-z0-9\'\-]*)\s+([A-Z][A-Za-z0-9\'\-]*)', text):
                phrase = m.group(0)
                compact = phrase.replace(' ', '')
                if compact == correct_noun:
                    continue
                if abs(len(compact) - len(correct_noun)) > max(2, len(correct_noun) * 0.4):
                    continue
                ratio = SequenceMatcher(None, compact.lower(), correct_noun.lower()).ratio()
                if ratio >= self.match_threshold:
                    matches.append((m.start(), m.end(), phrase, correct_noun))

        return matches

    @staticmethod
    def _extract_proper_nouns(metadata: Dict[str, Any]) -> List[str]:
        """从视频元数据中提取可能的专有名词。"""
        candidates = set()
        for field in ('original_title', 'description'):
            text = (metadata.get(field) or '').strip()
            if not text:
                continue
            words = re.findall(r"[A-Za-z][A-Za-z0-9'\-.]+", text)
            for w in words:
                if len(w) < 2 or w.lower() in {
                    'the', 'and', 'for', 'with', 'this', 'that', 'from',
                    'are', 'was', 'has', 'not', 'but', 'all', 'can', 'will',
                    'its', 'our', 'how', 'use', 'new', 'way', 'you', 'your',
                    'about', 'into', 'over', 'also', 'some', 'like', 'just',
                    'than', 'been', 'they', 'have', 'more', 'most', 'only',
                    'very', 'much', 'such', 'each', 'what', 'when', 'where',
                    'who', 'why', 'here', 'there', 'now', 'then', 'them',
                    'these', 'those', 'being', 'both', 'each', 'every',
                    'many', 'make', 'made', 'take', 'get', 'got', 'let',
                    'see', 'say', 'said', 'know', 'think', 'want', 'need',
                    'come', 'going', 'look', 'good', 'well', 'back',
                    'still', 'even', 'down', 'own', 'too', 'any',
                    'after', 'before', 'between', 'through', 'during',
                    'while', 'since', 'because', 'although', 'unless',
                    'https', 'http', 'www', 'com', 'org', 'net',
                }:
                    continue
                candidates.add(w)

        result = [w for w in candidates if any(c.isupper() for c in w)]
        result.sort(key=len, reverse=True)
        return result
