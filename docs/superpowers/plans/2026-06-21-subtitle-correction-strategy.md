# 字幕错误补偿策略化架构 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将字幕纠错逻辑重构为可插拔的策略架构，支持算法/模型/交叉参考三种可选策略自由组合。

**Architecture:** 新建 `src/correctors/` 模块，用策略模式（BaseCorrector ABC）统一三种纠错策略接口，通过 CorrectorPipeline 按配置顺序编排执行。从 openai_analyzer.py 迁出算法纠错代码，从 main.py 迁出交叉参考字幕加载逻辑。

**Tech Stack:** Python 3.10+, dataclasses, abc, difflib.SequenceMatcher, openai SDK

## Global Constraints

- 默认策略 `cross_reference,algorithmic` 必须与当前行为完全一致（向后兼容）
- `correct()` 方法不得抛出异常阻断 pipeline，即使纠错失败也必须返回原文
- 配置优先级：命令行 `--correction` > `.env` `SUBTITLE_CORRECTION_STRATEGIES` > 代码默认值
- 删除 `_fuzzy_replace` 旧实现（已被 `_find_fuzzy_matches` 替代）
- 翻译流程中 `<original>` 块交叉参考保留（属于翻译质量保障，不是纠错策略）

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `src/correctors/__init__.py` | Create | 导出 CorrectionContext, BaseCorrector, CorrectorPipeline, AlgorithmicCorrector, ModelCorrector, CrossReferenceCorrector |
| `src/correctors/base.py` | Create | CorrectionContext dataclass + BaseCorrector ABC |
| `src/correctors/algorithmic.py` | Create | 算法预纠正（从 analyzer 迁出） |
| `src/correctors/cross_reference.py` | Create | 多语言交叉参考信息收集（从 main.py 迁出） |
| `src/correctors/model_corrector.py` | Create | 模型纠错策略（新增） |
| `src/correctors/pipeline.py` | Create | CorrectorPipeline 编排执行 + from_config 工厂方法 |
| `src/prompts.py` | Modify | 新增 CORRECT_SUBTITLE_SYSTEM + correct_subtitle_user |
| `main.py` | Modify | 构建 pipeline，替换散落纠错逻辑，增加 --correction 参数 |
| `src/analyzers/openai_analyzer.py` | Modify | 删除已迁移的纠错方法和 _current_video_metadata |
| `.env` | Modify | 新增 SUBTITLE_CORRECTION_STRATEGIES 等配置项 |
| `tests/test_correctors.py` | Create | correctors 模块单元测试 |
| `tests/test_core.py` | Modify | 更新受迁移影响的现有测试 |

---

### Task 1: 创建 base.py — CorrectionContext + BaseCorrector

**Files:**
- Create: `src/correctors/base.py`
- Create: `src/correctors/__init__.py`
- Test: `tests/test_correctors.py`

**Interfaces:**
- Produces: `CorrectionContext(video_id, video_metadata, original_lang_subtitles, subtitle_language, discovered_nouns)`, `BaseCorrector` ABC with `name` property, `correct(text, context) -> str`, `is_available(context) -> bool`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_correctors.py
import unittest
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.correctors'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/correctors/__init__.py
from src.correctors.base import CorrectionContext, BaseCorrector
from src.correctors.pipeline import CorrectorPipeline
from src.correctors.algorithmic import AlgorithmicCorrector
from src.correctors.cross_reference import CrossReferenceCorrector
from src.correctors.model_corrector import ModelCorrector

__all__ = [
    'CorrectionContext',
    'BaseCorrector',
    'CorrectorPipeline',
    'AlgorithmicCorrector',
    'CrossReferenceCorrector',
    'ModelCorrector',
]
```

```python
# src/correctors/base.py
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field


@dataclass
class CorrectionContext:
    """纠错步骤的上下文信息，在 pipeline 中传递和丰富"""
    video_id: str
    video_metadata: Optional[Dict[str, Any]] = None
    original_lang_subtitles: Optional[str] = None
    subtitle_language: Optional[str] = None
    discovered_nouns: List[str] = field(default_factory=list)


class BaseCorrector(ABC):
    """字幕纠错策略的抽象基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        """策略标识符，用于配置和日志"""
        ...

    @abstractmethod
    def correct(self, text: str, context: CorrectionContext) -> str:
        """
        对字幕文本执行纠错，返回纠正后的文本。
        即使无法纠正也必须返回原文，不得抛出异常阻断 pipeline。
        """
        ...

    def is_available(self, context: CorrectionContext) -> bool:
        """检查当前策略是否可用。不可用时 pipeline 跳过并记录日志。"""
        return True
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py::CorrectionContextTests tests/test_correctors.py::BaseCorrectorTests -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/correctors/__init__.py src/correctors/base.py tests/test_correctors.py
git commit -m "feat: add CorrectionContext and BaseCorrector ABC for pluggable correction strategies"
```

---

### Task 2: 创建 AlgorithmicCorrector — 从 analyzer 迁出算法纠错

**Files:**
- Create: `src/correctors/algorithmic.py`
- Test: `tests/test_correctors.py`

**Interfaces:**
- Consumes: `BaseCorrector` from Task 1, `CorrectionContext` from Task 1
- Produces: `AlgorithmicCorrector(name="algorithmic")` with `correct(text, context) -> str`, `_extract_proper_nouns(metadata)`, `_find_fuzzy_matches(text, noun)`, `_apply_corrections(text, nouns)`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_correctors.py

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
        # With very high threshold, close matches should not be corrected
        corrector = AlgorithmicCorrector(match_threshold=0.99)
        ctx = CorrectionContext(
            video_id="abc",
            video_metadata={"original_title": "ChatGPT", "description": ""}
        )
        text = "Chachi PT is great"
        result = corrector.correct(text, ctx)
        # With 0.99 threshold, "Chachi PT" should NOT match "ChatGPT"
        self.assertNotIn("ChatGPT", result)

    def test_extract_proper_nouns_filters_stopwords(self):
        from src.correctors.algorithmic import AlgorithmicCorrector
        corrector = AlgorithmicCorrector()
        nouns = corrector._extract_proper_nouns({
            "original_title": "The Quick Brown Fox and ChatGPT",
            "description": ""
        })
        self.assertIn("ChatGPT", nouns)
        # Common words should be filtered even if capitalized
        self.assertNotIn("The", nouns)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py::AlgorithmicCorrectorTests -v`
Expected: FAIL with `ImportError: cannot import name 'AlgorithmicCorrector'`

- [ ] **Step 3: Write implementation**

```python
# src/correctors/algorithmic.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py::AlgorithmicCorrectorTests -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/correctors/algorithmic.py tests/test_correctors.py
git commit -m "feat: add AlgorithmicCorrector with fuzzy matching (migrated from analyzer)"
```

---

### Task 3: 创建 CorrectorPipeline

**Files:**
- Create: `src/correctors/pipeline.py`
- Test: `tests/test_correctors.py`

**Interfaces:**
- Consumes: `BaseCorrector` from Task 1, `CorrectionContext` from Task 1, `AlgorithmicCorrector` from Task 2
- Produces: `CorrectorPipeline(correctors)` with `run(text, context) -> str`, `from_config(strategy_names, analyzer, extractor, file_manager)`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_correctors.py

class CorrectorPipelineTests(unittest.TestCase):
    def test_runs_correctors_in_order(self):
        from src.correctors.pipeline import CorrectorPipeline
        from src.correctors.base import BaseCorrector, CorrectionContext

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
        # "hello" → upper → "HELLO" → reverse → "OLLEH"
        self.assertEqual(result, "OLLEH")

    def test_skips_unavailable_correctors(self):
        from src.correctors.pipeline import CorrectorPipeline
        from src.correctors.base import BaseCorrector, CorrectionContext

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py::CorrectorPipelineTests -v`
Expected: FAIL with `ImportError: cannot import name 'CorrectorPipeline'`

- [ ] **Step 3: Write implementation**

```python
# src/correctors/pipeline.py
import logging
from typing import List, Optional

from src.correctors.base import BaseCorrector, CorrectionContext
from src.correctors.algorithmic import AlgorithmicCorrector

logger = logging.getLogger(__name__)


class CorrectorPipeline:
    """按配置顺序执行多个纠错策略"""

    def __init__(self, correctors: List[BaseCorrector]):
        self.correctors = correctors

    def run(self, text: str, context: CorrectionContext) -> str:
        for corrector in self.correctors:
            if not corrector.is_available(context):
                logger.info(f"纠错策略 {corrector.name} 不可用，跳过")
                continue
            logger.info(f"执行纠错策略: {corrector.name}")
            text = corrector.correct(text, context)
        return text

    @classmethod
    def from_config(cls, strategy_names: List[str],
                    analyzer=None, extractor=None, file_manager=None) -> 'CorrectorPipeline':
        """根据策略名称列表构建 pipeline 实例"""
        correctors = []
        for name in strategy_names:
            if name == 'none':
                continue
            elif name == 'algorithmic':
                correctors.append(AlgorithmicCorrector())
            elif name == 'cross_reference':
                from src.correctors.cross_reference import CrossReferenceCorrector
                correctors.append(CrossReferenceCorrector(extractor, file_manager))
            elif name == 'model':
                from src.correctors.model_corrector import ModelCorrector
                correctors.append(ModelCorrector(analyzer))
            else:
                logger.warning(f"未知纠错策略: {name}，跳过")
        return cls(correctors)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py::CorrectorPipelineTests -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/correctors/pipeline.py tests/test_correctors.py
git commit -m "feat: add CorrectorPipeline with from_config factory"
```

---

### Task 4: 创建 CrossReferenceCorrector

**Files:**
- Create: `src/correctors/cross_reference.py`
- Test: `tests/test_correctors.py`

**Interfaces:**
- Consumes: `BaseCorrector` from Task 1, `CorrectionContext` from Task 1, `YouTubeSubtitleExtractorAlt` (from `src/extractors/youtube_extractor.py`), `FileManager` (from `src/utils/file_manager.py`)
- Produces: `CrossReferenceCorrector(extractor, file_manager)` with `name="cross_reference"`, `correct(text, context) -> str`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_correctors.py
from unittest.mock import MagicMock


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
        extractor.get_available_transcripts.return_value = []
        corrector = CrossReferenceCorrector(extractor, MagicMock())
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
        # Should not call extractor since subtitles already in context
        extractor.get_available_transcripts.assert_not_called()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py::CrossReferenceCorrectorTests -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Write implementation**

```python
# src/correctors/cross_reference.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py::CrossReferenceCorrectorTests -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/correctors/cross_reference.py tests/test_correctors.py
git commit -m "feat: add CrossReferenceCorrector for multi-language subtitle cross-reference"
```

---

### Task 5: 新增纠错提示词 + 创建 ModelCorrector

**Files:**
- Modify: `src/prompts.py`
- Create: `src/correctors/model_corrector.py`
- Test: `tests/test_correctors.py`

**Interfaces:**
- Consumes: `BaseCorrector` from Task 1, `CorrectionContext` from Task 1, `Prompts` (from `src/prompts.py`), `OpenAIAnalyzer` (from `src/analyzers/openai_analyzer.py`)
- Produces: `ModelCorrector(analyzer, chunk_chars, temperature)` with `name="model"`, `correct(text, context) -> str`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_correctors.py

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py::ModelCorrectorPromptTests tests/test_correctors.py::ModelCorrectorTests -v`
Expected: FAIL with `AssertionError` (prompts not yet added)

- [ ] **Step 3: Add prompts to src/prompts.py**

Add these two items to the `Prompts` class in `src/prompts.py`:

```python
    CORRECT_SUBTITLE_SYSTEM = """你是一个专业的字幕纠错助手。你的任务是纠正YouTube自动生成字幕中的转写错误。

规则：
1) 专有名词（如ChatGPT、Claude、GPT-4o等）必须保持原文写法，不要音译或拆分；
2) 品牌名、产品名、人名等没有通用中文译名的一律保留原文；
3) 修正明显的语音识别错误（如同音字、拆分词、混淆词）；
4) 保持原文语言和格式不变，只纠正错误，不要翻译；
5) 如果不确定是否为错误，保留原文；
6) 只输出纠正后的字幕文本，不要添加任何解释或注释。"""

    @staticmethod
    def correct_subtitle_user(chunk_index: int, total_chunks: int,
                              subtitle_text: str,
                              video_metadata=None,
                              original_lang_subtitles: str = None,
                              discovered_nouns: list = None) -> str:
        prompt = f"以下是字幕的第 {chunk_index}/{total_chunks} 段，请纠正转写错误：\n\n<subtitle>\n{subtitle_text}\n</subtitle>"

        if video_metadata:
            title = video_metadata.get('original_title', '')
            desc = video_metadata.get('description', '')[:500]
            prompt += f"\n\n<video_info>\n标题: {title}\n简介: {desc}\n</video_info>"

        if discovered_nouns:
            nouns_str = '、'.join(discovered_nouns)
            prompt += f"\n\n<known_nouns>\n已知专有名词: {nouns_str}\n</known_nouns>"

        if original_lang_subtitles:
            prompt += f"\n\n<original>\n{original_lang_subtitles}\n</original>\n请对照原文纠正转写错误。"

        return prompt
```

- [ ] **Step 4: Write ModelCorrector implementation**

```python
# src/correctors/model_corrector.py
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
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/test_correctors.py::ModelCorrectorPromptTests tests/test_correctors.py::ModelCorrectorTests -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/prompts.py src/correctors/model_corrector.py tests/test_correctors.py
git commit -m "feat: add ModelCorrector and correction prompts for LLM-based subtitle correction"
```

---

### Task 6: 集成 — main.py 构建 pipeline + 命令行参数 + .env 配置

**Files:**
- Modify: `main.py`
- Modify: `.env`

**Interfaces:**
- Consumes: `CorrectorPipeline.from_config()` from Task 3, `CorrectionContext` from Task 1
- Produces: `YouTubeSummarizer` with `correction_pipeline` attribute, `--correction` CLI arg

- [ ] **Step 1: Add --correction argument to argparse in main()**

In `main.py`, add the `--correction` argument to the argparse section (after the existing `--version` line at line 219):

```python
    parser.add_argument('--correction', '-c',
                       help='字幕纠错策略（逗号分隔）: cross_reference,algorithmic,model,none；前缀+追加，如+model')
```

Pass the value to `YouTubeSummarizer`:

```python
    summarizer = YouTubeSummarizer(verbose=args.verbose, correction_override=args.correction)
```

- [ ] **Step 2: Add correction_override param and pipeline construction to YouTubeSummarizer**

Modify `__init__` to accept `correction_override`:

```python
    def __init__(self, verbose: bool = False, correction_override: str = None):
        self.error_handler = ErrorHandler(verbose)
        self.extractor = YouTubeSubtitleExtractorAlt()
        self.file_manager = FileManager()
        self.analyzer = None
        self.correction_pipeline = None
        self._cli_correction = correction_override
        self.last_video_id = None
        self.last_analysis_result = None
        self.last_markdown_content = None
        self.last_markdown_file = None
        self.last_video_metadata = None
```

Add pipeline construction in `initialize()`, after `self.analyzer = OpenAIAnalyzer()`:

```python
            # 初始化纠错 pipeline
            strategy_names = self._resolve_correction_strategies()
            self.correction_pipeline = CorrectorPipeline.from_config(
                strategy_names,
                analyzer=self.analyzer,
                extractor=self.extractor,
                file_manager=self.file_manager
            )
            self.error_handler.handle_info(f"纠错策略: {', '.join(c.name for c in self.correction_pipeline.correctors) or '无'}")
```

Add `_resolve_correction_strategies` method to the class:

```python
    def _resolve_correction_strategies(self) -> list:
        """合并 .env 默认策略和命令行覆盖"""
        import os
        env_strategies = os.getenv('SUBTITLE_CORRECTION_STRATEGIES', 'cross_reference,algorithmic')
        strategies = [s.strip() for s in env_strategies.split(',') if s.strip()]

        if self._cli_correction:
            if self._cli_correction.startswith('+'):
                strategies.append(self._cli_correction[1:].strip())
            else:
                strategies = [s.strip() for s in self._cli_correction.split(',') if s.strip()]

        if 'none' in strategies:
            return []
        return strategies
```

Add import at top of `main.py`:

```python
from src.correctors import CorrectionContext, CorrectorPipeline
```

- [ ] **Step 3: Replace scattered correction logic in process_video with pipeline call**

In `process_video`, replace lines 94-119 (the original_lang_subtitles download + load logic) and line 137 (translate call) with:

Remove lines 95-119 (the comment "用于翻译时对照的原始语言字幕" through the `break` at line 119).

After `self.error_handler.handle_info(f"成功提取{language}字幕")` (around line 128), add the pipeline call:

```python
            # 运行纠错 pipeline
            correction_context = CorrectionContext(
                video_id=video_id,
                video_metadata=video_metadata,
                subtitle_language=language
            )
            subtitles = self.correction_pipeline.run(subtitles, correction_context)
```

Then modify the translate call to use `correction_context`:

```python
                translated_subtitles = self.analyzer.translate_content_to_chinese(
                    subtitles,
                    correction_context.original_lang_subtitles or "",
                    video_metadata
                )
```

- [ ] **Step 4: Add configuration to .env**

Append to `.env`:

```env

# 字幕纠错策略（逗号分隔，按顺序执行）
# 可选值: cross_reference, algorithmic, model, none
# 默认: cross_reference,algorithmic
# SUBTITLE_CORRECTION_STRATEGIES=cross_reference,algorithmic
```

- [ ] **Step 5: Run existing tests to verify nothing is broken**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add main.py .env
git commit -m "feat: integrate CorrectorPipeline into main.py with --correction CLI arg and .env config"
```

---

### Task 7: 清理 analyzer — 删除已迁移的纠错代码

**Files:**
- Modify: `src/analyzers/openai_analyzer.py`
- Modify: `tests/test_core.py`

**Interfaces:**
- Consumes: AlgorithmicCorrector now lives in `src/correctors/algorithmic.py` (Task 2)
- Produces: Simplified `OpenAIAnalyzer` without `_correct_subtitle_chunks`, `_find_fuzzy_matches`, `_extract_proper_nouns`, `_fuzzy_replace`, `_current_video_metadata`

- [ ] **Step 1: Remove algorithmic correction code from openai_analyzer.py**

Delete the following from `src/analyzers/openai_analyzer.py`:

1. **Line 7**: `from difflib import SequenceMatcher` — no longer needed
2. **Lines 170-294**: Methods `_correct_subtitle_chunks`, `_find_fuzzy_matches`, `_extract_proper_nouns`
3. **Lines 296-372**: Method `_fuzzy_replace` (legacy implementation)
4. **Lines 855-861**: The "阶段1" block in `translate_content_to_chinese`:
   ```python
   # 阶段1：基于视频元数据的算法纠错（不依赖模型）
   self._current_video_metadata = video_metadata
   corrected_text = self._correct_subtitle_chunks(text, video_info)
   self._current_video_metadata = None
   if corrected_text is None:
       logger.warning("字幕纠错阶段失败，将使用原始字幕直接翻译")
       corrected_text = text
   ```
   Replace with: `corrected_text = text` (correction now handled by pipeline before translation)

5. **Line 853**: `video_info = self._format_video_info_for_translation(video_metadata)` — no longer needed since algorithmic correction is gone from here. Delete this line too.

6. **Method `_format_video_info_for_translation`** (lines 157-168): Delete entirely. This was only used by `_correct_subtitle_chunks` which is now in `AlgorithmicCorrector`.

- [ ] **Step 2: Update test_core.py if any tests reference deleted methods**

Check if any tests reference `_correct_subtitle_chunks`, `_find_fuzzy_matches`, `_extract_proper_nouns`, `_fuzzy_replace`, or `_format_video_info_for_translation`. If found, remove or update those tests.

Looking at `tests/test_core.py`, the `OpenAIAnalyzerHelpersTests` class does not directly test these methods, so no changes should be needed.

- [ ] **Step 3: Run all tests**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 4: Commit**

```bash
git add src/analyzers/openai_analyzer.py tests/test_core.py
git commit -m "refactor: remove migrated algorithmic correction code from openai_analyzer"
```

---

### Task 8: 更新 README.md 文档

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add correction strategy documentation to README**

Add a new section after the existing "使用方法" section, or add to the existing environment variables section:

```markdown
### 字幕纠错策略

程序支持三种可插拔的字幕纠错策略，可通过 `.env` 或命令行参数自由组合：

| 策略 | 说明 | 模型调用 |
|------|------|----------|
| `cross_reference` | 下载原始语言字幕供后续策略参考 | 无 |
| `algorithmic` | 从视频标题/简介提取专有名词，模糊匹配纠正转写错误 | 无 |
| `model` | 使用 LLM 深度纠正字幕中的转写错误 | 有 |

默认策略：`cross_reference,algorithmic`（与之前版本行为一致）

**.env 配置：**
```env
SUBTITLE_CORRECTION_STRATEGIES=cross_reference,algorithmic
```

**命令行参数：**
```bash
# 仅用模型纠错
python main.py "https://..." --correction model

# 交叉参考 + 模型
python main.py "https://..." --correction cross_reference,model

# 关闭所有纠错
python main.py "https://..." --correction none

# 在默认策略基础上追加模型纠错
python main.py "https://..." --correction +model
```
```

Update the environment variables table to include the new config items:

```markdown
| `SUBTITLE_CORRECTION_STRATEGIES` | 字幕纠错策略（逗号分隔） | `cross_reference,algorithmic` |
| `CORRECTION_MODEL_CHUNK_CHARS` | 模型纠错分块大小 | `4000` |
| `CORRECTION_MODEL_TEMPERATURE` | 模型纠错温度 | `0.3` |
| `CORRECTION_ALGORITHMIC_THRESHOLD` | 算法纠错模糊匹配阈值 | `0.65` |
| `CORRECTION_ALGORITHMIC_SHORT_THRESHOLD` | 短词匹配阈值 | `0.85` |
```

Update the project structure tree to include `src/correctors/`:

```
│   ├── correctors/           # 字幕纠错策略
│   │   ├── base.py           # BaseCorrector + CorrectionContext
│   │   ├── algorithmic.py    # 算法预纠正
│   │   ├── model_corrector.py # 模型纠错
│   │   ├── cross_reference.py # 多语言交叉参考
│   │   └── pipeline.py       # CorrectorPipeline 编排
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add correction strategy documentation to README"
```

---

### Task 9: 全量回归验证

**Files:**
- None (verification only)

- [ ] **Step 1: Run all unit tests**

Run: `cd D:/project/youtube_summarizer && uv run python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 2: Run debug_test.py if available**

Run: `cd D:/project/youtube_summarizer && uv run python debug_test.py`
Expected: System check passes without errors related to correctors module

- [ ] **Step 3: Verify default behavior unchanged**

Run: `cd D:/project/youtube_summarizer && uv run python -c "from main import YouTubeSummarizer; s = YouTubeSummarizer(); print('CLI correction:', s._cli_correction); strategies = s._resolve_correction_strategies(); print('Default strategies:', strategies)"`
Expected: `Default strategies: ['cross_reference', 'algorithmic']`

- [ ] **Step 4: Final commit if any fixes were needed**

```bash
git add -A
git commit -m "fix: address regression issues from correctors refactoring"
```
