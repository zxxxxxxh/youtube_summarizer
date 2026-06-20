# 字幕错误补偿策略化架构设计

> 日期: 2026-06-21
> 状态: Draft

## 1. 背景与目标

当前字幕纠错逻辑硬编码在 `openai_analyzer.py` 和 `main.py` 中，由三层固定流程组成：算法预纠正 → 多语言交叉参考 → 翻译提示词引导。存在以下问题：

1. **策略不可选**：用户无法选择跳过或替换某种纠错方式
2. **模型能力浪费**：部署了强模型时，算法预纠正可能不如模型直接纠错
3. **职责错位**：`_correct_subtitle_chunks` 等纯算法代码放在了 analyzer 中
4. **逻辑分散**：交叉参考字幕的加载散落在 `main.py` 的 `process_video` 中

**目标：** 将纠错逻辑重构为可插拔的策略架构，用户通过 `.env` + 命令行参数自由组合策略。

## 2. 架构设计

### 2.1 模块结构

```
src/correctors/
├── __init__.py              # 导出 CorrectorPipeline, 所有 Corrector 类
├── base.py                  # BaseCorrector 抽象基类 + CorrectionContext
├── algorithmic.py           # 算法预纠正（从 analyzer 迁出）
├── model_corrector.py       # 模型纠错策略
├── cross_reference.py       # 多语言交叉参考信息收集
└── pipeline.py              # CorrectorPipeline 编排执行
```

### 2.2 核心接口

```python
# base.py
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
    # pipeline 可追加：算法纠正发现的专有名词供后续模型纠错参考

class BaseCorrector(ABC):
    """字幕纠错策略的抽象基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        """策略标识符，用于配置和日志，如 'algorithmic', 'model', 'cross_reference'"""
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

### 2.3 Pipeline 编排

```python
# pipeline.py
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
            if name == 'cross_reference':
                correctors.append(CrossReferenceCorrector(extractor, file_manager))
            elif name == 'algorithmic':
                correctors.append(AlgorithmicCorrector())
            elif name == 'model':
                correctors.append(ModelCorrector(analyzer))
            else:
                logger.warning(f"未知纠错策略: {name}，跳过")
        return cls(correctors)
```

执行顺序由配置列表决定。推荐默认顺序：`cross_reference, algorithmic, model`。

- `cross_reference` 在前：不修改文本，仅将原始语言字幕注入 context，供后续策略使用
- `algorithmic` 居中：零成本快速纠正明显错误
- `model` 在后：利用 context 中积累的信息做深度纠正

## 3. 三个具体 Corrector 实现

### 3.1 AlgorithmicCorrector

从 `openai_analyzer.py` 迁出以下方法：
- `_extract_proper_nouns` → `AlgorithmicCorrector._extract_proper_nouns`
- `_find_fuzzy_matches` → `AlgorithmicCorrector._find_fuzzy_matches`
- `_correct_subtitle_chunks` → `AlgorithmicCorrector.correct`（主入口）
- `_fuzzy_replace` → **删除**（旧实现，已被 `_find_fuzzy_matches` 替代）

```python
# algorithmic.py
class AlgorithmicCorrector(BaseCorrector):
    """基于模糊匹配的算法预纠正，零模型调用"""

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
        # 将发现的专有名词追加到 context，供后续策略参考
        context.discovered_nouns.extend(nouns)
        return corrected

    def is_available(self, context: CorrectionContext) -> bool:
        return context.video_metadata is not None
```

与现有代码的区别：
- 构造参数可配置（阈值不再硬编码）
- 删除遗留 `_fuzzy_replace`
- 不再依赖 `self._current_video_metadata` 临时变量
- 发现的专有名词写入 `context.discovered_nouns`

### 3.2 ModelCorrector

```python
# model_corrector.py
class ModelCorrector(BaseCorrector):
    """使用 LLM 对字幕进行深度纠错，作为独立预处理步骤"""

    name = "model"

    def __init__(self, analyzer: 'OpenAIAnalyzer',
                 chunk_chars: int = 4000,
                 temperature: float = 0.3):
        self.analyzer = analyzer
        self.chunk_chars = chunk_chars
        self.temperature = temperature

    def is_available(self, context: CorrectionContext) -> bool:
        return self.analyzer is not None

    def correct(self, text: str, context: CorrectionContext) -> str:
        chunks = self._split_text(text, self.chunk_chars)
        corrected_chunks = []
        for i, chunk in enumerate(chunks, 1):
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
        return "\n\n".join(corrected_chunks)
```

设计要点：
- 持有 `OpenAIAnalyzer` 引用复用 `_chat`，不重复创建客户端
- 分块处理，块大小独立于翻译流程配置
- 模型返回空或异常时回退到原文
- 可利用 `context.discovered_nouns`（算法纠正发现的专有名词）和 `context.original_lang_subtitles`（交叉参考字幕）

### 3.3 CrossReferenceCorrector

将 `main.py` 中散落的"加载原始语言字幕"逻辑集中化：

```python
# cross_reference.py
class CrossReferenceCorrector(BaseCorrector):
    """将多语言字幕信息注入 context，供后续策略使用。

    不直接修改文本，而是将原始语言字幕填充到
    context.original_lang_subtitles 中。
    """

    name = "cross_reference"

    def __init__(self, extractor: 'YouTubeSubtitleExtractorAlt',
                 file_manager: 'FileManager'):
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
```

从 `main.py` 迁移的逻辑：
- Phase A：下载视频原始语言字幕并缓存（`main.py:101-109`）
- Phase B：遍历可用字幕语言加载非选中非中文缓存字幕（`main.py:112-119`）

## 4. 配置设计

### 4.1 .env 配置

```env
# 字幕纠错策略（逗号分隔，按顺序执行）
# 可选值: cross_reference, algorithmic, model, none
# 默认: cross_reference,algorithmic
SUBTITLE_CORRECTION_STRATEGIES=cross_reference,algorithmic

# 模型纠错专用配置（仅当 model 策略启用时生效）
CORRECTION_MODEL_CHUNK_CHARS=4000
CORRECTION_MODEL_TEMPERATURE=0.3

# 算法纠错专用配置（仅当 algorithmic 策略启用时生效）
CORRECTION_ALGORITHMIC_THRESHOLD=0.65
CORRECTION_ALGORITHMIC_SHORT_THRESHOLD=0.85
```

### 4.2 命令行参数

```bash
# 使用默认策略
python main.py "https://www.youtube.com/watch?v=VIDEO_ID"

# 仅用模型纠错（跳过算法预纠正）
python main.py "https://..." --correction model

# 组合策略：交叉参考 + 模型
python main.py "https://..." --correction cross_reference,model

# 关闭所有纠错
python main.py "https://..." --correction none

# 临时追加模型纠错到默认策略
python main.py "https://..." --correction +model
```

命令行优先级：
- `--correction <列表>` → 完全覆盖 .env 配置
- `--correction +<策略>` → 在 .env 默认策略末尾追加该策略
- 不指定 → 使用 .env 中的 `SUBTITLE_CORRECTION_STRATEGIES`

### 4.4 Pipeline 构建

`YouTubeSummarizer` 在 `initialize()` 方法中构建 `correction_pipeline`：

```python
# main.py YouTubeSummarizer.initialize()
strategy_names = self._resolve_correction_strategies()
self.correction_pipeline = CorrectorPipeline.from_config(
    strategy_names,
    analyzer=self.analyzer,
    extractor=self.extractor,
    file_manager=self.file_manager
)

def _resolve_correction_strategies(self) -> List[str]:
    """合并 .env 默认策略和命令行覆盖"""
    # 从 .env 读取
    env_strategies = os.getenv('SUBTITLE_CORRECTION_STRATEGIES', 'cross_reference,algorithmic')
    strategies = [s.strip() for s in env_strategies.split(',') if s.strip()]

    # 命令行覆盖（在 main() 的 argparse 中解析）
    if self._cli_correction:
        if self._cli_correction.startswith('+'):
            strategies.append(self._cli_correction[1:])
        else:
            strategies = [s.strip() for s in self._cli_correction.split(',') if s.strip()]

    if 'none' in strategies:
        return []
    return strategies
```

### 4.3 默认值

默认策略为 `cross_reference,algorithmic`（与当前行为一致，不引入破坏性变更）。

## 5. 提示词新增

在 `src/prompts.py` 中新增模型纠错专用提示词：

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
                          video_metadata: Optional[Dict[str, Any]] = None,
                          original_lang_subtitles: Optional[str] = None,
                          discovered_nouns: Optional[List[str]] = None) -> str:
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

## 6. 集成变更

### 6.1 main.py 变更

`process_video` 方法中的纠错相关逻辑替换为 pipeline 调用：

**Before（散落在 process_video 中的纠错逻辑）：**
```python
# Phase A: 下载原始语言字幕
original_lang = self.extractor.get_original_language(video_id, language)
...
# Phase B: 加载非选中非中文字幕
available = self.extractor.get_available_transcripts(video_id)
for lang_code in available:
    ...
# 翻译时传入 original_lang_subtitles
translated_subtitles = self.analyzer.translate_content_to_chinese(
    subtitles, original_lang_subtitles or "", video_metadata)
```

**After：**
```python
# 构建纠错上下文
correction_context = CorrectionContext(
    video_id=video_id,
    video_metadata=video_metadata,
    subtitle_language=language
)

# 运行纠错 pipeline
corrected_subtitles = self.correction_pipeline.run(subtitles, correction_context)
# context 中可能已被 CrossReferenceCorrector 填充了 original_lang_subtitles

# 翻译时传入纠错后的文本和交叉参考信息
translated_subtitles = self.analyzer.translate_content_to_chinese(
    corrected_subtitles,
    correction_context.original_lang_subtitles or "",
    video_metadata
)
```

### 6.2 openai_analyzer.py 变更

1. **删除**以下方法（迁移到 `algorithmic.py`）：
   - `_correct_subtitle_chunks`
   - `_find_fuzzy_matches`
   - `_extract_proper_nouns`
   - `_fuzzy_replace`（旧实现，直接删除）

2. **简化** `translate_content_to_chinese`：
   - 删除"阶段1：基于视频元数据的算法纠错"部分
   - 算法纠错已由 pipeline 在 main.py 中完成
   - 翻译时仍保留 `<original>` 块交叉参考（这是翻译质量保障，不是纠错策略）

3. **删除** `self._current_video_metadata` 临时变量

### 6.3 新增文件清单

| 文件 | 说明 |
|------|------|
| `src/correctors/__init__.py` | 模块导出 |
| `src/correctors/base.py` | BaseCorrector + CorrectionContext |
| `src/correctors/algorithmic.py` | 算法预纠正 |
| `src/correctors/model_corrector.py` | 模型纠错 |
| `src/correctors/cross_reference.py` | 多语言交叉参考 |
| `src/correctors/pipeline.py` | Pipeline 编排 |

### 6.4 修改文件清单

| 文件 | 变更 |
|------|------|
| `main.py` | 构建 pipeline，替换散落的纠错逻辑，增加 `--correction` 命令行参数 |
| `src/analyzers/openai_analyzer.py` | 删除已迁移的纠错方法和临时变量 |
| `src/prompts.py` | 新增 `CORRECT_SUBTITLE_SYSTEM` 和 `correct_subtitle_user` |
| `.env` | 新增 `SUBTITLE_CORRECTION_STRATEGIES` 等配置项 |
| `README.md` | 文档更新 |
| `tests/test_core.py` | 新增 correctors 模块测试 |

## 7. 迁移策略

分 3 个阶段渐进迁移，每个阶段可独立提交和验证：

### 阶段 1：基础设施 + 算法迁移（不改变外部行为）

1. 创建 `src/correctors/` 模块，实现 `base.py`、`algorithmic.py`、`pipeline.py`
2. 将 `_correct_subtitle_chunks`、`_find_fuzzy_matches`、`_extract_proper_nouns` 从 analyzer 迁到 `AlgorithmicCorrector`
3. 删除 `_fuzzy_replace` 旧实现
4. 在 `main.py` 中构建 pipeline 并调用，**但默认策略硬编码为 `cross_reference,algorithmic`**，行为与当前完全一致
5. 验证：运行 `quality_harness.py` 确保输出不变

### 阶段 2：新增模型纠错策略 + 配置系统

1. 实现 `model_corrector.py`
2. 实现 `cross_reference.py`，从 main.py 迁移字幕加载逻辑
3. 新增 `.env` 配置项和命令行参数 `--correction`
4. 新增 `CORRECT_SUBTITLE_SYSTEM` 和 `correct_subtitle_user` 提示词
5. 验证：手动测试 `--correction model` 和 `--correction none`

### 阶段 3：清理 + 文档 + 测试

1. 从 `openai_analyzer.py` 中删除已迁移的代码
2. 清理 `main.py` 中已迁移到 correctors 的逻辑
3. 更新 README.md
4. 补充单元测试
5. 验证：完整回归测试

## 8. 向后兼容性

- 默认策略 `cross_reference,algorithmic` 与当前行为完全一致
- 不指定任何新配置时，系统行为无变化
- 现有的 `translate_content_to_chinese` 中 `<original>` 块交叉参考保留（属于翻译质量保障，不归纠错策略管辖）
