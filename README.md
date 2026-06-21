# YouTube视频摘要生成器

一个自动提取YouTube视频字幕并生成智能分析报告的Python工具。

## 功能特性

- 🎬 自动提取YouTube视频字幕
- 🌍 优先获取中文，非中文字幕自动使用本地模型翻译
- 📊 默认使用LM Studio本地OpenAI兼容服务进行内容分析
- 📝 生成结构化的Markdown分析报告
- 🧾 保存视频原始标题、中文标题、频道和简介信息
- 🔧 可插拔的字幕纠错策略（算法/模型/交叉参考）
- 🗂️ 自动保存字幕文件和分析报告
- ⚠️ 完善的错误处理和用户友好提示

## 安装使用

### 1. 环境要求
- Python 3.11+
- LM Studio本地推理服务，或其他OpenAI兼容API服务

### 2. 安装依赖
```bash
# 推荐使用uv包管理器
pip install uv
uv sync

# 或者使用pip
pip install -r requirements.txt
```

### 3. 配置本地模型

先在 LM Studio 中启动 OpenAI 兼容服务，并加载模型：

- 模型：`qwen3.5-0.8b`
- 服务地址：`http://localhost:1234/v1`

编辑 `.env` 文件：
```
OPENAI_API_KEY=lm-studio
OPENAI_MODEL=qwen3.5-0.8b
OPENAI_BASE_URL=http://localhost:1234/v1
MAX_TOKENS=4000
TEMPERATURE=0.2
ANALYSIS_MAX_RETRIES=3
CHUNK_CHARS=10000
TRANSLATION_CHUNK_CHARS=4000
# 字幕纠错策略（逗号分隔，按顺序执行）
# 可选值: cross_reference, algorithmic, model, none
# 默认不纠错，启用示例:
# SUBTITLE_CORRECTION_STRATEGIES=cross_reference,algorithmic
YOUTUBE_MAX_RETRIES=3
YOUTUBE_RETRY_BASE_DELAY=1.5
# 可选：YouTube字幕请求代理
# YOUTUBE_HTTP_PROXY=http://127.0.0.1:7890
# YOUTUBE_HTTPS_PROXY=http://127.0.0.1:7890
```

`OPENAI_API_KEY` 对 LM Studio 可以是任意非空值，OpenAI SDK 只要求该字段存在。

如果你使用远程 OpenAI 兼容服务，请将 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY` 修改为对应服务的配置，例如：
```
OPENAI_BASE_URL=https://your-mirror-site.com/v1
```

### 4. 运行程序
```bash
python main.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

### 可选参数
- `--translate, -t`: 兼容旧参数；非中文字幕默认会自动翻译为中文
- `--no-translate`: 不自动翻译非中文字幕，直接使用原文分析
- `--correction, -c`: 字幕纠错策略（逗号分隔），如 `model`、`cross_reference,algorithmic`、`none`；前缀 `+` 追加策略
- `--verbose, -v`: 显示详细输出
- `--version`: 显示版本信息

### 字幕纠错策略

程序支持三种可插拔的字幕纠错策略，可通过 `.env` 或命令行参数自由组合：

| 策略 | 说明 | 模型调用 |
|------|------|----------|
| `cross_reference` | 下载原始语言字幕供后续策略参考 | 无 |
| `algorithmic` | 从视频标题/简介提取专有名词，模糊匹配纠正转写错误 | 无 |
| `model` | 使用 LLM 深度纠正字幕中的转写错误 | 有 |

默认不纠错，需通过 `.env` 或命令行参数启用：

```bash
# 启用算法纠错（推荐入门配置）
python main.py "https://..." --correction algorithmic

# 启用完整纠错流程
python main.py "https://..." --correction cross_reference,algorithmic
# 仅用模型纠错
python main.py "https://..." --correction model

# 交叉参考 + 模型
python main.py "https://..." --correction cross_reference,model

# 关闭所有纠错
python main.py "https://..." --correction none

# 在默认策略基础上追加模型纠错
python main.py "https://..." --correction +model
```

## 输出文件

程序会在 `archive/` 目录下生成：
- `{video_id}_{language}.txt` - 原始字幕文件
- `{video_id}_zh-CN.txt` - 模型翻译后的中文字幕文件（原始字幕不是中文时）
- `{video_id}_metadata.json` - 视频信息，包括原始标题、中文标题、频道、简介等
- `{video_id}.md` - Markdown格式的分析报告

再次处理同一个视频时，程序会优先复用 `archive/` 中已保存的字幕和视频信息，避免重复请求 YouTube。

## 分析报告内容

分析报告包含：
- 📋 视频标题建议
- 🧾 原始标题、中文标题、频道和视频简介
- 🎯 核心观点总结
- 🔑 关键信息提取
- 📑 分章节内容整理
- 🏷️ 主要话题分类
- 🎨 视频风格分析

## 项目结构

```
youtube_summarizer/
├── main.py                    # 主程序入口
├── debug_test.py              # 系统调试工具
├── quality_harness.py         # 质量回归harness
├── tests/                     # 单元测试
├── requirements.txt           # pip兼容依赖列表
├── pyproject.toml             # 项目配置
├── .env                       # 环境变量
├── src/                       # 源代码目录
│   ├── core/                  # 核心模块
│   ├── extractors/           # 字幕提取器
│   │   ├── __init__.py
│   │   └── youtube_extractor.py
│   ├── analyzers/            # 内容分析器
│   │   ├── __init__.py
│   │   └── openai_analyzer.py
│   ├── correctors/           # 字幕纠错策略
│   │   ├── __init__.py
│   │   ├── base.py           # BaseCorrector + CorrectionContext
│   │   ├── algorithmic.py    # 算法预纠正
│   │   ├── model_corrector.py # 模型纠错
│   │   ├── cross_reference.py # 多语言交叉参考
│   │   └── pipeline.py       # CorrectorPipeline 编排
│   ├── utils/                 # 工具模块
│   │   ├── __init__.py
│   │   ├── error_handler.py
│   │   └── file_manager.py
│   └── __init__.py
├── archive/                   # 输出文件目录
│   ├── {video_id}.md         # 分析报告
│   ├── {video_id}_metadata.json # 视频信息
│   ├── {video_id}_en.txt     # 英文字幕
│   └── {video_id}_zh-CN.txt  # 中文字幕
```

## 常见问题

### 1. 网络连接问题
确保你的网络可以访问YouTube。使用本地LM Studio时，程序只需要访问 `http://localhost:1234/v1`。

### 2. 本地模型连接失败
确认 LM Studio 已启动本地服务，模型 `qwen3.5-0.8b` 已加载，且 `.env` 中的 `OPENAI_BASE_URL` 是 `http://localhost:1234/v1`。

### 3. 字幕提取失败
不是所有YouTube视频都有字幕，请确认视频有可用字幕。

如果频繁处理视频，建议降低请求频率并配置 `YOUTUBE_MAX_RETRIES`、`YOUTUBE_RETRY_BASE_DELAY`。需要代理时可以设置 `YOUTUBE_HTTP_PROXY` 和 `YOUTUBE_HTTPS_PROXY`。

### 4. 依赖包问题
确保安装了所有必需的依赖包。

## 测试和诊断

```bash
# 离线单元测试
uv run python -m unittest

# 本地诊断，不访问YouTube或OpenAI
uv run python debug_test.py

# 质量harness：重复处理默认回归视频，检查报告完整性和解析/Markdown对齐
uv run python quality_harness.py --repeat 2

# 测试多个视频
uv run python quality_harness.py "https://www.youtube.com/watch?v=VIDEO_ID_1" "https://www.youtube.com/watch?v=VIDEO_ID_2" --repeat 2
```

`quality_harness.py` 会在 `harness_runs/` 下为每轮运行保存：
- `raw_response.txt`: 模型原始分析返回
- `analysis.json`: 程序解析和规范化后的结构化结果
- `markdown.md`: 最终报告
- `attempts.json`: 每次分析重试的温度、返回长度和解析状态

Harness 会同时检查两类问题：报告是否足够完整，以及 `analysis.json` 中的标题、总结、关键点数量、章节数量、话题数量是否正确渲染到 `markdown.md`。

## 许可证

MIT License
