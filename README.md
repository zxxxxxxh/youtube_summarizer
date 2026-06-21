# YouTube 视频摘要生成器

自动提取 YouTube 视频字幕，使用大语言模型生成结构化中文分析报告的命令行工具。

支持本地 LM Studio 推理（零成本运行），也兼容任何 OpenAI 兼容的远程 API 服务。

## 功能特性

- 🎬 **自动提取字幕** — 优先获取中文字幕，其次英文，自动回退到其他可用语言
- 🌍 **智能翻译** — 非中文字幕自动使用模型翻译为中文，同时保留原始字幕文件
- 📊 **结构化分析** — 生成包含核心观点、关键信息、章节整理、话题分类的 Markdown 报告
- 🧾 **视频信息存档** — 保存原始标题、中文标题、频道和简介，翻译后嵌入报告
- 🔧 **可插拔纠错** — 三种字幕纠错策略（算法/模型/交叉参考），按需自由组合
- 🗂️ **智能缓存** — 字幕和视频信息自动缓存，重复处理同一视频不重复请求
- ⚠️ **健壮性** — 多次重试、JSON 解析容错、HTML 响应检测、友好错误提示

## 快速开始

### 1. 环境要求

- Python 3.11+
- LM Studio（本地推理），或任何 OpenAI 兼容 API 服务
- 可访问 YouTube 的网络环境（国内可能需要代理）

### 2. 安装

```bash
# 克隆项目
git clone https://github.com/<your-username>/youtube_summarizer.git
cd youtube_summarizer

# 推荐使用 uv 安装依赖（更快）
pip install uv
uv sync

# 或使用 pip
pip install -r requirements.txt
```

### 3. 配置模型服务

#### 方式 A：LM Studio 本地推理（零成本）

1. 下载并安装 [LM Studio](https://lmstudio.ai/)
2. 在 LM Studio 中搜索并下载模型（推荐 `qwen3.5-0.8b` 或更大的模型）
3. 启动 OpenAI 兼容服务（点击 "Start Server"），默认端口 `1234`

#### 方式 B：远程 API 服务

支持任何 OpenAI 兼容 API，包括：
- OpenAI 官方 API
- 国内镜像站
- 自建推理服务（vLLM、Ollama 等）

### 4. 配置环境变量

复制 `.env` 文件（如不存在则创建），填入你的配置：

```env
# === 必填 ===
OPENAI_API_KEY=lm-studio          # LM Studio 填任意非空值；远程 API 填真实密钥
OPENAI_MODEL=qwen3.5-0.8b         # 模型名称
OPENAI_BASE_URL=http://localhost:1234/v1  # LM Studio 默认地址；远程 API 填服务端点

# === 可选 ===
MAX_TOKENS=4000                    # API 最大输出 token 数
TEMPERATURE=0.2                    # 生成温度（越低越确定）
ANALYSIS_MAX_RETRIES=3             # 分析重试次数
CHUNK_CHARS=10000                  # 长字幕分块大小
TRANSLATION_CHUNK_CHARS=4000       # 翻译分块大小

# 字幕纠错策略（逗号分隔，按顺序执行）
# 可选值: cross_reference, algorithmic, model, none
# 默认不纠错，启用示例:
# SUBTITLE_CORRECTION_STRATEGIES=cross_reference,algorithmic

YOUTUBE_MAX_RETRIES=3              # YouTube 请求重试次数
YOUTUBE_RETRY_BASE_DELAY=1.5       # 重试基础延迟（秒）
# 可选：YouTube 字幕请求代理
# YOUTUBE_HTTP_PROXY=http://127.0.0.1:7890
# YOUTUBE_HTTPS_PROXY=http://127.0.0.1:7890
```

### 5. 运行

```bash
python main.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

程序将自动：提取字幕 → 翻译（如非中文）→ 分析内容 → 生成报告。

## 命令行参数

```
python main.py URL [选项]

位置参数:
  URL                   YouTube 视频 URL

选项:
  --translate, -t       兼容旧参数；非中文字幕默认会自动翻译为中文
  --no-translate        不自动翻译非中文字幕，直接使用原文分析
  --correction, -c STR  字幕纠错策略（逗号分隔），如 algorithmic、cross_reference,algorithmic、
                        model、none；前缀 + 追加策略（如 +model）；默认不纠错
  --verbose, -v         显示详细输出
  --version             显示版本信息
```

## 使用示例

### 基本用法

```bash
# 最简运行（默认不纠错、自动翻译）
python main.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

### 启用字幕纠错

```bash
# 启用算法纠错（推荐入门，零模型调用成本）
python main.py "https://..." --correction algorithmic

# 启用完整纠错流程（交叉参考 + 算法）
python main.py "https://..." --correction cross_reference,algorithmic

# 使用模型深度纠错（需较强模型）
python main.py "https://..." --correction model

# 交叉参考 + 模型（最强纠错组合）
python main.py "https://..." --correction cross_reference,model

# 在 .env 配置基础上追加模型纠错
python main.py "https://..." --correction +model

# 关闭纠错
python main.py "https://..." --correction none
```

### 使用远程 API

```bash
# 使用 OpenAI 官方 API
OPENAI_API_KEY=sk-xxx OPENAI_MODEL=gpt-4o OPENAI_BASE_URL=https://api.openai.com/v1 \
  python main.py "https://..."

# 使用国内镜像
OPENAI_API_KEY=your-key OPENAI_BASE_URL=https://your-mirror.com/v1 \
  python main.py "https://..."
```

## 字幕纠错策略

YouTube 自动生成字幕常包含转写错误（如 "ChatGPT" 被识别为 "Chachi PT"）。程序提供三种可插拔纠错策略：

| 策略 | 名称 | 原理 | 模型调用 | 适用场景 |
|------|------|------|----------|----------|
| 算法纠正 | `algorithmic` | 从视频标题/简介提取专有名词，模糊匹配并替换字幕中的错误 | 无 | 专有名词错误，零成本 |
| 交叉参考 | `cross_reference` | 下载视频原始语言字幕，供后续策略或翻译时对照 | 无 | 多语言字幕可用的视频 |
| 模型纠正 | `model` | 将字幕 + 视频信息 + 交叉参考字幕发给 LLM，输出纠正后文本 | 有 | 部署了较强模型时 |

**策略组合建议：**

| 模型能力 | 推荐配置 |
|----------|----------|
| 小模型（≤1B） | `--correction algorithmic` |
| 中等模型（7B-14B） | `--correction cross_reference,algorithmic` |
| 大模型（70B+）或远程 API | `--correction cross_reference,algorithmic,model` |

## 输出文件

程序在 `archive/` 目录下为每个视频生成以下文件：

| 文件 | 说明 |
|------|------|
| `{video_id}_{lang}.txt` | 原始字幕文件（如 `_en.txt`、`_ja.txt`） |
| `{video_id}_zh-CN.txt` | 翻译后的中文字幕（原始字幕非中文时生成） |
| `{video_id}_metadata.json` | 视频元数据（原始标题、中文标题、频道、简介） |
| `{video_id}.md` | 结构化分析报告 |

**缓存机制：** 再次处理同一视频时，程序优先读取 `archive/` 中的缓存，跳过已完成的 YouTube 请求和翻译步骤。

## 分析报告内容

生成的 Markdown 报告包含以下部分：

- 📋 **视频标题** — 基于内容的标题建议
- 🧾 **视频信息** — 原始标题、中文标题、频道、视频简介
- 🎯 **核心观点总结** — 视频的主要观点和论据
- 🔑 **关键信息** — 提取的要点列表
- 📑 **分章节整理** — 按主题分段的内容摘要
- 🏷️ **主要话题** — 视频涉及的话题标签
- 🎨 **风格分析** — 视频的讲述风格特征

## 项目结构

```
youtube_summarizer/
├── main.py                    # 主程序入口
├── debug_test.py              # 系统调试工具
├── quality_harness.py         # 质量回归测试
├── tests/                     # 单元测试
│   ├── test_core.py           # 核心模块测试
│   └── test_correctors.py     # 纠错策略测试
├── requirements.txt           # pip 依赖列表
├── pyproject.toml             # 项目配置（uv/pip）
├── .env                       # 环境变量（不提交到 git）
├── src/                       # 源代码
│   ├── extractors/            # 字幕提取
│   │   └── youtube_extractor.py
│   ├── analyzers/             # 内容分析
│   │   └── openai_analyzer.py
│   ├── correctors/            # 字幕纠错策略
│   │   ├── __init__.py
│   │   ├── base.py            # BaseCorrector + CorrectionContext
│   │   ├── algorithmic.py     # 算法预纠正
│   │   ├── model_corrector.py # 模型纠错
│   │   ├── cross_reference.py # 多语言交叉参考
│   │   └── pipeline.py        # CorrectorPipeline 编排
│   ├── utils/                 # 工具
│   │   ├── error_handler.py
│   │   └── file_manager.py
│   └── prompts.py             # LLM 提示词模板
├── archive/                   # 输出目录（自动生成，不提交到 git）
└── harness_runs/              # 质量测试输出（自动生成）
```

## 工作流程

```
YouTube URL
    │
    ▼
提取视频 ID → 获取视频元数据（标题/简介）→ 翻译元数据为中文
    │
    ▼
加载缓存字幕 或 从 YouTube 下载字幕
    │
    ▼
纠错 Pipeline（可选，按配置顺序执行）
    │  ├─ cross_reference: 下载原始语言字幕，注入上下文
    │  ├─ algorithmic: 模糊匹配纠正专有名词
    │  └─ model: LLM 深度纠错
    │
    ▼
非中文字幕？ ─是─→ 模型翻译为中文（保留 <original> 块交叉参考）
    │
    ▼
模型分析内容 → 生成结构化 JSON → 转换为 Markdown 报告
    │
    ▼
保存到 archive/ 目录
```

## 常见问题

### 网络连接问题
确保你的网络可以访问 YouTube。国内用户可能需要配置代理：
```env
YOUTUBE_HTTP_PROXY=http://127.0.0.1:7890
YOUTUBE_HTTPS_PROXY=http://127.0.0.1:7890
```

### 本地模型连接失败
1. 确认 LM Studio 已启动本地服务
2. 确认模型已加载
3. 确认 `.env` 中 `OPENAI_BASE_URL=http://localhost:1234/v1`

### 字幕提取失败
不是所有 YouTube 视频都有字幕。如果频繁失败，可调整重试参数：
```env
YOUTUBE_MAX_RETRIES=5
YOUTUBE_RETRY_BASE_DELAY=2.0
```

### 分析报告不完整
小模型可能输出不完整的 JSON。程序会自动重试（由 `ANALYSIS_MAX_RETRIES` 控制），重试时降低温度以提高确定性。如仍有问题，建议使用更大参数的模型。

### 模型返回 HTML 页面
通常是 API 镜像站的鉴权或拦截问题，请检查 API 密钥和服务地址是否正确。

## 测试与诊断

```bash
# 运行全部单元测试
uv run python -m unittest

# 本地诊断（不访问 YouTube 或模型 API）
uv run python debug_test.py

# 质量回归测试（需要模型服务运行）
uv run python quality_harness.py --repeat 2

# 测试指定视频
uv run python quality_harness.py "https://www.youtube.com/watch?v=VIDEO_ID" --repeat 2
```

`quality_harness.py` 在 `harness_runs/` 下为每轮运行保存详细中间结果，用于检查报告完整性和 Markdown 对齐。

## 技术栈

- **语言**: Python 3.11+
- **字幕提取**: [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api)
- **模型调用**: [openai](https://github.com/openai/openai-python) Python SDK（兼容任何 OpenAI API）
- **包管理**: [uv](https://github.com/astral-sh/uv)（推荐）或 pip

## 许可证

MIT License
