# YouTube视频摘要生成器

一个自动提取YouTube视频字幕并生成智能分析报告的Python工具。

## 功能特性

- 🎬 自动提取YouTube视频字幕
- 🌍 优先获取中文，英文自动翻译
- 📊 使用OpenAI GPT进行内容分析
- 📝 生成结构化的Markdown分析报告
- 🗂️ 自动保存字幕文件和分析报告
- ⚠️ 完善的错误处理和用户友好提示

## 安装使用

### 1. 环境要求
- Python 3.11+
- OpenAI API密钥

### 2. 安装依赖
```bash
# 推荐使用uv包管理器
pip install uv
uv sync

# 或者使用pip
pip install -r requirements.txt
```

### 3. 配置API密钥
编辑 `.env` 文件：
```
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-3.5-turbo
OPENAI_BASE_URL=https://api.openai.com/v1
MAX_TOKENS=4000
TEMPERATURE=0.7
CHUNK_CHARS=6000
YOUTUBE_MAX_RETRIES=3
YOUTUBE_RETRY_BASE_DELAY=1.5
# 可选：YouTube字幕请求代理
# YOUTUBE_HTTP_PROXY=http://127.0.0.1:7890
# YOUTUBE_HTTPS_PROXY=http://127.0.0.1:7890
```

**注意**：如果你使用OpenAI镜像网站，请将 `OPENAI_BASE_URL` 修改为你的镜像网站地址，例如：
```
OPENAI_BASE_URL=https://your-mirror-site.com/v1
```

### 4. 运行程序
```bash
python main.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

### 可选参数
- `--translate, -t`: 将英文字幕翻译为中文
- `--verbose, -v`: 显示详细输出
- `--version`: 显示版本信息

## 输出文件

程序会在 `archive/` 目录下生成：
- `{video_id}_{language}.txt` - 原始字幕文件
- `{video_id}.md` - Markdown格式的分析报告

再次处理同一个视频时，程序会优先复用 `archive/` 中已保存的字幕，避免重复请求 YouTube。

## 分析报告内容

分析报告包含：
- 📋 视频标题建议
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
├── tests/                     # 单元测试
├── requirements.txt           # pip兼容依赖列表
├── pyproject.toml             # 项目配置
├── .env                       # 环境变量
├── 系统概要设计.md            # 系统设计文档
├── src/                       # 源代码目录
│   ├── core/                  # 核心模块
│   ├── extractors/           # 字幕提取器
│   │   ├── __init__.py
│   │   └── youtube_extractor.py
│   ├── analyzers/            # 内容分析器
│   │   ├── __init__.py
│   │   └── openai_analyzer.py
│   ├── utils/                 # 工具模块
│   │   ├── __init__.py
│   │   ├── error_handler.py
│   │   └── file_manager.py
│   └── __init__.py
├── archive/                   # 输出文件目录
│   ├── {video_id}.md         # 分析报告
│   ├── {video_id}_en.txt     # 英文字幕
│   └── {video_id}_zh-CN.txt  # 中文字幕
```

## 常见问题

### 1. 网络连接问题
确保你的网络可以访问YouTube和OpenAI API。

### 2. API密钥错误
检查 `.env` 文件中的API密钥是否正确。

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
```

## 许可证

MIT License
