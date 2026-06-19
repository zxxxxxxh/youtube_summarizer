# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

This is a YouTube video summarizer that extracts subtitles from YouTube videos, translates non-Chinese subtitles with an OpenAI-compatible local model service, and generates structured Chinese markdown reports. The default inference target is LM Studio running `qwen3.5-0.8b`.

## Development Environment

This project uses **uv** for dependency management. All development should be done within the uv virtual environment.

### Essential Commands

```bash
# Install and sync dependencies
uv sync

# Run the main program
python main.py "https://www.youtube.com/watch?v=VIDEO_ID"

# Disable automatic translation for non-Chinese subtitles
python main.py "https://www.youtube.com/watch?v=VIDEO_ID" --no-translate

# Run with verbose output
python main.py "https://www.youtube.com/watch?v=VIDEO_ID" --verbose

# Run debug tests
python debug_test.py
```

## Architecture

### Core Components

1. **Main Entry Point** (`main.py`)
   - Orchestrates the entire video processing pipeline
   - Handles command-line arguments and user interaction
   - Manages component lifecycle and error handling

2. **YouTube Subtitle Extraction** (`src/extractors/youtube_extractor.py`)
   - **Critical**: Uses `youtube-transcript-api` instead of pytube (which failed with HTTP 400 errors)
   - Prioritizes Chinese subtitles (zh, zh-CN, zh-TW, zh-Hant)
   - Falls back to English subtitles with optional translation
   - Handles video ID extraction and subtitle cleaning

3. **OpenAI-Compatible Content Analysis** (`src/analyzers/openai_analyzer.py`)
   - **Important**: All output must be in Chinese regardless of input language
   - Defaults to LM Studio at `http://localhost:1234/v1`
   - Uses `qwen3.5-0.8b` unless overridden by environment variables
   - Uses the model to translate non-Chinese subtitles before analysis
   - Generates structured analysis with JSON response parsing
   - Creates comprehensive markdown reports with specific sections

4. **File Management** (`src/utils/file_manager.py`)
   - Manages `archive/` directory structure
   - Saves original subtitles as `{video_id}_{language}.txt`
   - Saves analysis reports as `{video_id}.md`
   - Handles UTF-8 encoding for Chinese content

5. **Error Handling** (`src/utils/error_handler.py`)
   - Custom exception hierarchy with error types
   - User-friendly error messages in Chinese
   - Comprehensive logging to `youtube_summarizer.log`
   - Dependency validation and API key checking

### Configuration

**Environment Variables** (`.env` file):
- `OPENAI_API_KEY`: Any non-empty value for LM Studio, real key for remote services
- `OPENAI_MODEL`: Model to use (default: `qwen3.5-0.8b`)
- `OPENAI_BASE_URL`: OpenAI-compatible endpoint (default: `http://localhost:1234/v1`)
- `MAX_TOKENS`: Maximum tokens for API responses
- `TEMPERATURE`: Response temperature (0.0-1.0)
- `CHUNK_CHARS`: Subtitle chunk size for long-video summarization
- `TRANSLATION_CHUNK_CHARS`: Subtitle chunk size for model translation
- `YOUTUBE_MAX_RETRIES`: Max retry attempts for YouTube transcript requests
- `YOUTUBE_RETRY_BASE_DELAY`: Base delay in seconds for exponential backoff
- `YOUTUBE_HTTP_PROXY` / `YOUTUBE_HTTPS_PROXY`: Optional proxy URLs for YouTube transcript requests

### Key Technical Details

#### Subtitle Extraction Flow
1. Extract video ID from YouTube URL
2. Reuse cached subtitles from `archive/` when available
3. Try Chinese language subtitles first
4. Fall back to any available non-Chinese subtitle if Chinese unavailable
5. Clean and format subtitle text
6. Automatically translate non-Chinese subtitles to Chinese with the configured model unless `--no-translate` is used

#### Model Analysis Requirements
- **System Prompt**: Must enforce Chinese output for all analysis
- **User Prompt**: Must explicitly request Chinese report generation
- **Response Format**: JSON structure with title, summary, key_points, sections, topics, style
- **Fallback**: Text parsing if JSON response fails

#### File Organization
```
archive/
├── {video_id}_en.txt      # Original English subtitles
├── {video_id}_zh-CN.txt   # Chinese subtitles (if available)
└── {video_id}.md         # Chinese analysis report
```

### Common Issues and Solutions

1. **Subtitle Extraction Failures**
   - The project uses `youtube-transcript-api` because pytube failed with HTTP 400 errors
   - Some videos may not have subtitles available
   - Check network connectivity to YouTube
   - YouTube requests use retry/backoff and can use `YOUTUBE_HTTP_PROXY` / `YOUTUBE_HTTPS_PROXY`

2. **Chinese Output Requirements**
   - All analysis reports must be in Chinese
   - This is enforced through explicit system and user prompts
   - The OpenAI analyzer has fallback parsing for non-JSON responses

3. **LM Studio / OpenAI-Compatible Configuration**
   - Start the LM Studio local server before running end-to-end processing
   - Set `OPENAI_BASE_URL=http://localhost:1234/v1` for local inference
   - Ensure the URL ends with `/v1`
   - Set `OPENAI_API_KEY` to any non-empty value for LM Studio

4. **Windows Encoding Issues**
   - Use UTF-8 encoding for all file operations
   - Console output may have Unicode limitations on Windows
   - File content should be properly encoded regardless of console issues

### Testing and Debugging

- Use `debug_test.py` for comprehensive system diagnostics
- Check `youtube_summarizer.log` for detailed error information
- Test with known working video IDs from the archive directory
