"""
本地诊断脚本：验证依赖、配置、URL解析和核心模块是否可导入。
不会访问YouTube或OpenAI API。
"""
import os

from dotenv import load_dotenv

from src.extractors.youtube_extractor import YouTubeSubtitleExtractorAlt
from src.utils.error_handler import ErrorHandler


def mask_secret(value: str) -> str:
    if not value:
        return "<未设置>"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def main():
    load_dotenv()
    handler = ErrorHandler(verbose=True)
    extractor = YouTubeSubtitleExtractorAlt()

    print("依赖检查:", "通过" if handler.check_dependencies() else "失败")
    print("配置检查:", "通过" if handler.validate_api_key() else "失败")
    print("OPENAI_API_KEY:", mask_secret(os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY", "lm-studio")))
    print("OPENAI_MODEL:", os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL", "qwen3.5-0.8b"))
    print("OPENAI_BASE_URL:", os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL", "http://localhost:1234/v1"))

    sample_url = "https://www.youtube.com/watch?v=AJpK3YTTKZ4"
    print("URL检查:", "通过" if handler.validate_url(sample_url) else "失败")
    print("视频ID解析:", extractor.extract_video_id(sample_url))


if __name__ == "__main__":
    main()
