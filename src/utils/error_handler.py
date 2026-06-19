"""
错误处理模块
"""
import sys
import logging
from enum import Enum
from urllib.parse import urlparse

class ErrorType(Enum):
    """错误类型枚举"""
    NETWORK_ERROR = "网络错误"
    API_ERROR = "API调用错误"
    FILE_ERROR = "文件操作错误"
    VIDEO_ERROR = "视频处理错误"
    SUBTITLE_ERROR = "字幕处理错误"
    CONFIG_ERROR = "配置错误"
    UNKNOWN_ERROR = "未知错误"

class YouTubeSummarizerError(Exception):
    """自定义异常类"""
    def __init__(self, message: str, error_type: ErrorType = ErrorType.UNKNOWN_ERROR):
        super().__init__(message)
        self.error_type = error_type
        self.message = message

class ErrorHandler:
    """错误处理器"""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._setup_logging()

    def _setup_logging(self):
        """设置日志"""
        logging.basicConfig(
            level=logging.DEBUG if self.verbose else logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler('youtube_summarizer.log', encoding='utf-8')
            ]
        )

    def handle_error(self, error: Exception, context: str = "") -> None:
        """处理错误"""
        if isinstance(error, YouTubeSummarizerError):
            error_type = error.error_type
            message = error.message
        else:
            error_type = ErrorType.UNKNOWN_ERROR
            message = str(error)

        # 构造错误信息
        error_info = f"[{error_type.value}] {message}"
        if context:
            error_info = f"{context}: {error_info}"

        # 记录错误
        logging.error(error_info)

        # 输出用户友好的错误信息
        self._print_user_friendly_error(error_type, message, context)

    def _print_user_friendly_error(self, error_type: ErrorType, message: str, context: str = ""):
        """输出用户友好的错误信息"""
        error_messages = {
            ErrorType.NETWORK_ERROR: "网络连接出现问题，请检查网络连接和镜像网站是否可访问",
            ErrorType.API_ERROR: "API调用失败，请检查API密钥、镜像网站URL和网络连接",
            ErrorType.FILE_ERROR: "文件操作失败，请检查文件权限和磁盘空间",
            ErrorType.VIDEO_ERROR: "视频处理失败，请检查视频链接是否有效",
            ErrorType.SUBTITLE_ERROR: "字幕处理失败，该视频可能没有字幕",
            ErrorType.CONFIG_ERROR: "配置错误，请检查API密钥和镜像网站URL",
            ErrorType.UNKNOWN_ERROR: "发生未知错误，请查看日志获取详细信息"
        }

        print(f"\n错误: {error_messages.get(error_type, '发生错误')}")
        if context:
            print(f"   上下文: {context}")
        if self.verbose:
            print(f"   详细信息: {message}")
        print("   请查看日志文件 youtube_summarizer.log 获取更多信息\n")

    def handle_success(self, message: str) -> None:
        """处理成功消息"""
        logging.info(message)
        print(f"成功: {message}")

    def handle_info(self, message: str) -> None:
        """处理信息消息"""
        logging.info(message)
        print(f"信息: {message}")

    def handle_warning(self, message: str) -> None:
        """处理警告消息"""
        logging.warning(message)
        print(f"警告: {message}")

    def validate_url(self, url: str) -> bool:
        """验证YouTube URL格式"""
        import re
        youtube_patterns = [
            r'^https?:\/\/(www\.)?youtube\.com\/watch\?v=[0-9A-Za-z_-]{11}',
            r'^https?:\/\/(www\.)?youtube\.com\/embed\/[0-9A-Za-z_-]{11}',
            r'^https?:\/\/(www\.)?youtube\.com\/shorts\/[0-9A-Za-z_-]{11}',
            r'^https?:\/\/(www\.)?youtube\.com\/live\/[0-9A-Za-z_-]{11}',
            r'^https?:\/\/youtu\.be\/[0-9A-Za-z_-]{11}'
        ]

        for pattern in youtube_patterns:
            if re.match(pattern, url):
                return True
        return False

    def validate_api_key(self) -> bool:
        """验证API密钥"""
        import os
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.getenv('OPENAI_API_KEY') or os.getenv('LLM_API_KEY') or 'lm-studio'
        base_url = os.getenv('OPENAI_BASE_URL') or os.getenv('LLM_BASE_URL', 'http://localhost:1234/v1')

        # LM Studio的OpenAI兼容服务不校验真实密钥，但SDK仍需要非空值。
        is_valid_key = bool(api_key and api_key.strip())
        # 验证基础URL
        parsed = urlparse(base_url)
        is_valid_url = parsed.scheme in ('http', 'https') and bool(parsed.netloc)

        if not is_valid_key:
            print("大模型API密钥为空；LM Studio可设置为任意非空值，例如 lm-studio")
        if not is_valid_url:
            print("基础URL无效，请检查.env文件中的OPENAI_BASE_URL或LLM_BASE_URL")

        return is_valid_key and is_valid_url

    def check_dependencies(self) -> bool:
        """检查依赖包"""
        required_packages = [
            'youtube_transcript_api', 'openai', 'googletrans', 'dotenv'
        ]

        missing_packages = []
        for package in required_packages:
            try:
                __import__(package)
            except ImportError:
                missing_packages.append(package)

        if missing_packages:
            print(f"缺少以下依赖包: {', '.join(missing_packages)}")
            print("   请运行: uv sync")
            return False

        return True
