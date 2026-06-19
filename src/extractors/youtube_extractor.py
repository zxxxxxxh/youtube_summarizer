"""
YouTube视频字幕提取模块 - 使用youtube-transcript-api
"""
import os
import random
import re
import time
from typing import Optional, Tuple, List
from urllib.parse import parse_qs, urlparse
import requests
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from youtube_transcript_api.proxies import GenericProxyConfig
from youtube_transcript_api._errors import IpBlocked, RequestBlocked, YouTubeRequestFailed
from googletrans import Translator
import logging

logger = logging.getLogger(__name__)

class YouTubeSubtitleExtractorAlt:
    """YouTube字幕提取器 - 使用youtube-transcript-api"""

    def __init__(self, max_retries: Optional[int] = None, retry_base_delay: Optional[float] = None):
        load_dotenv()
        self.translator = Translator()
        self.max_retries = max_retries if max_retries is not None else int(os.getenv('YOUTUBE_MAX_RETRIES', '3'))
        self.retry_base_delay = retry_base_delay if retry_base_delay is not None else float(os.getenv('YOUTUBE_RETRY_BASE_DELAY', '1.5'))
        self.ytt_api = self._create_transcript_api()

    def _create_transcript_api(self) -> YouTubeTranscriptApi:
        http_proxy = os.getenv('YOUTUBE_HTTP_PROXY') or os.getenv('HTTP_PROXY') or os.getenv('http_proxy')
        https_proxy = os.getenv('YOUTUBE_HTTPS_PROXY') or os.getenv('HTTPS_PROXY') or os.getenv('https_proxy')

        if http_proxy or https_proxy:
            logger.info("YouTube字幕请求将使用代理配置")
            return YouTubeTranscriptApi(
                proxy_config=GenericProxyConfig(
                    http_url=http_proxy,
                    https_url=https_proxy
                )
            )

        session = requests.Session()
        session.trust_env = True
        return YouTubeTranscriptApi(http_client=session)

    def extract_video_id(self, url: str) -> Optional[str]:
        """从YouTube URL中提取视频ID"""
        parsed = urlparse(url)
        host = parsed.netloc.lower()

        if host.endswith('youtu.be'):
            candidate = parsed.path.strip('/').split('/')[0]
            return candidate if self._is_video_id(candidate) else None

        if host.endswith('youtube.com') or host.endswith('youtube-nocookie.com'):
            if parsed.path == '/watch':
                candidate = parse_qs(parsed.query).get('v', [None])[0]
                return candidate if self._is_video_id(candidate) else None

            match = re.match(r'^/(embed|shorts|live)/([0-9A-Za-z_-]{11})', parsed.path)
            if match:
                return match.group(2)

        return None

    def _is_video_id(self, value: Optional[str]) -> bool:
        return bool(value and re.fullmatch(r'[0-9A-Za-z_-]{11}', value))

    def get_available_transcripts(self, video_id: str) -> List[Tuple[str, str]]:
        """获取可用的字幕列表"""
        try:
            transcript_list = self._with_retry(lambda: self.ytt_api.list(video_id), f"获取字幕列表 {video_id}")
            transcripts = []

            for transcript in transcript_list:
                lang_code = transcript.language_code
                lang_name = self._get_language_name(lang_code)
                transcripts.append((lang_code, lang_name))

            return transcripts
        except Exception as e:
            logger.error(f"获取字幕列表失败: {e}")
            return []

    def _get_language_name(self, lang_code: str) -> str:
        """获取语言名称"""
        language_names = {
            'zh': '中文',
            'zh-CN': '中文（简体）',
            'zh-TW': '中文（繁体）',
            'en': '英文',
            'ja': '日文',
            'ko': '韩文'
        }
        return language_names.get(lang_code, lang_code)

    def download_transcript(self, video_id: str, lang_code: str) -> Optional[str]:
        """下载指定语言的字幕"""
        try:
            transcript = self._with_retry(
                lambda: self.ytt_api.fetch(video_id, languages=[lang_code]),
                f"下载{lang_code}字幕 {video_id}"
            )

            # 将字幕转换为文本
            text_lines = []
            for item in transcript:
                # FetchedTranscriptSnippet对象需要访问.text属性
                text_lines.append(item.text)

            return ' '.join(text_lines)

        except Exception as e:
            logger.error(f"下载{lang_code}字幕失败: {e}")
            return None

    def _with_retry(self, operation, description: str):
        last_error = None
        attempts = max(1, self.max_retries)

        for attempt in range(1, attempts + 1):
            try:
                return operation()
            except (TranscriptsDisabled, NoTranscriptFound):
                raise
            except (IpBlocked, RequestBlocked, YouTubeRequestFailed) as e:
                last_error = e
                logger.warning(f"{description}失败，可能触发YouTube限流或拦截，第{attempt}/{attempts}次: {e}")
            except Exception as e:
                last_error = e
                logger.warning(f"{description}失败，第{attempt}/{attempts}次: {e}")

            if attempt < attempts:
                jitter = random.uniform(0, 0.5) if self.retry_base_delay > 0 else 0
                delay = self.retry_base_delay * (2 ** (attempt - 1)) + jitter
                logger.info(f"{delay:.1f}秒后重试: {description}")
                if delay > 0:
                    time.sleep(delay)

        raise last_error

    def extract_subtitles(self, url: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        提取YouTube视频字幕
        返回: (video_id, subtitles, language_code)
        """
        try:
            video_id = self.extract_video_id(url)
            if not video_id:
                raise ValueError("无法从URL中提取视频ID")

            logger.info(f"正在处理视频: {video_id}")

            selected_lang = self._select_language(video_id)
            subtitles = self.download_transcript(video_id, selected_lang) if selected_lang else None

            if subtitles:
                # 清理字幕格式
                clean_subtitles = self._clean_subtitles(subtitles)
                logger.info(f"成功提取{selected_lang}字幕")
                return video_id, clean_subtitles, selected_lang
            else:
                logger.warning("无法下载任何语言的字幕")
                return video_id, None, None

        except TranscriptsDisabled:
            logger.error("该视频已禁用字幕")
            return video_id, None, None
        except NoTranscriptFound:
            logger.error("未找到字幕")
            return video_id, None, None
        except Exception as e:
            logger.error(f"提取字幕时发生错误: {e}")
            return None, None, None

    def _select_language(self, video_id: str) -> Optional[str]:
        preferred_langs = ['zh', 'zh-CN', 'zh-Hans', 'zh-Hant', 'zh-TW', 'en']
        available = [lang for lang, _ in self.get_available_transcripts(video_id)]

        for lang in preferred_langs:
            if lang in available:
                return lang

        for lang in available:
            if lang.startswith('zh'):
                return lang

        return available[0] if available else None

    def _clean_subtitles(self, subtitles: str) -> str:
        """清理字幕格式"""
        # 移除多余的空格和换行
        subtitles = re.sub(r'\s+', ' ', subtitles).strip()
        return subtitles

    def translate_text(self, text: str, target_lang: str = 'zh-cn') -> Optional[str]:
        """翻译文本"""
        try:
            chunks = self._split_for_translation(text)
            translated_chunks = []
            for chunk in chunks:
                result = self.translator.translate(chunk, dest=target_lang)
                translated_chunks.append(result.text)
            return ' '.join(translated_chunks)
        except Exception as e:
            logger.error(f"翻译失败: {e}")
            return None

    def _split_for_translation(self, text: str, max_chars: int = 4500) -> List[str]:
        if len(text) <= max_chars:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                split_at = max(text.rfind('.', start, end), text.rfind(' ', start, end))
                if split_at > start + max_chars * 0.6:
                    end = split_at + 1
            chunks.append(text[start:end].strip())
            start = end

        return [chunk for chunk in chunks if chunk]

    def test_extraction(self, url: str) -> bool:
        """测试字幕提取功能"""
        try:
            print(f"测试视频: {url}")
            video_id = self.extract_video_id(url)
            print(f"视频ID: {video_id}")

            if video_id:
                # 测试完整的字幕提取流程
                result_id, subtitles, language = self.extract_subtitles(url)
                print(f"完整提取结果:")
                print(f"  视频ID: {result_id}")
                print(f"  字幕语言: {language}")
                print(f"  字幕长度: {len(subtitles) if subtitles else 0}")

                if subtitles:
                    print(f"  字幕预览: {subtitles[:200]}...")
                    return True
                else:
                    print("  未找到字幕")
                    return False
            else:
                print("无法提取视频ID")
                return False

        except Exception as e:
            print(f"测试失败: {e}")
            import traceback
            traceback.print_exc()
            return False
