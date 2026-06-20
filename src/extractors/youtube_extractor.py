"""
YouTube视频字幕提取模块 - 使用youtube-transcript-api
"""
import os
import random
import re
import time
import json
from typing import Optional, Tuple, List, Dict, Any
from urllib.parse import parse_qs, urlparse
import requests
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from youtube_transcript_api.proxies import GenericProxyConfig
from youtube_transcript_api._errors import IpBlocked, RequestBlocked, YouTubeRequestFailed
import logging

logger = logging.getLogger(__name__)

class YouTubeSubtitleExtractorAlt:
    """YouTube字幕提取器 - 使用youtube-transcript-api"""

    def __init__(self, max_retries: Optional[int] = None, retry_base_delay: Optional[float] = None):
        load_dotenv()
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

    def get_available_transcripts(self, video_id: str) -> List[str]:
        """获取可用的字幕语言代码列表"""
        try:
            transcript_list = self._with_retry(lambda: self.ytt_api.list(video_id), f"获取字幕列表 {video_id}")
            return [transcript.language_code for transcript in transcript_list]
        except Exception as e:
            logger.error(f"获取字幕列表失败: {e}")
            return []

    def fetch_video_metadata(self, url: str) -> Dict[str, Any]:
        """获取视频标题、作者、简介等元数据。"""
        video_id = self.extract_video_id(url)
        if not video_id:
            return {}

        metadata = {
            'video_id': video_id,
            'url': url,
            'original_title': '',
            'translated_title': '',
            'description': '',
            'translated_description': '',
            'author_name': '',
            'thumbnail_url': '',
        }

        self._merge_oembed_metadata(metadata, url)
        self._merge_watch_page_metadata(metadata, url)
        return {key: value for key, value in metadata.items() if value}

    def _merge_oembed_metadata(self, metadata: Dict[str, Any], url: str) -> None:
        try:
            response = requests.get(
                'https://www.youtube.com/oembed',
                params={'url': url, 'format': 'json'},
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()
            metadata['original_title'] = metadata.get('original_title') or data.get('title', '')
            metadata['author_name'] = metadata.get('author_name') or data.get('author_name', '')
            metadata['thumbnail_url'] = metadata.get('thumbnail_url') or data.get('thumbnail_url', '')
        except Exception as e:
            logger.warning(f"获取YouTube oEmbed元数据失败: {e}")

    def _merge_watch_page_metadata(self, metadata: Dict[str, Any], url: str) -> None:
        try:
            response = self._with_retry(
                lambda: requests.get(
                    url,
                    timeout=15,
                    headers={'User-Agent': 'Mozilla/5.0'}
                ),
                f"获取视频页面元数据 {metadata.get('video_id', '')}"
            )
            response.raise_for_status()
            html = response.text

            metadata['original_title'] = metadata.get('original_title') or self._extract_meta_content(html, 'title')
            metadata['description'] = metadata.get('description') or self._extract_short_description(html)
            metadata['description'] = metadata.get('description') or self._extract_meta_content(html, 'description')
        except Exception as e:
            logger.warning(f"获取YouTube页面元数据失败: {e}")

    def _extract_meta_content(self, html: str, name: str) -> str:
        patterns = [
            rf'<meta\s+name="{re.escape(name)}"\s+content="([^"]*)"',
            rf'<meta\s+property="og:{re.escape(name)}"\s+content="([^"]*)"',
        ]
        for pattern in patterns:
            match = re.search(pattern, html, re.IGNORECASE)
            if match:
                return self._clean_metadata_text(match.group(1))
        return ''

    def _extract_short_description(self, html: str) -> str:
        match = re.search(r'"shortDescription"\s*:\s*"((?:\\.|[^"\\])*)"', html)
        if not match:
            return ''
        try:
            return self._clean_metadata_text(json.loads(f'"{match.group(1)}"'))
        except json.JSONDecodeError:
            return self._clean_metadata_text(match.group(1).replace('\\n', '\n').replace('\\"', '"'))

    def _clean_metadata_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text or '').strip()
        return text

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
        available = self.get_available_transcripts(video_id)

        for lang in preferred_langs:
            if lang in available:
                return lang

        for lang in available:
            if lang.startswith('zh'):
                return lang

        return available[0] if available else None

    def get_original_language(self, video_id: str, selected_lang: str) -> Optional[str]:
        """获取视频原始语言代码（排除已选语言的第一个非自动生成字幕）。

        用于在选中翻译字幕时，同时下载原始语言字幕。
        """
        try:
            transcript_list = self._with_retry(lambda: self.ytt_api.list(video_id), f"获取字幕列表 {video_id}")
            # 优先选非自动生成的、非已选语言的字幕
            for transcript in transcript_list:
                if transcript.language_code != selected_lang and not getattr(transcript, 'is_generated', False):
                    return transcript.language_code
            # 兜底：任意非已选语言
            for transcript in transcript_list:
                if transcript.language_code != selected_lang:
                    return transcript.language_code
            return None
        except Exception as e:
            logger.warning(f"获取原始语言失败: {e}")
            return None

    def _clean_subtitles(self, subtitles: str) -> str:
        """清理字幕格式：过滤音效描述，合并多余空白。"""
        # 过滤音效描述，如 [音乐]、(笑声)、[applause]、♪ 等
        subtitles = re.sub(r'[\[(【].*?[\])】]', '', subtitles)
        subtitles = re.sub(r'♪+', '', subtitles)
        # 合并多余空白
        subtitles = re.sub(r'\s+', ' ', subtitles).strip()
        return subtitles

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
