"""
文件管理模块
"""
import os
import logging
import json
from typing import Optional
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

class FileManager:
    """文件管理器"""

    def __init__(self, archive_dir: str = "archive"):
        project_root = Path(__file__).resolve().parents[2]
        self.archive_dir = Path(archive_dir)
        if not self.archive_dir.is_absolute():
            self.archive_dir = project_root / self.archive_dir
        self._ensure_archive_dir()

    def _ensure_archive_dir(self):
        """确保archive目录存在"""
        if not self.archive_dir.exists():
            self.archive_dir.mkdir(parents=True)
            logger.info(f"创建目录: {self.archive_dir}")

    def save_subtitles(self, video_id: str, subtitles: str, language: str, metadata: Optional[dict] = None) -> str:
        """保存字幕文件"""
        try:
            filename = f"{video_id}_{language}.txt"
            filepath = self.archive_dir / filename
            content = self._build_subtitle_content(subtitles, metadata)

            with filepath.open('w', encoding='utf-8') as f:
                f.write(content)

            logger.info(f"字幕已保存到: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"保存字幕文件失败: {e}")
            raise

    def _build_subtitle_content(self, subtitles: str, metadata: Optional[dict] = None) -> str:
        """将视频标题信息写在字幕文件开头。"""
        subtitles = subtitles or ''
        if subtitles.lstrip().startswith('视频信息'):
            return subtitles
        if not metadata:
            return subtitles

        lines = []
        original_title = str(metadata.get('original_title') or '').strip()
        translated_title = str(metadata.get('translated_title') or '').strip()
        author_name = str(metadata.get('author_name') or '').strip()

        if original_title or translated_title or author_name:
            lines.append('视频信息')
            if original_title:
                lines.append(f"原始标题: {original_title}")
            if translated_title:
                lines.append(f"中文标题: {translated_title}")
            if author_name:
                lines.append(f"频道/作者: {author_name}")
            lines.extend(['', '字幕内容'])

        return "\n".join(lines + [subtitles]) if lines else subtitles

    def save_video_metadata(self, video_id: str, metadata: dict) -> str:
        """保存视频元数据文件。"""
        try:
            filename = f"{video_id}_metadata.json"
            filepath = self.archive_dir / filename

            with filepath.open('w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)

            logger.info(f"视频元数据已保存到: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"保存视频元数据失败: {e}")
            raise

    def load_video_metadata(self, video_id: str) -> Optional[dict]:
        """读取已缓存的视频元数据。"""
        filepath = self.archive_dir / f"{video_id}_metadata.json"
        if not filepath.exists():
            return None

        try:
            with filepath.open('r', encoding='utf-8') as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except Exception as e:
            logger.error(f"读取视频元数据失败: {e}")
            return None

    def load_cached_subtitles(self, video_id: str, preferred_languages: Optional[list[str]] = None) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """读取已缓存的字幕，返回: (subtitles, language, filepath)。"""
        preferred_languages = preferred_languages or ['zh', 'zh-CN', 'zh-Hans', 'zh-Hant', 'zh-TW', 'en']
        candidates = []

        for filepath in self.archive_dir.glob(f"{video_id}_*.txt"):
            language = filepath.stem[len(video_id) + 1:]
            candidates.append((language, filepath))

        if not candidates:
            return None, None, None

        language_rank = {language: index for index, language in enumerate(preferred_languages)}
        candidates.sort(key=lambda item: language_rank.get(item[0], len(language_rank)))
        language, filepath = candidates[0]
        content = self.read_file(str(filepath))

        if not content:
            return None, None, None
        return content, language, str(filepath)

    def save_markdown(self, video_id: str, content: str) -> str:
        """保存Markdown文件"""
        try:
            filename = f"{video_id}.md"
            filepath = self.archive_dir / filename

            with filepath.open('w', encoding='utf-8') as f:
                f.write(content)

            logger.info(f"Markdown文档已保存到: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"保存Markdown文件失败: {e}")
            raise

    def read_file(self, filepath: str) -> Optional[str]:
        """读取文件内容"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            logger.error(f"文件不存在: {filepath}")
            return None
        except Exception as e:
            logger.error(f"读取文件失败: {e}")
            return None

    def file_exists(self, filepath: str) -> bool:
        """检查文件是否存在"""
        return os.path.exists(filepath)

    def get_file_size(self, filepath: str) -> int:
        """获取文件大小（字节）"""
        try:
            return os.path.getsize(filepath)
        except Exception:
            return 0

    def cleanup_old_files(self, days: int = 30):
        """清理旧文件"""
        try:
            current_time = datetime.now()
            for filepath in self.archive_dir.iterdir():
                if filepath.is_file():
                    file_time = datetime.fromtimestamp(filepath.stat().st_mtime)
                    if (current_time - file_time).days > days:
                        filepath.unlink()
                        logger.info(f"删除旧文件: {filepath}")
        except Exception as e:
            logger.error(f"清理旧文件失败: {e}")
