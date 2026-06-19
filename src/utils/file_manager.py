"""
文件管理模块
"""
import os
import logging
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

    def save_subtitles(self, video_id: str, subtitles: str, language: str) -> str:
        """保存字幕文件"""
        try:
            filename = f"{video_id}_{language}.txt"
            filepath = self.archive_dir / filename

            with filepath.open('w', encoding='utf-8') as f:
                f.write(subtitles)

            logger.info(f"字幕已保存到: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"保存字幕文件失败: {e}")
            raise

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
