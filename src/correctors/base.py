from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field


@dataclass
class CorrectionContext:
    """纠错步骤的上下文信息，在 pipeline 中传递和丰富"""
    video_id: str
    video_metadata: Optional[Dict[str, Any]] = None
    original_lang_subtitles: Optional[str] = None
    subtitle_language: Optional[str] = None
    discovered_nouns: List[str] = field(default_factory=list)


class BaseCorrector(ABC):
    """字幕纠错策略的抽象基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        """策略标识符，用于配置和日志"""
        ...

    @abstractmethod
    def correct(self, text: str, context: CorrectionContext) -> str:
        """
        对字幕文本执行纠错，返回纠正后的文本。
        即使无法纠正也必须返回原文，不得抛出异常阻断 pipeline。
        """
        ...

    def is_available(self, context: CorrectionContext) -> bool:
        """检查当前策略是否可用。不可用时 pipeline 跳过并记录日志。"""
        return True
