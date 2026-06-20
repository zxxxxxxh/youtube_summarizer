import logging
from typing import List, Optional

from src.correctors.base import BaseCorrector, CorrectionContext
from src.correctors.algorithmic import AlgorithmicCorrector

logger = logging.getLogger(__name__)


class CorrectorPipeline:
    """按配置顺序执行多个纠错策略"""

    def __init__(self, correctors: List[BaseCorrector]):
        self.correctors = correctors

    def run(self, text: str, context: CorrectionContext) -> str:
        for corrector in self.correctors:
            if not corrector.is_available(context):
                logger.info(f"纠错策略 {corrector.name} 不可用，跳过")
                continue
            logger.info(f"执行纠错策略: {corrector.name}")
            text = corrector.correct(text, context)
        return text

    @classmethod
    def from_config(cls, strategy_names: List[str],
                    analyzer=None, extractor=None, file_manager=None) -> 'CorrectorPipeline':
        """根据策略名称列表构建 pipeline 实例"""
        correctors = []
        for name in strategy_names:
            if name == 'none':
                continue
            elif name == 'algorithmic':
                correctors.append(AlgorithmicCorrector())
            elif name == 'cross_reference':
                from src.correctors.cross_reference import CrossReferenceCorrector
                correctors.append(CrossReferenceCorrector(extractor, file_manager))
            elif name == 'model':
                from src.correctors.model_corrector import ModelCorrector
                correctors.append(ModelCorrector(analyzer))
            else:
                logger.warning(f"未知纠错策略: {name}，跳过")
        return cls(correctors)
