"""
YouTube视频摘要生成器主程序
"""
import argparse
import os
import sys
import logging

from src.extractors.youtube_extractor import YouTubeSubtitleExtractorAlt
from src.utils.file_manager import FileManager
from src.analyzers.openai_analyzer import OpenAIAnalyzer
from src.utils.error_handler import ErrorHandler, YouTubeSummarizerError, ErrorType
from src.correctors import CorrectionContext, CorrectorPipeline

logger = logging.getLogger(__name__)

class YouTubeSummarizer:
    """YouTube视频摘要生成器"""

    def __init__(self, verbose: bool = False, correction_override: str = None):
        self.error_handler = ErrorHandler(verbose)
        self.extractor = YouTubeSubtitleExtractorAlt()
        self.file_manager = FileManager()
        self.analyzer = None
        self.correction_pipeline = None
        self._cli_correction = correction_override
        self.last_video_id = None
        self.last_analysis_result = None
        self.last_markdown_content = None
        self.last_markdown_file = None
        self.last_video_metadata = None

    def initialize(self) -> bool:
        """初始化组件"""
        try:
            # 检查依赖
            if not self.error_handler.check_dependencies():
                return False

            # 检查API密钥
            if not self.error_handler.validate_api_key():
                self.error_handler.handle_error(
                    YouTubeSummarizerError("未找到有效的大模型服务配置", ErrorType.CONFIG_ERROR),
                    "请在.env文件中设置OPENAI_BASE_URL；LM Studio可将OPENAI_API_KEY设为任意非空值"
                )
                return False

            # 初始化分析器
            self.analyzer = OpenAIAnalyzer()

            # 初始化纠错 pipeline
            strategy_names = self._resolve_correction_strategies()
            self.correction_pipeline = CorrectorPipeline.from_config(
                strategy_names,
                analyzer=self.analyzer,
                extractor=self.extractor,
                file_manager=self.file_manager
            )
            self.error_handler.handle_info(f"纠错策略: {', '.join(c.name for c in self.correction_pipeline.correctors) or '无'}")
            return True

        except Exception as e:
            self.error_handler.handle_error(e, "初始化失败")
            return False

    def process_video(self, url: str, translate_to_chinese: bool = True) -> bool:
        """处理YouTube视频"""
        try:
            self.last_video_id = None
            self.last_analysis_result = None
            self.last_markdown_content = None
            self.last_markdown_file = None
            self.last_video_metadata = None
            self.error_handler.handle_info(f"开始处理视频: {url}")

            # 验证URL
            if not self.error_handler.validate_url(url):
                self.error_handler.handle_error(
                    YouTubeSummarizerError("无效的YouTube URL", ErrorType.VIDEO_ERROR),
                    f"URL: {url}"
                )
                return False

            # 提取字幕
            video_id = self.extractor.extract_video_id(url)
            if not video_id:
                self.error_handler.handle_error(
                    YouTubeSummarizerError("无法提取视频ID", ErrorType.VIDEO_ERROR)
                )
                return False
            self.last_video_id = video_id

            video_metadata = self.file_manager.load_video_metadata(video_id)
            if video_metadata:
                self.error_handler.handle_info("使用本地缓存视频信息")
            else:
                self.error_handler.handle_info("正在获取视频标题和简介...")
                video_metadata = self.extractor.fetch_video_metadata(url)

            if video_metadata:
                video_metadata = self.analyzer.translate_video_metadata_to_chinese(video_metadata)
                metadata_file = self.file_manager.save_video_metadata(video_id, video_metadata)
                self.last_video_metadata = video_metadata
                self.error_handler.handle_success(f"视频信息已保存: {metadata_file}")
            else:
                self.error_handler.handle_warning("未能获取视频标题和简介，将仅使用字幕分析")

            subtitles, language, cached_file = self.file_manager.load_cached_subtitles(video_id)
            if subtitles:
                self.error_handler.handle_info(f"使用本地缓存字幕: {cached_file}")
            else:
                video_id, subtitles, language = self.extractor.extract_subtitles(url)

            if not subtitles:
                self.error_handler.handle_error(
                    YouTubeSummarizerError("无法获取字幕", ErrorType.SUBTITLE_ERROR),
                    f"视频ID: {video_id}"
                )
                return False

            self.error_handler.handle_info(f"成功提取{language}字幕")

            # 保存原始字幕文件
            subtitle_file = self.file_manager.save_subtitles(video_id, subtitles, language)
            self.error_handler.handle_success(f"字幕文件已保存: {subtitle_file}")

            # 运行纠错 pipeline
            correction_context = CorrectionContext(
                video_id=video_id,
                video_metadata=video_metadata,
                subtitle_language=language
            )
            subtitles = self.correction_pipeline.run(subtitles, correction_context)

            # 非中文字幕先用模型翻译为中文，再进入分析流程。
            if translate_to_chinese and language and not self._is_chinese_language(language):
                self.error_handler.handle_info(f"检测到{language}字幕，正在使用本地模型翻译为中文...")
                translated_subtitles = self.analyzer.translate_content_to_chinese(
                    subtitles,
                    correction_context.original_lang_subtitles or "",
                    video_metadata
                )
                if translated_subtitles:
                    subtitles = translated_subtitles
                    language = 'zh-CN'
                    translated_file = self.file_manager.save_subtitles(video_id, subtitles, language, metadata=video_metadata)
                    self.error_handler.handle_success(f"中文字幕文件已保存: {translated_file}")
                    self.error_handler.handle_info("字幕翻译完成")
                else:
                    context = self.analyzer.last_error or "未知翻译错误"
                    self.error_handler.handle_warning(f"字幕翻译失败，将使用原文分析。原因: {context}")

            # 分析内容
            self.error_handler.handle_info("正在分析视频内容...")
            analysis_result = self.analyzer.analyze_content(subtitles, video_id, video_metadata=video_metadata)
            if not analysis_result:
                context = self.analyzer.last_error or ""
                self.error_handler.handle_error(
                    YouTubeSummarizerError("内容分析失败", ErrorType.API_ERROR),
                    context
                )
                return False
            self.last_analysis_result = analysis_result

            # 生成Markdown文档
            markdown_content = self.analyzer.generate_markdown_content(analysis_result, video_metadata=video_metadata)
            self.last_markdown_content = markdown_content
            markdown_file = self.file_manager.save_markdown(video_id, markdown_content)
            self.last_markdown_file = markdown_file
            self.error_handler.handle_success(f"分析报告已保存: {markdown_file}")

            # 显示结果摘要
            self._show_summary(analysis_result, markdown_file)

            return True

        except Exception as e:
            self.error_handler.handle_error(e, "处理视频时发生错误")
            return False

    def _is_chinese_language(self, language: str) -> bool:
        """判断字幕语言是否已经是中文。"""
        return language.lower().startswith('zh')

    def _resolve_correction_strategies(self) -> list:
        """合并 .env 默认策略和命令行覆盖"""
        env_strategies = os.getenv('SUBTITLE_CORRECTION_STRATEGIES', 'cross_reference,algorithmic')
        strategies = [s.strip() for s in env_strategies.split(',') if s.strip()]

        if self._cli_correction:
            if self._cli_correction.startswith('+'):
                strategies.append(self._cli_correction[1:].strip())
            else:
                strategies = [s.strip() for s in self._cli_correction.split(',') if s.strip()]

        if 'none' in strategies:
            return []
        return strategies

    def _show_summary(self, analysis_result: dict, markdown_file: str):
        """显示分析结果摘要"""
        print("\n" + "="*50)
        print("分析结果摘要")
        print("="*50)
        print(f"标题: {analysis_result.get('title', '无标题')}")
        print(f"报告文件: {markdown_file}")

        summary = analysis_result.get('summary', '暂无总结')
        if summary:
            print("\n核心观点:")
            print(f"   {summary}")

        key_points = analysis_result.get('key_points', [])
        if key_points:
            print("\n关键信息:")
            for i, point in enumerate(key_points[:3], 1):
                print(f"   {i}. {point}")

        sections = analysis_result.get('sections', [])
        if sections:
            print(f"\n章节数量: {len(sections)}")

        topics = analysis_result.get('topics', [])
        if topics:
            print(f"\n主要话题: {', '.join(topics)}")

        print("\n" + "="*50)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YouTube视频摘要生成器')
    parser.add_argument('url', help='YouTube视频URL')
    parser.add_argument('--translate', '-t', action='store_true',
                       help='兼容旧参数：非中文字幕默认会自动翻译为中文')
    parser.add_argument('--no-translate', action='store_true',
                       help='不自动翻译非中文字幕，直接使用原文分析')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='显示详细输出')
    parser.add_argument('--version', action='version', version='YouTube Summarizer 1.0.0')
    parser.add_argument('--correction', '-c',
                       help='字幕纠错策略（逗号分隔）: cross_reference,algorithmic,model,none；前缀+追加，如+model')

    args = parser.parse_args()

    # 创建摘要生成器
    summarizer = YouTubeSummarizer(verbose=args.verbose, correction_override=args.correction)

    # 初始化
    if not summarizer.initialize():
        sys.exit(1)

    # 处理视频
    success = summarizer.process_video(args.url, translate_to_chinese=not args.no_translate)

    if success:
        print("\n视频处理完成！")
        sys.exit(0)
    else:
        print("\n视频处理失败！")
        sys.exit(1)

if __name__ == "__main__":
    main()
