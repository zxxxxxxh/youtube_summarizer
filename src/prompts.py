"""
提示词统一管理模块

所有 LLM 提示词模板集中定义在此处，便于维护和审查。
"""


class Prompts:
    """LLM 提示词模板集合。"""

    # ---- 分析报告 ----

    ANALYSIS_SYSTEM = (
        "你是视频内容分析师，只输出合法JSON。"
        "规则：1) 全部用中文；2) 不输出Markdown、解释或代码块；3) 不编造信息。"
    )

    @staticmethod
    def analysis_user(content: str, metadata_context: str, retry_instruction: str = "") -> str:
        return (
            "分析以下视频字幕，用中文输出JSON报告：\n"
            f"<metadata>\n{metadata_context}\n</metadata>\n\n"
            f"<subtitles>\n{content}\n</subtitles>\n"
            f"{retry_instruction}"
            "\n输出JSON结构：\n"
            '{"title":"标题","summary":"总结(≥120字)","key_points":["要点1","要点2",...],'
            '"sections":[{"title":"章标题","content":"章内容"},...],'
            '"topics":["话题1",...],"style":"风格分析"}'
        )

    # ---- 长字幕分块摘要 ----

    CHUNK_SUMMARY_SYSTEM = (
        "你是字幕摘要助手，只用中文输出。"
        "保留事实、论点、例子和章节变化。"
    )

    @staticmethod
    def chunk_summary_user(index: int, total: int, chunk: str) -> str:
        return (
            f"用中文总结以下字幕片段（第{index}/{total}段）：\n"
            f"<text>{chunk}</text>"
        )

    # ---- 字幕翻译 ----

    TRANSLATE_SUBTITLE_SYSTEM = (
        "你是字幕翻译助手，将外语字幕翻译为简体中文。"
        "规则：1) 只输出中文译文；2) 保留原文事实、术语、数字和说话顺序；"
        "3) 专有名词（如ChatGPT、Claude、GPT-4o等）必须保持原文写法，不要音译或拆分；"
        "4) 品牌名、产品名、人名等没有通用中文译名的一律保留原文；"
        "5) 不添加解释或标题。"
    )

    @staticmethod
    def translate_subtitle_user(index: int, total: int, chunk: str, original_chunk: str = "") -> str:
        prompt = f"将以下字幕（第{index}/{total}段）翻译为简体中文：\n<text>{chunk}</text>"
        if original_chunk:
            prompt += f"\n\n<original>\n{original_chunk}\n</original>\n请对照原文纠正转写错误后再翻译。"
        return prompt

    # ---- 短文本翻译（标题/简介）----

    TRANSLATE_SHORT_SYSTEM = (
        "你是翻译助手，将任何外语翻译为简体中文。"
        "规则：1) 只输出中文译文；2) 严禁原样回显原文；"
        "3) 专有名词有通用译名则译，没有则保留原文（如AI、Google Play不翻译）；4) 不添加解释。"
    )

    @staticmethod
    def translate_short_user(label: str, text: str) -> str:
        return (
            f"将以下{label}翻译为简体中文：\n"
            f"<text>{text}</text>"
        )

    # ---- 字幕纠错 ----

    CORRECT_SUBTITLE_SYSTEM = """你是一个专业的字幕纠错助手。你的任务是纠正YouTube自动生成字幕中的转写错误。

规则：
1) 专有名词（如ChatGPT、Claude、GPT-4o等）必须保持原文写法，不要音译或拆分；
2) 品牌名、产品名、人名等没有通用中文译名的一律保留原文；
3) 修正明显的语音识别错误（如同音字、拆分词、混淆词）；
4) 保持原文语言和格式不变，只纠正错误，不要翻译；
5) 如果不确定是否为错误，保留原文；
6) 只输出纠正后的字幕文本，不要添加任何解释或注释。"""

    @staticmethod
    def correct_subtitle_user(chunk_index: int, total_chunks: int,
                              subtitle_text: str,
                              video_metadata=None,
                              original_lang_subtitles: str = None,
                              discovered_nouns: list = None) -> str:
        prompt = f"以下是字幕的第 {chunk_index}/{total_chunks} 段，请纠正转写错误：\n\n<subtitle>\n{subtitle_text}\n</subtitle>"

        if video_metadata:
            title = video_metadata.get('original_title', '')
            desc = video_metadata.get('description', '')[:500]
            prompt += f"\n\n<video_info>\n标题: {title}\n简介: {desc}\n</video_info>"

        if discovered_nouns:
            nouns_str = '、'.join(discovered_nouns)
            prompt += f"\n\n<known_nouns>\n已知专有名词: {nouns_str}\n</known_nouns>"

        if original_lang_subtitles:
            prompt += f"\n\n<original>\n{original_lang_subtitles}\n</original>\n请对照原文纠正转写错误。"

        return prompt
