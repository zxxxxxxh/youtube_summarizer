"""
OpenAI兼容大模型内容分析模块
"""
import os
import openai
import logging
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import json
import re

logger = logging.getLogger(__name__)

class OpenAIAnalyzer:
    """OpenAI兼容内容分析器，默认面向LM Studio本地服务。"""

    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv('OPENAI_API_KEY') or os.getenv('LLM_API_KEY') or 'lm-studio'
        self.model = os.getenv('OPENAI_MODEL') or os.getenv('LLM_MODEL', 'qwen3.5-0.8b')
        self.base_url = os.getenv('OPENAI_BASE_URL') or os.getenv('LLM_BASE_URL', 'http://localhost:1234/v1')
        self.max_tokens = int(os.getenv('MAX_TOKENS', '4000'))
        self.temperature = float(os.getenv('TEMPERATURE', '0.7'))
        self.chunk_chars = int(os.getenv('CHUNK_CHARS', '6000'))
        self.translation_chunk_chars = int(os.getenv('TRANSLATION_CHUNK_CHARS', '1200'))
        self.last_error = None

        if not self.api_key:
            raise ValueError("未找到大模型API密钥，请在.env文件中设置OPENAI_API_KEY；LM Studio可使用任意非空值")

        self.client = None
        if hasattr(openai, 'OpenAI'):
            self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
        else:
            openai.api_key = self.api_key
            openai.api_base = self.base_url

    def analyze_content(self, content: str, video_id: str = None) -> Optional[Dict[str, Any]]:
        """分析字幕内容"""
        try:
            logger.info("开始使用OpenAI兼容模型分析内容")
            self.last_error = None

            if len(content) > self.chunk_chars:
                logger.info("字幕内容较长，先进行分块摘要")
                content = self._summarize_long_content(content)
                if not content:
                    return None

            analysis_prompt = self._build_analysis_prompt(content)
            result_text = self._chat(
                messages=[
                    {"role": "system", "content": "你是一个专业的视频内容分析师，擅长从字幕中提取关键信息并生成结构化的中文分析报告。无论原始字幕是什么语言，你都必须用中文撰写所有分析内容。"},
                    {"role": "user", "content": analysis_prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            if not result_text:
                return None

            if self._looks_like_html(result_text):
                self.last_error = "API返回了HTML页面，可能是镜像网站拦截、鉴权失败或网关错误"
                logger.error(self.last_error)
                return None

            # 尝试解析JSON响应
            try:
                result = json.loads(self._extract_json_text(result_text))
                logger.info("成功分析内容")
                return self._normalize_result(result)
            except json.JSONDecodeError:
                # 如果不是JSON格式，使用备用解析方法
                logger.warning("AI返回的不是JSON格式，使用备用解析方法")
                return self._parse_text_response(result_text)

        except self._openai_error_classes() as e:
            self.last_error = self._friendly_api_error(e)
            logger.error(f"大模型API调用失败: {self.last_error}")
            return None
        except Exception as e:
            self.last_error = str(e)
            logger.error(f"内容分析失败: {e}")
            return None

    def _build_analysis_prompt(self, content: str) -> str:
        return f"""
请分析以下YouTube视频字幕内容，并用中文提供详细的分析报告：

字幕内容：
{content}

请注意：
1. 原始字幕可能是任何语言，但你的分析报告必须全部用中文撰写
2. 需要对内容进行理解、总结和分析，必要时先在内部完成翻译
3. 生成结构化的中文报告

请提供以下信息（全部用中文）：
1. 视频标题建议（中文）
2. 核心观点总结（3-5个要点，用中文）
3. 关键信息提取（用中文列出）
4. 分章节内容整理（章节标题和内容都用中文）
5. 主要话题或主题分类（用中文）
6. 视频风格和特点分析（用中文）

请以JSON格式返回结果，所有字段值都必须是中文：
- title: 视频标题（中文）
- summary: 核心观点总结（中文）
- key_points: 关键信息列表（中文列表）
- sections: 分章节内容（包含章节标题和内容，都用中文）
- topics: 主要话题列表（中文列表）
- style: 视频风格分析（中文）
"""

    def _chat(self, messages, temperature: float, max_tokens: int) -> Optional[str]:
        if self.client:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            return self._extract_message_content(response)

        response = openai.ChatCompletion.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )
        return self._extract_message_content(response)

    def _extract_message_content(self, response) -> Optional[str]:
        """兼容不同OpenAI SDK和LM Studio返回对象的消息内容取值。"""
        choice = response.choices[0]
        message = getattr(choice, 'message', None)
        if message is None and isinstance(choice, dict):
            message = choice.get('message')

        content = self._get_message_value(message, 'content')
        if content and content.strip():
            return content.strip()

        logger.warning("模型返回了空content，可能是推理token过长或LM Studio模型仍在reasoning_content中")
        return None

    def _get_message_value(self, message, key: str) -> Optional[str]:
        if message is None:
            return None
        if isinstance(message, dict):
            return message.get(key)
        return getattr(message, key, None)

    def _summarize_long_content(self, content: str) -> Optional[str]:
        chunks = self._split_text(content, self.chunk_chars)
        summaries = []

        for index, chunk in enumerate(chunks, 1):
            prompt = f"""
请用中文总结以下字幕片段，保留事实、论点、例子和明显的章节变化。
这是第 {index}/{len(chunks)} 段。

字幕片段：
{chunk}
"""
            summary = self._chat(
                messages=[
                    {"role": "system", "content": "你是一个严谨的视频字幕摘要助手，只用中文输出。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=min(self.max_tokens, 1800)
            )
            if not summary:
                self.last_error = f"第 {index} 段字幕摘要失败"
                logger.error(self.last_error)
                return None
            if self._looks_like_html(summary):
                self.last_error = "API返回了HTML页面，可能是镜像网站拦截、鉴权失败或网关错误"
                logger.error(self.last_error)
                return None
            summaries.append(f"第{index}段摘要：\n{summary}")

        return "\n\n".join(summaries)

    def _split_text(self, text: str, max_chars: int) -> list[str]:
        if len(text) <= max_chars:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                split_at = max(
                    text.rfind('。', start, end),
                    text.rfind('.', start, end),
                    text.rfind(' ', start, end)
                )
                if split_at > start + max_chars * 0.6:
                    end = split_at + 1
            chunks.append(text[start:end].strip())
            start = end

        return [chunk for chunk in chunks if chunk]

    def _extract_json_text(self, text: str) -> str:
        fenced = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if fenced:
            return fenced.group(1)

        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            return text[start:end + 1]
        return text

    def _normalize_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        normalized = {
            'title': result.get('title') or '视频分析报告',
            'summary': result.get('summary') or '暂无总结',
            'key_points': result.get('key_points') or [],
            'sections': result.get('sections') or [],
            'topics': result.get('topics') or [],
            'style': result.get('style') or ''
        }

        if isinstance(normalized['key_points'], str):
            normalized['key_points'] = [normalized['key_points']]
        if isinstance(normalized['topics'], str):
            normalized['topics'] = [normalized['topics']]
        if isinstance(normalized['sections'], str):
            normalized['sections'] = [{'title': '内容整理', 'content': normalized['sections']}]

        return normalized

    def _looks_like_html(self, text: str) -> bool:
        stripped = text.lstrip().lower()
        return stripped.startswith('<!doctype html') or stripped.startswith('<html') or '<body' in stripped[:500]

    def _openai_error_classes(self):
        error_module = getattr(openai, 'error', None)
        classes = []
        if error_module and hasattr(error_module, 'OpenAIError'):
            classes.append(error_module.OpenAIError)
        if hasattr(openai, 'OpenAIError'):
            classes.append(openai.OpenAIError)
        return tuple(classes) or (Exception,)

    def _friendly_api_error(self, error: Exception) -> str:
        message = str(error)
        if '<html' in message.lower() or '<!doctype html' in message.lower():
            return "API返回了HTML页面，可能是镜像网站拦截、鉴权失败或网关错误"
        return message

    def _parse_text_response(self, response_text: str) -> Dict[str, Any]:
        """解析文本格式的响应"""
        result = {
            'title': '未提供标题',
            'summary': '',
            'key_points': [],
            'sections': [],
            'topics': [],
            'style': ''
        }

        lines = response_text.split('\n')
        current_section = None
        for line in lines:
            line = line.strip()
            if not line:
                continue

            # 检测标题
            if line.startswith('标题:') or line.startswith('视频标题:'):
                result['title'] = line.split(':', 1)[1].strip()
            # 检测总结
            elif line.startswith('总结:') or line.startswith('核心观点:'):
                result['summary'] = line.split(':', 1)[1].strip()
            # 检测关键点
            elif line.startswith('关键点') or line.startswith('要点'):
                current_section = 'key_points'
            # 检测章节
            elif line.startswith('章节') or line.startswith('章节内容'):
                current_section = 'sections'
            # 检测话题
            elif line.startswith('话题') or line.startswith('主题'):
                current_section = 'topics'
            # 检测风格
            elif line.startswith('风格') or line.startswith('特点'):
                current_section = 'style'
            elif current_section == 'style':
                result['style'] += line + ' '
            # 处理列表项
            elif line.startswith('- ') or line.startswith('• ') or line.startswith('* '):
                item = line[2:].strip()
                if current_section == 'key_points':
                    result['key_points'].append(item)
                elif current_section == 'topics':
                    result['topics'].append(item)
                elif current_section == 'sections':
                    result['sections'].append({'title': item, 'content': ''})
            # 处理章节内容
            elif current_section == 'sections' and result['sections']:
                result['sections'][-1]['content'] += line + ' '

        return result

    def translate_to_chinese(self, text: str) -> Optional[str]:
        """将文本翻译为中文。"""
        return self.translate_content_to_chinese(text)

    def translate_content_to_chinese(self, text: str) -> Optional[str]:
        """用本地/远程OpenAI兼容模型将长文本翻译为中文。"""
        try:
            self.last_error = None
            chunks = self._split_text(text, self.translation_chunk_chars)
            translated_chunks = []

            for index, chunk in enumerate(chunks, 1):
                result = self._chat(
                    messages=[
                        {
                            "role": "system",
                            "content": "你是一个专业字幕翻译助手。只输出中文译文，不要添加解释、标题或总结。保留原文事实、术语、数字和说话顺序。"
                        },
                        {
                            "role": "user",
                            "content": f"请将以下第 {index}/{len(chunks)} 段字幕翻译为自然、准确的中文：\n\n{chunk}"
                        }
                    ],
                    max_tokens=self.max_tokens,
                    temperature=0.2
                )
                if not result:
                    self.last_error = f"第 {index} 段字幕翻译失败"
                    logger.error(self.last_error)
                    return None
                if self._looks_like_html(result):
                    self.last_error = "API返回了HTML页面，可能是镜像网站拦截、鉴权失败或网关错误"
                    logger.error(self.last_error)
                    return None
                translated_chunks.append(result.strip())

            return "\n\n".join(translated_chunks)

        except Exception as e:
            self.last_error = str(e)
            logger.error(f"翻译失败: {e}")
            return None

    def generate_markdown_content(self, analysis_result: Dict[str, Any]) -> str:
        """生成Markdown格式的内容"""
        try:
            markdown_content = f"""# {analysis_result.get('title', '视频分析报告')}

## 核心观点总结

{analysis_result.get('summary', '暂无总结')}

## 关键信息

"""

            # 添加关键点
            key_points = analysis_result.get('key_points', [])
            if key_points:
                markdown_content += "\n".join([f"- {point}" for point in key_points])
            else:
                markdown_content += "暂无关键信息"

            # 添加章节内容
            sections = analysis_result.get('sections', [])
            if sections:
                markdown_content += "\n\n## 分章节内容\n\n"
                for section in sections:
                    markdown_content += f"### {section.get('title', '未命名章节')}\n\n"
                    markdown_content += f"{section.get('content', '暂无内容')}\n\n"

            # 添加话题分类
            topics = analysis_result.get('topics', [])
            if topics:
                markdown_content += "\n\n## 主要话题\n\n"
                markdown_content += "、".join(topics) + "\n\n"

            # 添加风格分析
            style = analysis_result.get('style', '')
            if style:
                markdown_content += f"## 视频风格分析\n\n{style}\n\n"

            # 添加生成时间
            from datetime import datetime
            markdown_content += f"\n---\n\n*分析生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*"

            return markdown_content

        except Exception as e:
            logger.error(f"生成Markdown内容失败: {e}")
            return f"# 分析报告\n\n生成失败: {e}"
