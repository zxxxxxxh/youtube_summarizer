"""
OpenAI兼容大模型内容分析模块
"""
import gc
import os
import re
from difflib import SequenceMatcher
import tempfile
import openai
import logging
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import json
import re

from src.prompts import Prompts

logger = logging.getLogger(__name__)

class OpenAIAnalyzer:
    """OpenAI兼容内容分析器，默认面向LM Studio本地服务。"""

    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv('OPENAI_API_KEY') or os.getenv('LLM_API_KEY') or 'lm-studio'
        self.model = os.getenv('OPENAI_MODEL') or os.getenv('LLM_MODEL', 'qwen3.5-0.8b')
        self.base_url = os.getenv('OPENAI_BASE_URL') or os.getenv('LLM_BASE_URL', 'http://localhost:1234/v1')
        self.max_tokens = int(os.getenv('MAX_TOKENS', '4000'))
        self.temperature = float(os.getenv('TEMPERATURE', '0.2'))
        self.chunk_chars = int(os.getenv('CHUNK_CHARS', '10000'))
        self.translation_chunk_chars = int(os.getenv('TRANSLATION_CHUNK_CHARS', '4000'))
        self.analysis_max_retries = int(os.getenv('ANALYSIS_MAX_RETRIES', '3'))
        self.last_error = None
        self.last_raw_analysis_response = None
        self.last_analysis_attempts = []
        self.last_analysis_result = None
        self.last_markdown_content = None

        if not self.api_key:
            raise ValueError("未找到大模型API密钥，请在.env文件中设置OPENAI_API_KEY；LM Studio可使用任意非空值")

        self.client = None
        if hasattr(openai, 'OpenAI'):
            self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
        else:
            openai.api_key = self.api_key
            openai.api_base = self.base_url

    def analyze_content(self, content: str, video_id: str = None, video_metadata: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """分析字幕内容"""
        try:
            logger.info("开始使用OpenAI兼容模型分析内容")
            self.last_error = None
            self.last_raw_analysis_response = None
            self.last_analysis_attempts = []
            self.last_analysis_result = None

            if len(content) > self.chunk_chars:
                logger.info("字幕内容较长，先进行分块摘要")
                content = self._summarize_long_content(content)
                if not content:
                    return None

            last_result_text = None
            attempts = max(1, self.analysis_max_retries)
            for attempt in range(1, attempts + 1):
                retry_instruction = ""
                if attempt > 1:
                    retry_instruction = "\n上次输出无法解析或不完整，这次必须输出严格JSON且每个字段有实质内容。\n"
                metadata_context = self._format_metadata_context(video_metadata)
                analysis_prompt = Prompts.analysis_user(content, metadata_context, retry_instruction)
                result_text = self._chat(
                    messages=[
                        {"role": "system", "content": Prompts.ANALYSIS_SYSTEM},
                        {"role": "user", "content": analysis_prompt}
                    ],
                    temperature=0.0 if attempt > 1 else self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"}
                )
                last_result_text = result_text
                self.last_raw_analysis_response = result_text
                self.last_analysis_attempts.append({
                    'attempt': attempt,
                    'temperature': 0.0 if attempt > 1 else self.temperature,
                    'raw_response': result_text or '',
                })
                if not result_text:
                    self.last_error = f"第 {attempt}/{attempts} 次分析返回空内容"
                    logger.warning(self.last_error)
                    continue

                if self._looks_like_html(result_text):
                    self.last_error = "API返回了HTML页面，可能是镜像网站拦截、鉴权失败或网关错误"
                    logger.error(self.last_error)
                    return None

                parsed = self._parse_analysis_response(result_text)
                if parsed and self._is_analysis_complete(parsed):
                    logger.info("成功分析内容")
                    self.last_analysis_attempts[-1]['parsed'] = parsed
                    self.last_analysis_attempts[-1]['complete'] = True
                    self.last_analysis_result = parsed
                    return parsed

                self.last_error = f"第 {attempt}/{attempts} 次分析结果不完整或无法解析"
                self.last_analysis_attempts[-1]['parsed'] = parsed
                self.last_analysis_attempts[-1]['complete'] = False
                logger.warning(self.last_error)

            fallback = self._parse_text_response(last_result_text or "")
            if self._is_analysis_complete(fallback):
                logger.info("使用文本兜底结果完成分析")
                self.last_analysis_result = fallback
                return fallback

            self.last_error = "多次分析后仍未得到完整报告，已拒绝保存空报告"
            logger.error(self.last_error)
            return None

        except self._openai_error_classes() as e:
            self.last_error = self._friendly_api_error(e)
            logger.exception(f"大模型API调用失败: {self.last_error}")
            return None
        except Exception as e:
            self.last_error = str(e)
            logger.exception(f"内容分析失败: {e}")
            return None

    def _format_metadata_context(self, video_metadata: Optional[Dict[str, Any]]) -> str:
        if not video_metadata:
            return "未获取到标题或简介。"

        lines = []
        field_labels = {
            'original_title': '原始标题',
            'translated_title': '中文标题',
            'description': '原始简介',
            'translated_description': '中文简介',
            'author_name': '频道/作者',
            'url': '视频链接',
        }
        for field, label in field_labels.items():
            value = self._stringify_value(video_metadata.get(field))
            if value:
                if field in ('description', 'translated_description'):
                    value = self._limit_text(value, 800)
                lines.append(f"{label}: {value}")
        return "\n".join(lines) if lines else "未获取到标题或简介。"

    def _limit_text(self, text: str, max_chars: int) -> str:
        text = self._stringify_value(text)
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rstrip() + "..."

    def _format_video_info_for_translation(self, video_metadata: Optional[Dict[str, Any]]) -> str:
        """从视频元数据中提取标题和简介，供翻译时参考纠正专有名词。"""
        if not video_metadata:
            return ""
        parts = []
        title = self._stringify_value(video_metadata.get('original_title'))
        if title:
            parts.append(f"标题: {title}")
        description = self._stringify_value(video_metadata.get('description'))
        if description:
            parts.append(f"简介: {self._limit_text(description, 500)}")
        return "\n".join(parts)

    def _correct_subtitle_chunks(self, text: str, video_info: str) -> Optional[str]:
        """从视频元数据中提取专有名词，在字幕中模糊匹配并纠正转写错误。

        纯算法实现，不依赖模型推理。一次性收集所有替换位置，避免交叉干扰。
        """
        metadata = getattr(self, '_current_video_metadata', None)
        if not metadata:
            return text
        proper_nouns = self._extract_proper_nouns(metadata)
        if not proper_nouns:
            return text

        # 一次性扫描，收集所有替换（位置, 原文, 替换词）
        replacements = []
        for noun in proper_nouns:
            replacements.extend(self._find_fuzzy_matches(text, noun))

        # 按位置排序，去除重叠
        replacements.sort(key=lambda r: r[0])
        filtered = []
        last_end = -1
        for start, end, original, replacement in replacements:
            if start >= last_end:
                filtered.append((start, end, original, replacement))
                last_end = end

        # 从后往前替换，避免位置偏移
        for start, end, original, replacement in reversed(filtered):
            logger.info(f"字幕纠错: {original} → {replacement}")
            text = text[:start] + replacement + text[end:]

        return text

    def _find_fuzzy_matches(self, text: str, correct_noun: str, threshold: float = 0.65) -> list:
        """查找文本中与 correct_noun 模糊匹配的位置，返回 [(start, end, original, replacement), ...]。"""
        if len(correct_noun) < 3:
            return []

        effective_threshold = threshold
        if len(correct_noun) <= 3:
            effective_threshold = 0.85

        matches = []
        noun_words = correct_noun.split()

        # 1. 多词专有名词匹配
        if len(noun_words) > 1:
            num_words = len(noun_words)
            pattern = r'([A-Za-z][A-Za-z0-9\'\-]*)(\s+([A-Za-z][A-Za-z0-9\'\-]*)){%d}' % (num_words - 1)
            for m in re.finditer(pattern, text):
                phrase = m.group(0)
                if phrase == correct_noun:
                    continue
                compact = phrase.replace(' ', '')
                correct_compact = correct_noun.replace(' ', '')
                if abs(len(compact) - len(correct_compact)) > max(2, len(correct_compact) * 0.4):
                    continue
                ratio = SequenceMatcher(None, compact.lower(), correct_compact.lower()).ratio()
                if ratio >= effective_threshold:
                    matches.append((m.start(), m.end(), phrase, correct_noun))

        # 2. 单词专有名词匹配
        min_len = max(2, len(correct_noun) - max(2, int(len(correct_noun) * 0.3)))
        max_len = len(correct_noun) + max(2, int(len(correct_noun) * 0.3))
        pattern = r'[A-Za-z][A-Za-z0-9\'\-]{%d,%d}' % (min_len - 1, max_len - 1)
        for m in re.finditer(pattern, text):
            word = m.group(0)
            if word == correct_noun:
                continue
            if abs(len(word) - len(correct_noun)) > max(2, len(correct_noun) * 0.4):
                continue
            ratio = SequenceMatcher(None, word.lower(), correct_noun.lower()).ratio()
            if ratio >= effective_threshold:
                matches.append((m.start(), m.end(), word, correct_noun))

        # 3. 单词专有名词的合并两词匹配（如 ChatGPT 匹配 Chachi PT）
        if len(noun_words) == 1 and len(correct_noun) >= 5:
            for m in re.finditer(r'([A-Z][A-Za-z0-9\'\-]*)\s+([A-Z][A-Za-z0-9\'\-]*)', text):
                phrase = m.group(0)
                compact = phrase.replace(' ', '')
                if compact == correct_noun:
                    continue
                if abs(len(compact) - len(correct_noun)) > max(2, len(correct_noun) * 0.4):
                    continue
                ratio = SequenceMatcher(None, compact.lower(), correct_noun.lower()).ratio()
                if ratio >= threshold:
                    matches.append((m.start(), m.end(), phrase, correct_noun))

        return matches

    @staticmethod
    def _extract_proper_nouns(metadata: Dict[str, Any]) -> list[str]:
        """从视频元数据中提取可能的专有名词（标题、简介中出现的品牌/产品/人名）。"""
        candidates = set()
        for field in ('original_title', 'description'):
            text = (metadata.get(field) or '').strip()
            if not text:
                continue
            # 提取连续的拉丁字母数字组合（长度≥2），排除纯数字和常见词
            words = re.findall(r"[A-Za-z][A-Za-z0-9'\-.]+", text)
            for w in words:
                if len(w) < 2 or w.lower() in {
                    'the', 'and', 'for', 'with', 'this', 'that', 'from',
                    'are', 'was', 'has', 'not', 'but', 'all', 'can', 'will',
                    'its', 'our', 'how', 'use', 'new', 'way', 'you', 'your',
                    'about', 'into', 'over', 'also', 'some', 'like', 'just',
                    'than', 'been', 'they', 'have', 'more', 'most', 'only',
                    'very', 'much', 'such', 'each', 'what', 'when', 'where',
                    'who', 'why', 'here', 'there', 'now', 'then', 'them',
                    'these', 'those', 'being', 'both', 'each', 'every',
                    'many', 'make', 'made', 'take', 'get', 'got', 'let',
                    'see', 'say', 'said', 'know', 'think', 'want', 'need',
                    'come', 'going', 'look', 'good', 'well', 'back',
                    'still', 'even', 'down', 'own', 'too', 'any',
                    'after', 'before', 'between', 'through', 'during',
                    'while', 'since', 'because', 'although', 'unless',
                    'https', 'http', 'www', 'com', 'org', 'net',
                }:
                    continue
                candidates.add(w)

        # 过滤：只保留可能在字幕中被转写错误的词（包含大写字母的）
        result = [w for w in candidates if any(c.isupper() for c in w)]
        result.sort(key=len, reverse=True)  # 长词优先匹配
        return result

    @staticmethod
    def _fuzzy_replace(text: str, correct_noun: str, threshold: float = 0.65) -> str:
        """在文本中查找与 correct_noun 模糊匹配的词并替换为正确拼写。

        支持多词专有名词的匹配（如 ChatGPT 匹配 Chachi PT）。
        只替换与正确拼写不完全相同的词（即只纠正错误，不替换已经是正确的）。
        """
        if len(correct_noun) < 3:
            return text

        noun_words = correct_noun.split()
        is_multi_word = len(noun_words) > 1

        # 短词提高阈值避免误匹配
        effective_threshold = threshold
        if len(correct_noun) <= 3:
            effective_threshold = 0.85

        if is_multi_word:
            # 多词专有名词：匹配字幕中相邻的多词组合
            num_words = len(noun_words)
            pattern = r'([A-Za-z][A-Za-z0-9\'\-]*)(\s+([A-Za-z][A-Za-z0-9\'\-]*)){%d}' % (num_words - 1)

            def replace_multi_match(m):
                phrase = m.group(0)
                if phrase == correct_noun:
                    return phrase
                compact = phrase.replace(' ', '')
                correct_compact = correct_noun.replace(' ', '')
                if abs(len(compact) - len(correct_compact)) > max(2, len(correct_compact) * 0.4):
                    return phrase
                ratio = SequenceMatcher(None, compact.lower(), correct_compact.lower()).ratio()
                if ratio >= effective_threshold:
                    logger.info(f"字幕纠错: {phrase} → {correct_noun} (相似度={ratio:.2f})")
                    return correct_noun
                return phrase

            text = re.sub(pattern, replace_multi_match, text)

        # 单词专有名词：直接匹配
        def replace_single_match(m):
            word = m.group(0)
            if word == correct_noun:
                return word
            if abs(len(word) - len(correct_noun)) > max(2, len(correct_noun) * 0.4):
                return word
            ratio = SequenceMatcher(None, word.lower(), correct_noun.lower()).ratio()
            if ratio >= effective_threshold:
                logger.info(f"字幕纠错: {word} → {correct_noun} (相似度={ratio:.2f})")
                return correct_noun
            return word

        min_len = max(2, len(correct_noun) - max(2, int(len(correct_noun) * 0.3)))
        max_len = len(correct_noun) + max(2, int(len(correct_noun) * 0.3))
        pattern = r'[A-Za-z][A-Za-z0-9\'\-]{%d,%d}' % (min_len - 1, max_len - 1)
        text = re.sub(pattern, replace_single_match, text)

        # 对于单词专有名词，额外尝试匹配"相邻两词合并"的情况
        # 例如 ChatGPT 在字幕中被拆成 "Chachi PT"
        # 约束：两个词都必须首字母大写（排除普通词汇组合如 "is cool"）
        if not is_multi_word and len(correct_noun) >= 5:
            def replace_merged_match(m):
                phrase = m.group(0)
                compact = phrase.replace(' ', '')
                if compact == correct_noun:
                    return phrase
                if abs(len(compact) - len(correct_noun)) > max(2, len(correct_noun) * 0.4):
                    return phrase
                ratio = SequenceMatcher(None, compact.lower(), correct_noun.lower()).ratio()
                if ratio >= threshold:
                    logger.info(f"字幕纠错(合并): {phrase} → {correct_noun} (相似度={ratio:.2f})")
                    return correct_noun
                return phrase

            text = re.sub(r'([A-Z][A-Za-z0-9\'\-]*)\s+([A-Z][A-Za-z0-9\'\-]*)', replace_merged_match, text)

        return text

    def _chat(self, messages, temperature: float, max_tokens: int, response_format: Optional[Dict[str, str]] = None) -> Optional[str]:
        if self.client:
            request = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature
            }
            if response_format:
                request["response_format"] = response_format
            try:
                response = self.client.chat.completions.create(**request)
            except TypeError:
                request.pop("response_format", None)
                response = self.client.chat.completions.create(**request)
            except Exception as e:
                if response_format:
                    logger.warning("response_format请求失败，已降级为普通文本请求")
                    request.pop("response_format", None)
                    try:
                        response = self.client.chat.completions.create(**request)
                    except Exception:
                        raise e
                else:
                    raise
            return self._extract_message_content(response)

        request = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        if response_format:
            request["response_format"] = response_format
        try:
            response = openai.ChatCompletion.create(**request)
        except TypeError:
            request.pop("response_format", None)
            response = openai.ChatCompletion.create(**request)
        except Exception as e:
            if response_format:
                logger.warning("response_format请求失败，已降级为普通文本请求")
                request.pop("response_format", None)
                try:
                    response = openai.ChatCompletion.create(**request)
                except Exception:
                    raise e
            else:
                raise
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
        tmp = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.txt', delete=False)
        tmp_path = tmp.name
        try:
            for index, chunk in enumerate(chunks, 1):
                prompt = Prompts.chunk_summary_user(index, len(chunks), chunk)
                summary = self._chat(
                    messages=[
                        {"role": "system", "content": Prompts.CHUNK_SUMMARY_SYSTEM},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    max_tokens=min(self.max_tokens, 1800)
                )
                del prompt
                if not summary:
                    self.last_error = f"第 {index} 段字幕摘要失败"
                    logger.error(self.last_error)
                    return None
                if self._looks_like_html(summary):
                    self.last_error = "API返回了HTML页面，可能是镜像网站拦截、鉴权失败或网关错误"
                    logger.error(self.last_error)
                    return None
                tmp.write(f"第{index}段摘要：\n{summary}\n\n")
                del summary
                if index % 5 == 0:
                    gc.collect()
            tmp.close()
            with open(tmp_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        finally:
            tmp.close()
            os.unlink(tmp_path)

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

    def _parse_analysis_response(self, response_text: str) -> Optional[Dict[str, Any]]:
        try:
            result = json.loads(self._extract_json_text(response_text))
            if not isinstance(result, dict):
                logger.warning("AI返回的JSON顶层不是对象")
                return None
            return self._normalize_result(result)
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError) as e:
            logger.warning(f"AI返回的JSON无法解析: {e}")
            jsonish = self._parse_jsonish_response(response_text)
            if self._has_any_analysis_content(jsonish):
                return jsonish
            parsed = self._parse_text_response(response_text)
            return parsed if self._has_any_analysis_content(parsed) else None

    def _parse_jsonish_response(self, response_text: str) -> Dict[str, Any]:
        """从常见的坏JSON响应中恢复字段。"""
        text = self._extract_json_text(response_text)
        result = {
            'title': self._extract_jsonish_string(text, 'title') or '未提供标题',
            'summary': self._extract_jsonish_string(text, 'summary') or '',
            'key_points': self._extract_jsonish_array(text, 'key_points'),
            'sections': self._extract_jsonish_sections(text),
            'topics': self._extract_jsonish_array(text, 'topics'),
            'style': self._extract_jsonish_string(text, 'style') or ''
        }
        return self._normalize_result(result)

    def _extract_jsonish_string(self, text: str, field: str) -> str:
        match = re.search(rf'"{re.escape(field)}"\s*:\s*"((?:\\.|[^"\\])*)"', text, re.DOTALL)
        if not match:
            return ''
        return self._unescape_jsonish_string(match.group(1))

    def _extract_jsonish_array(self, text: str, field: str) -> list[str]:
        block = self._extract_jsonish_array_block(text, field)
        if not block:
            return []
        items = [
            self._unescape_jsonish_string(match.group(1))
            for match in re.finditer(r'"((?:\\.|[^"\\])*)"', block, re.DOTALL)
        ]
        return [item for item in items if item]

    def _extract_jsonish_sections(self, text: str) -> list[Dict[str, str]]:
        block = self._extract_jsonish_array_block(text, 'sections')
        if not block:
            return []

        sections = []
        pattern = re.compile(
            r'"(?:title|section_title)"\s*:\s*"((?:\\.|[^"\\])*)"\s*,\s*'
            r'"content"\s*:\s*"((?:\\.|[^"\\])*)"',
            re.DOTALL
        )
        for match in pattern.finditer(block):
            title = self._unescape_jsonish_string(match.group(1))
            content = self._unescape_jsonish_string(match.group(2))
            if title and content:
                sections.append({'title': title, 'content': content})
        return sections

    def _extract_jsonish_array_block(self, text: str, field: str) -> str:
        field_match = re.search(rf'"{re.escape(field)}"\s*:\s*\[', text)
        if not field_match:
            return ''

        start = field_match.end()
        depth = 1
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == '\\':
                    escaped = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == '[':
                depth += 1
            elif char == ']':
                depth -= 1
                if depth == 0:
                    return text[start:index]

        next_field = re.search(r'\n\s*"(topics|style)"\s*:', text[start:])
        if next_field:
            return text[start:start + next_field.start()]
        return text[start:]

    def _unescape_jsonish_string(self, value: str) -> str:
        try:
            return json.loads(f'"{value}"').strip()
        except json.JSONDecodeError:
            return value.replace('\\"', '"').replace('\\n', '\n').strip()

    def _normalize_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(result, dict):
            return {
                'title': '视频分析报告',
                'summary': '暂无总结',
                'key_points': [],
                'sections': [],
                'topics': [],
                'style': ''
            }

        normalized = {
            'title': self._stringify_value(result.get('title')) or '视频分析报告',
            'summary': self._stringify_value(result.get('summary')) or '暂无总结',
            'key_points': result.get('key_points') or [],
            'sections': result.get('sections') or [],
            'topics': result.get('topics') or [],
            'style': self._stringify_value(result.get('style')) or ''
        }

        if isinstance(normalized['key_points'], str):
            normalized['key_points'] = [normalized['key_points']]
        if isinstance(normalized['topics'], str):
            normalized['topics'] = [normalized['topics']]
        if isinstance(normalized['sections'], str):
            normalized['sections'] = [{'title': '内容整理', 'content': normalized['sections']}]
        if isinstance(normalized['sections'], dict):
            normalized['sections'] = [normalized['sections']]

        normalized['key_points'] = [self._stringify_value(item) for item in normalized['key_points']]
        normalized['key_points'] = [item for item in normalized['key_points'] if item]
        normalized['topics'] = [self._stringify_value(item) for item in normalized['topics']]
        normalized['topics'] = [item for item in normalized['topics'] if item]
        normalized['sections'] = self._normalize_sections(normalized['sections'])

        return normalized

    def _normalize_sections(self, sections: Any) -> list[Dict[str, str]]:
        normalized_sections = []
        if not isinstance(sections, list):
            return normalized_sections

        for index, section in enumerate(sections, 1):
            if isinstance(section, str):
                title = f"第{index}部分"
                content = section
            elif isinstance(section, dict):
                title = (
                    section.get('title')
                    or section.get('section_title')
                    or section.get('name')
                    or f"第{index}部分"
                )
                content = (
                    section.get('content')
                    or section.get('summary')
                    or section.get('description')
                    or ''
                )
            else:
                title = f"第{index}部分"
                content = section

            title_text = self._stringify_value(title) or f"第{index}部分"
            content_text = self._stringify_value(content)
            if content_text:
                normalized_sections.append({'title': title_text, 'content': content_text})

        return normalized_sections

    def _stringify_value(self, value: Any) -> str:
        if value is None:
            return ''
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            return '；'.join(self._stringify_value(item) for item in value if self._stringify_value(item))
        if isinstance(value, dict):
            parts = []
            for key in ('title', 'section_title', 'summary', 'content', 'description'):
                if key in value:
                    text = self._stringify_value(value.get(key))
                    if text:
                        parts.append(text)
            return '；'.join(parts) if parts else json.dumps(value, ensure_ascii=False)
        return str(value).strip()

    def _has_any_analysis_content(self, result: Dict[str, Any]) -> bool:
        return bool(
            self._stringify_value(result.get('summary'))
            or result.get('key_points')
            or result.get('sections')
            or result.get('topics')
        )

    def _is_analysis_complete(self, result: Optional[Dict[str, Any]]) -> bool:
        if not result:
            return False

        summary = self._stringify_value(result.get('summary'))
        key_points = result.get('key_points') or []
        sections = result.get('sections') or []
        topics = result.get('topics') or []

        if summary in ('', '暂无总结'):
            return False
        if len(summary) < 60:
            return False
        if len(key_points) < 3:
            return False
        if len(sections) < 3:
            return False
        if len(topics) < 3:
            return False
        return True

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
        current_heading = None
        for line in lines:
            line = line.strip()
            if not line:
                continue
            line = line.strip('`').strip()

            heading = re.match(r'^(#{1,4})\s*(.+)$', line)
            if heading:
                current_heading = heading.group(2).strip()
                normalized_heading = current_heading.replace('：', ':')
                if any(word in normalized_heading for word in ('标题', '视频标题')):
                    current_section = 'title'
                elif any(word in normalized_heading for word in ('总结', '核心观点', '摘要')):
                    current_section = 'summary'
                elif any(word in normalized_heading for word in ('关键', '要点', '信息')):
                    current_section = 'key_points'
                elif any(word in normalized_heading for word in ('章节', '内容整理', '分段')):
                    current_section = 'sections'
                elif any(word in normalized_heading for word in ('话题', '主题')):
                    current_section = 'topics'
                elif any(word in normalized_heading for word in ('风格', '特点')):
                    current_section = 'style'
                continue

            # 检测标题
            normalized_line = line.replace('：', ':')
            if normalized_line.startswith('标题:') or normalized_line.startswith('视频标题:') or normalized_line.startswith('"title"'):
                result['title'] = self._parse_value_after_colon(normalized_line)
            # 检测总结
            elif normalized_line.startswith('总结:') or normalized_line.startswith('核心观点:') or normalized_line.startswith('"summary"'):
                result['summary'] = self._parse_value_after_colon(normalized_line)
            # 检测关键点
            elif line.startswith('关键点') or line.startswith('要点') or normalized_line.startswith('"key_points"'):
                current_section = 'key_points'
            # 检测章节
            elif line.startswith('章节') or line.startswith('章节内容') or normalized_line.startswith('"sections"'):
                current_section = 'sections'
            # 检测话题
            elif line.startswith('话题') or line.startswith('主题') or normalized_line.startswith('"topics"'):
                current_section = 'topics'
            # 检测风格
            elif line.startswith('风格') or line.startswith('特点') or normalized_line.startswith('"style"'):
                current_section = 'style'
            elif current_section == 'style':
                result['style'] += line + ' '
            # 处理列表项
            elif re.match(r'^([-*•]|\d+[.)、])\s+', line):
                item = re.sub(r'^([-*•]|\d+[.)、])\s+', '', line).strip()
                if current_section == 'key_points':
                    result['key_points'].append(item)
                elif current_section == 'topics':
                    result['topics'].append(item)
                elif current_section == 'sections':
                    result['sections'].append({'title': item, 'content': ''})
                elif current_section == 'summary':
                    result['summary'] += item + ' '
            # 处理章节内容
            elif current_section == 'sections' and result['sections']:
                result['sections'][-1]['content'] += line + ' '
            elif current_section == 'summary':
                result['summary'] += line + ' '
            elif current_section == 'title' and result['title'] == '未提供标题':
                result['title'] = line

        return self._normalize_result(result)

    def _parse_value_after_colon(self, line: str) -> str:
        if ':' not in line:
            return ''
        value = line.split(':', 1)[1].strip().strip(',').strip()
        return value.strip('"').strip("'")

    def translate_to_chinese(self, text: str, original_text: str = "", video_metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """将文本翻译为中文。"""
        return self.translate_content_to_chinese(text, original_text, video_metadata)

    def translate_content_to_chinese(self, text: str, original_text: str = "", video_metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """用本地/远程OpenAI兼容模型将长文本翻译为中文。

        流程：先分块纠错（参照视频信息+模型知识），再分块翻译。

        Args:
            text: 待翻译的文本（可能是YouTube转写字幕，含转写错误）。
            original_text: 可选的原始语言字幕，用于对照纠正转写错误。
            video_metadata: 可选的视频元数据（标题、简介等），用于辅助纠正专有名词。
        """
        try:
            self.last_error = None
            video_info = self._format_video_info_for_translation(video_metadata)

            # 阶段1：基于视频元数据的算法纠错（不依赖模型）
            self._current_video_metadata = video_metadata
            corrected_text = self._correct_subtitle_chunks(text, video_info)
            self._current_video_metadata = None
            if corrected_text is None:
                logger.warning("字幕纠错阶段失败，将使用原始字幕直接翻译")
                corrected_text = text

            # 阶段2：分块翻译
            chunks = self._split_text(corrected_text, self.translation_chunk_chars)
            original_chunks = self._split_text(original_text, self.translation_chunk_chars) if original_text else []
            tmp = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.txt', delete=False)
            tmp_path = tmp.name
            try:
                for index, chunk in enumerate(chunks, 1):
                    original_chunk = original_chunks[index - 1] if index - 1 < len(original_chunks) else ""
                    prompt = Prompts.translate_subtitle_user(index, len(chunks), chunk, original_chunk)
                    result = self._chat(
                        messages=[
                            {"role": "system", "content": Prompts.TRANSLATE_SUBTITLE_SYSTEM},
                            {"role": "user", "content": prompt}
                        ],
                        max_tokens=self.max_tokens,
                        temperature=0.0
                    )
                    del prompt, original_chunk
                    if not result:
                        self.last_error = f"第 {index} 段字幕翻译失败"
                        logger.error(self.last_error)
                        return None
                    if self._looks_like_html(result):
                        self.last_error = "API返回了HTML页面，可能是镜像网站拦截、鉴权失败或网关错误"
                        logger.error(self.last_error)
                        return None
                    tmp.write(result.strip() + "\n\n")
                    del result
                    if index % 5 == 0:
                        gc.collect()
                tmp.close()
                with open(tmp_path, 'r', encoding='utf-8') as f:
                    return f.read().strip()
            finally:
                tmp.close()
                os.unlink(tmp_path)

        except Exception as e:
            self.last_error = str(e)
            logger.error(f"翻译失败: {e}")
            return None

    def translate_video_metadata_to_chinese(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """翻译视频标题和简介，并保留原文。"""
        translated = dict(metadata or {})

        title = self._stringify_value(translated.get('original_title'))
        translated_title = self._stringify_value(translated.get('translated_title'))
        if title and not self._is_probably_chinese(title) and not self._is_probably_chinese(translated_title):
            title_translation = self._translate_short_text(title, '视频标题')
            if title_translation:
                translated['translated_title'] = title_translation
        elif title and not translated_title:
            translated['translated_title'] = title

        description = self._stringify_value(translated.get('description'))
        translated_description = self._stringify_value(translated.get('translated_description'))
        if description and not self._is_probably_chinese(description) and not self._is_probably_chinese(translated_description):
            description_translation = self._translate_short_text(description[:3000], '视频简介')
            if description_translation:
                translated['translated_description'] = description_translation
        elif description and not translated_description:
            translated['translated_description'] = description

        return translated

    def _translate_short_text(self, text: str, label: str) -> Optional[str]:
        try:
            result = self._chat(
                messages=[
                    {"role": "system", "content": Prompts.TRANSLATE_SHORT_SYSTEM},
                    {"role": "user", "content": Prompts.translate_short_user(label, text)}
                ],
                max_tokens=min(self.max_tokens, 1200),
                temperature=0.0
            )
            if result and not self._looks_like_html(result):
                return result.strip()
            return None
        except Exception as e:
            logger.warning(f"{label}翻译失败: {e}")
            return None

    def _is_probably_chinese(self, text: str) -> bool:
        text = text or ''
        cjk_count = len(re.findall(r'[\u4e00-\u9fff]', text))
        kana_count = len(re.findall(r'[\u3040-\u30ff]', text))
        has_hangul = bool(re.search(r'[\uac00-\ud7af]', text))
        if has_hangul or cjk_count == 0:
            return False
        return kana_count <= max(2, int(cjk_count * 0.05))

    def generate_markdown_content(self, analysis_result: Dict[str, Any], video_metadata: Optional[Dict[str, Any]] = None) -> str:
        """生成Markdown格式的内容"""
        try:
            markdown_content = f"""# {analysis_result.get('title', '视频分析报告')}

{self._build_markdown_metadata_section(video_metadata)}

## 核心观点总结

{analysis_result.get('summary', '暂无总结')}

## 关键信息

"""

            # 添加关键点
            key_points = analysis_result.get('key_points', [])
            if key_points:
                markdown_content += "\n".join([f"- {self._stringify_value(point)}" for point in key_points])
            else:
                markdown_content += "暂无关键信息"

            # 添加章节内容
            sections = analysis_result.get('sections', [])
            if sections:
                markdown_content += "\n\n## 分章节内容\n\n"
                for section in sections:
                    markdown_content += f"### {self._stringify_value(section.get('title')) or '未命名章节'}\n\n"
                    markdown_content += f"{self._stringify_value(section.get('content')) or '暂无内容'}\n\n"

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

            self.last_markdown_content = markdown_content
            return markdown_content

        except Exception as e:
            logger.error(f"生成Markdown内容失败: {e}")
            return f"# 分析报告\n\n生成失败: {e}"

    def _build_markdown_metadata_section(self, video_metadata: Optional[Dict[str, Any]]) -> str:
        if not video_metadata:
            return ""

        lines = ["## 视频信息", ""]
        fields = [
            ('original_title', '原始标题'),
            ('translated_title', '中文标题'),
            ('author_name', '频道/作者'),
            ('url', '视频链接'),
        ]
        for field, label in fields:
            value = self._stringify_value(video_metadata.get(field))
            if value:
                lines.append(f"- **{label}**: {value}")

        description = self._stringify_value(
            video_metadata.get('translated_description') or video_metadata.get('description')
        )
        if description:
            lines.extend(["", f"- **视频简介**: {description}"])

        return "\n".join(lines)
