"""
中英文混合分词器（零第三方依赖）。

【零基础类比】
    中文句子没有空格，计算机不知道哪里是一个“词”。这里不背词典，而是把相邻两个字
    当成一个“词块”（比如“查询参数”-> 查询、询参、参数），就像用两个字的指纹去匹配。
    英文和数字则按空格/符号切开，比如 max_length、201 各算一个词。

为什么不用 jieba？
- jieba 首次加载需要约 1 秒、词典约 20MB，容器镜像和离线交付包都会变大；
- 中文检索任务里，“字符二元组（bigram）”在短查询上的召回效果与词典分词接近；
- 零依赖让整个项目只用标准库 + FastAPI，交付到客户内网时排障成本最低。

规则：
- 英文/数字/下划线连续串 -> 作为一个词，统一小写（如 max_length、http、201）；
- 连续中文串 -> 相邻两字组成一个二元组（“查询参数” -> 查询/询参/参数），单字则保留单字；
- 常见疑问词、虚词的二元组直接丢弃，避免“如何/怎么/可以”污染相关性分数。
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

# 匹配“英文数字串”或“连续中文串”，其余标点空白直接跳过
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+")

# 中文停用二元组：主要是疑问词、代词、功能词，它们几乎出现在每个问题里，
# 对区分文档没有帮助，保留反而会拉高所有文档的分数。
_ZH_STOP_BIGRAMS = {
    "如何", "怎么", "什么", "哪些", "哪个", "多少", "为何", "为什么", "是否", "可以",
    "应该", "需要", "怎样", "我们", "你们", "他们", "这个", "那个", "这些", "那些",
    "一个", "如果", "因为", "所以", "但是", "然后", "还是", "或者", "以及", "并且",
    "进行", "使用", "通过", "关于", "对于", "已经", "能够", "必须", "时候", "的话",
    "里卖", "里边", "里面", "中的", "中有", "的是", "是指", "用来", "用于",
}

# 中文停用单字：出现在单字成词的情况下
_ZH_STOP_SINGLE = set("的了是在和与及或也都就而把被给向从对为以于之其这那")

# 英文停用词：只过滤纯功能词，保留可能出现在 API 里的短词（如 q、id）
_EN_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "at", "by", "for", "with", "and", "or", "not", "it", "this", "that",
    "how", "what", "which", "do", "does", "can", "i", "you", "we",
}


def normalize(text: str) -> str:
    """全角转半角、统一小写，保证“ＡＰＩ”和“api”能被同一套规则处理。"""
    return unicodedata.normalize("NFKC", text).lower()


def tokenize(text: str) -> List[str]:
    """把一段文本切成检索用的词项列表（保留重复，供 BM25 计算词频）。"""
    tokens: List[str] = []
    for match in _TOKEN_RE.finditer(normalize(text or "")):
        piece = match.group(0)
        if piece[0].isascii():
            # 英文/数字串：过滤停用词与单字母（q、p 这类参数名除外，长度 1 也保留）
            if piece not in _EN_STOPWORDS:
                tokens.append(piece)
                # 极简复数归一：“workers” -> 同时补充 “worker”，提升查询与文档的匹配率
                if len(piece) > 3 and piece.endswith("s") and not piece.endswith("ss"):
                    singular = piece[:-1]
                    if singular not in _EN_STOPWORDS and singular != piece:
                        tokens.append(singular)
        else:
            # 连续中文串：切二元组
            if len(piece) == 1:
                if piece not in _ZH_STOP_SINGLE:
                    tokens.append(piece)
            else:
                for i in range(len(piece) - 1):
                    bigram = piece[i : i + 2]
                    if bigram not in _ZH_STOP_BIGRAMS:
                        tokens.append(bigram)
    return tokens


def unique_tokens(text: str) -> List[str]:
    """去重后的词项列表，用于计算查询与句子的覆盖率（顺序稳定）。"""
    return list(dict.fromkeys(tokenize(text)))
