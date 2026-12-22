"""
答案生成模块：提供两条路径，接口一致。

【零基础类比】
    路径 A（抽取式）像“开卷考试划重点”：从原文里挑出最相关的两三句话并标上出处，
    绝不自己编，但不会归纳改写；路径 B（LLM）像“请学霸看完资料后用自己的话总结”，
    表达更自然，但可能乱说，所以必须校验它标的出处是否真实存在，不合格就退回路径 A。

路径 A：抽取式回答（extractive，默认，完全离线）
    思路：把检索到的证据块拆成句子，按“问题词项覆盖度（IDF 加权）/ 句子长度”给句子打分，
    挑选 2~3 句最相关的原文拼成答案，并在句尾标注来源编号 [1][2]。
    优点：零成本、零延迟抖动、不会编造；每条结论都能在原文中找到出处。
    局限：语言不如大模型通顺，只能“摘抄”不能“归纳”。作为演示兜底和 LLM 失败降级非常可靠。

路径 B：LLM 生成（配置了 FDE_LLM_API_KEY 时启用）
    把证据块编号为 [1]..[n] 拼进提示词，强约束“只依据资料回答 + 标注来源 + 不知道就说不知道”，
    temperature=0 保证稳定。生成后会做引用校验（见 pipeline.verify_citations），
    引用了不存在的编号或没有引用，则判定为不可信并自动降级回抽取式。

无论哪条路径，最终都会返回带来源编号的答案和对应的 citations 列表，前端可点击溯源。
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence, Tuple

from .retriever import SearchHit
from .tokenizer import tokenize

# 句末标点切句（保留标点）；换行单独处理
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")
# 纯符号/分隔线之类的无意义行
_NOISE_LINE_RE = re.compile(r"^[\s\-*_=|`#>~·•]+$")

LLM_SYSTEM_PROMPT = (
    "你是一名严谨的企业知识库问答助手。你只能依据用户提供的【资料】回答问题，"
    "不得使用资料之外的知识，也不得猜测。\n"
    "回答要求：\n"
    "1. 使用简体中文，简洁准确，先给结论再给必要说明；\n"
    "2. 每个关键结论后必须标注来源编号，例如 [1] 或 [2]；\n"
    "3. 如果资料不足以回答问题，只回复：知识库中未找到足够依据；\n"
    "4. 不要输出与问题无关的内容，不要复述这些规则。"
)


# ---------- 句子拆分与打分 ----------

def clean_sentence(text: str) -> str:
    """去掉句内的 Markdown 强调符号、行内代码反引号、标题锚点，保留可读文本。"""
    s = re.sub(r"\*\*|__", "", text)
    s = s.replace("`", "")
    s = re.sub(r"\s*\{\s*#[^}]*\}", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    # 去掉表情符号（文档里常用来点缀，如 👀🚀），保留正文
    s = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", s).strip()
    return s


def split_sentences(text: str) -> List[str]:
    """把证据块拆成可读的候选句子；保留代码行（命令示例往往是答案本身）。"""
    sentences: List[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or _NOISE_LINE_RE.match(line):
            continue
        # 以 # 开头的行是 Markdown 标题或代码注释，不是完整的答案句，跳过
        if line.startswith("#"):
            continue
        # 以 ``` 开头的是代码块围栏（如 ```Dockerfile），不是内容
        if line.startswith("```"):
            continue
        # 去掉行首的列表符号与引用符号，保留正文
        line = re.sub(r"^([-*+]|\d+\.)\s+", "", line)
        for piece in _SENT_SPLIT_RE.split(line):
            piece = clean_sentence(piece)
            # 过短的碎片信息量不足；过长的句子（多为表格/代码拼接）不做答案句
            if len(piece) < 8 or len(piece) > 240:
                continue
            if piece.count("|") >= 2:   # Markdown 表格行不适合直接当答案
                continue
            sentences.append(piece)
    return sentences


def _sentence_tokens(sentence: str) -> List[str]:
    return tokenize(sentence)


def rank_sentences(question_tokens: Sequence[str], sentence: str, idf_of) -> Tuple[float, List[str]]:
    """
    给句子打相关性分数：命中的问题词项 IDF 之和 / sqrt(句子长度)。

    分母开方是做长度惩罚：长句天然包含更多词，容易“蹭”到匹配，
    除以 sqrt(长度) 可以避免总是选最长的句子；IDF 加权则让“max_length”这种
    稀有词项的命中比“参数”这种高频词更有分量。
    """
    sent_tokens = _sentence_tokens(sentence)
    if not sent_tokens:
        return 0.0, []
    query_set = set(question_tokens)
    matched = [t for t in set(sent_tokens) if t in query_set]
    if not matched:
        return 0.0, sent_tokens
    weight = sum(max(idf_of(t), 0.05) for t in matched)
    return weight / math.sqrt(len(sent_tokens)), sent_tokens


def extractive_answer(
    question: str,
    hits: Sequence[SearchHit],
    idf_of,
    max_sentences: int = 3,
) -> Tuple[str, List[int]]:
    """
    从 top 证据块中抽取最能回答问题的句子。

    返回：(答案文本, 被引用的证据编号列表[1-based])。
    若找不到任何有词项重叠的句子，返回空字符串，由上层决定兜底。
    """
    q_tokens = tokenize(question)
    if not hits or not q_tokens:
        return "", []

    candidates: List[Tuple[float, int, int, str]] = []  # (得分, 命中序号, 句序, 句子)
    for hit_rank, hit in enumerate(hits[: min(3, len(hits))], start=1):
        # 第一行是入库时拼上的“文档标题 > 小节”上下文前缀，不是正文，不能当答案句抽出来
        body = hit.text.split("\n", 1)[1] if "\n" in hit.text else hit.text
        for sent_idx, sentence in enumerate(split_sentences(body)):
            score, _ = rank_sentences(q_tokens, sentence, idf_of)
            if score > 0:
                candidates.append((score, hit_rank, sent_idx, sentence))

    if not candidates:
        return "", []

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))

    # 贪心挑选，做近似去重（词项 Jaccard > 0.6 视为重复，避免答案车轱辘话）
    selected: List[Tuple[int, int, str, set]] = []
    for score, rank_idx, sent_idx, sentence in candidates:
        toks = set(tokenize(sentence))
        duplicated = False
        for _r, _i, _s, prev_toks in selected:
            union = toks | prev_toks
            if union and len(toks & prev_toks) / len(union) > 0.6:
                duplicated = True
                break
        if duplicated:
            continue
        selected.append((rank_idx, sent_idx, sentence, toks))
        if len(selected) >= max_sentences:
            break

    # 按“证据顺序 -> 原句顺序”重排，读起来更符合原文逻辑
    selected.sort(key=lambda x: (x[0], x[1]))

    parts: List[str] = []
    used: List[int] = []
    for rank_idx, _sent_idx, sentence, _toks in selected:
        # 去掉句尾已有标点后统一加引用标记；若原句以标点结尾，把标记放在标点前更自然
        parts.append(f"{sentence}[{rank_idx}]")
        if rank_idx not in used:
            used.append(rank_idx)

    answer = " ".join(parts)
    return answer, sorted(used)


# ---------- LLM 提示词与引用校验 ----------

def build_llm_messages(question: str, hits: Sequence[SearchHit]) -> List[Dict[str, str]]:
    """构造发给 LLM 的对话消息：证据编号必须与 citations 列表中的编号一致。"""
    context_blocks: List[str] = []
    for idx, hit in enumerate(hits, start=1):
        heading = f" - {hit.heading}" if hit.heading else ""
        context_blocks.append(f"[{idx}] 《{hit.title}》{heading}\n{hit.text}")
    user_content = (
        "【资料】\n" + "\n\n".join(context_blocks) +
        f"\n\n【问题】\n{question}\n\n请依据资料回答，并标注来源编号："
    )
    return [
        {"role": "system", "content": LLM_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


_CITE_RE = re.compile(r"\[(\d{1,2})\]")


def parse_citations(answer: str) -> List[int]:
    """提取答案里出现的引用编号（去重、升序）。"""
    return sorted({int(m) for m in _CITE_RE.findall(answer or "")})


def verify_citations(answer: str, n_hits: int) -> Tuple[bool, List[int]]:
    """
    引用校验（护栏之一）：
    - 至少引用了 1 条来源；
    - 所有编号都在 [1, n_hits] 范围内（防止模型凭空编造 [5] 这类不存在的来源）。
    返回 (是否通过, 引用编号列表)。
    """
    cited = parse_citations(answer)
    if not cited or not answer.strip():
        return False, cited
    if any(c < 1 or c > n_hits for c in cited):
        return False, cited
    return True, cited
