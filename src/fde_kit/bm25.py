"""
BM25 稀疏检索（Okapi BM25，手写实现，便于逐行读清实现细节）。

【零基础类比】
    把知识库想成一排书架，BM25 是“按关键词找书”的评分员：
    ① 问题里的词在这张卡片里出现得越多，分越高；② 出现 10 次的加分远小于出现 1 次的 10 倍（避免刷分）；
    ③ 这个词在别的卡片里越少见，越值钱（“参数”满街都是，“max_length”很稀有）；
    ④ 卡片越长越吃亏，防止长卡片靠“蹭词”赢短卡片。

公式（对查询中的每个词项 t 求和）：
    score(D, Q) = Σ_t  IDF(t) * ( f(t,D) * (k1 + 1) ) / ( f(t,D) + k1 * (1 - b + b * |D| / avgdl) )

其中：
    f(t,D)   词项 t 在文档 D 中的词频
    |D|      文档 D 的长度（词项总数）
    avgdl    所有文档的平均长度
    k1       词频饱和参数（默认 1.5）：词频从 1 涨到 2 收益很大，涨到 10 再到 11 收益很小
    b        长度归一化参数（默认 0.75）：长文档更容易命中词项，需要做惩罚
    IDF(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))，df 为包含 t 的文档数
               使用 +1 平滑后的形式，保证 IDF 恒为正，不会因高频词得到负分

为什么用 BM25 而不是纯关键词匹配？
- 词频饱和 + 文档长度归一化，比“命中次数”更合理；
- 对“专有名词、错误码、配置项”这类精确匹配场景非常强（如 max_length、--proxy-headers）。
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple


class BM25Index:
    """可序列化的 BM25 索引。文档以整数下标 0..N-1 表示。"""

    def __init__(
        self,
        tokenized_docs: Sequence[Sequence[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_count: int = len(tokenized_docs)

        # 每篇文档的词频表；doc_len 为文档长度；doc_freq 记录每个词项出现在多少篇文档里
        self.term_freqs: List[Counter] = []
        self.doc_len: List[int] = []
        self.doc_freq: Counter = Counter()

        for tokens in tokenized_docs:
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            self.doc_len.append(len(tokens))
            for term in tf:
                self.doc_freq[term] += 1

        self.avgdl: float = (sum(self.doc_len) / self.doc_count) if self.doc_count else 0.0
        # IDF 只和“文档频率”有关，预先算好放进字典，查询时 O(1) 取用
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))
            for term, df in self.doc_freq.items()
        }

    # ---------- 打分 ----------

    def idf_of(self, term: str) -> float:
        """取词项 IDF；语料中从未出现的词 IDF 记为 0（不产生贡献）。"""
        return self.idf.get(term, 0.0)

    def score(self, query_tokens: Iterable[str], doc_idx: int) -> float:
        """计算单篇文档对查询的 BM25 得分。"""
        if self.doc_count == 0:
            return 0.0
        tf = self.term_freqs[doc_idx]
        dl = self.doc_len[doc_idx]
        denom_base = self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
        score = 0.0
        # 查询词去重：同一个词在查询里重复出现不重复加分（标准 BM25 的短查询做法）
        for term in dict.fromkeys(query_tokens):
            f = tf.get(term, 0)
            if not f:
                continue
            idf = self.idf.get(term, 0.0)
            score += idf * (f * (self.k1 + 1.0)) / (f + denom_base)
        return score

    def score_all(self, query_tokens: Sequence[str]) -> List[float]:
        """对全部文档打分，返回与文档下标对齐的分数列表。"""
        return [self.score(query_tokens, i) for i in range(self.doc_count)]

    def search(self, query_tokens: Sequence[str], top_k: int = 10) -> List[Tuple[int, float]]:
        """返回 (文档下标, 分数) 列表，按分数降序；分数为 0 的文档不返回。"""
        scored = [(i, s) for i, s in enumerate(self.score_all(query_tokens)) if s > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))  # 同分按下标升序，保证结果稳定可复现
        return scored[:top_k]

    # ---------- 序列化 ----------

    def to_dict(self) -> Dict:
        """导出为可 JSON 化的字典（词频表转成 [[词, 次数], ...]）。"""
        return {
            "k1": self.k1,
            "b": self.b,
            "doc_count": self.doc_count,
            "doc_len": self.doc_len,
            "doc_freq": dict(self.doc_freq),
            "term_freqs": [dict(tf) for tf in self.term_freqs],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "BM25Index":
        """从字典恢复索引，不重新分词、不重新统计（加载毫秒级）。"""
        obj = cls.__new__(cls)
        obj.k1 = float(data["k1"])
        obj.b = float(data["b"])
        obj.doc_count = int(data["doc_count"])
        obj.doc_len = list(data["doc_len"])
        obj.doc_freq = Counter(data["doc_freq"])
        obj.term_freqs = [Counter(tf) for tf in data["term_freqs"]]
        obj.avgdl = (sum(obj.doc_len) / obj.doc_count) if obj.doc_count else 0.0
        obj.idf = {
            term: math.log(1.0 + (obj.doc_count - df + 0.5) / (df + 0.5))
            for term, df in obj.doc_freq.items()
        }
        return obj
