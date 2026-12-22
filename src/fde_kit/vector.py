"""
TF-IDF 向量检索（稀疏向量 + 余弦相似度）。

【零基础类比】
    把每张卡片想成一份“词的配方表”：重要的词放得多（TF-IDF 权重大），不重要的词放得少。
    提问也写成一份配方表，两份配方越像（余弦相似度越接近 1），就越相关。
    它和 BM25 的找法不同，所以两路一起找能互相补漏。

说明：这是“轻量向量召回”，不需要下载任何 embedding 模型，也不依赖 GPU：
- 每个词项 t 的权重 = (1 + ln(tf)) * IDF(t)   （词频取对数，避免长文档权重爆炸）
- 每篇文档的向量做 L2 归一化，查询向量同样处理
- 相似度 = 两个稀疏向量的点积（等价于归一化向量的余弦相似度）

它和 BM25 的差异：
- BM25 对词频做饱和、对文档长度做显式惩罚；
- TF-IDF 余弦只看向量方向，长度影响被 L2 归一化吸收，长文档里“顺带提到”的词
  也会贡献一定分数，因此能补回一些 BM25 漏掉的语义相关片段。
两路召回互补，正是混合检索有效的原因。

生产环境可把本类替换为 bge-m3 / text-embedding-3 等稠密向量模型，接口保持不变。
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple


class TfidfVectorIndex:
    """稀疏 TF-IDF 向量索引，文档下标与 BM25 索引一一对应。"""

    def __init__(self, tokenized_docs: Sequence[Sequence[str]]) -> None:
        self.doc_count = len(tokenized_docs)
        # 文档频率
        df: Counter = Counter()
        tfs: List[Counter] = []
        for tokens in tokenized_docs:
            tf = Counter(tokens)
            tfs.append(tf)
            for term in tf:
                df[term] += 1

        # 平滑 IDF：ln((1 + N) / (1 + df)) + 1，保证语料外的新词也有兜底 IDF=1
        self.idf: Dict[str, float] = {
            term: math.log((1.0 + self.doc_count) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }

        # 预先把每篇文档的归一化稀疏向量算好：doc_vectors[i] = {词项: 权重}
        self.doc_vectors: List[Dict[str, float]] = []
        for tf in tfs:
            vec: Dict[str, float] = {}
            for term, freq in tf.items():
                vec[term] = (1.0 + math.log(freq)) * self.idf.get(term, 1.0)
            self.doc_vectors.append(self._l2_normalize(vec))
        self._build_postings()

    def _build_postings(self) -> None:
        """构建倒排表：词项 -> [(文档下标, 权重), ...]，查询时只扫描查询词命中的文档。"""
        postings: Dict[str, List[Tuple[int, float]]] = {}
        for doc_idx, vec in enumerate(self.doc_vectors):
            for term, weight in vec.items():
                postings.setdefault(term, []).append((doc_idx, weight))
        self.postings = postings

    @staticmethod
    def _l2_normalize(vec: Dict[str, float]) -> Dict[str, float]:
        """对稀疏向量做 L2 归一化；零向量原样返回。"""
        norm = math.sqrt(sum(w * w for w in vec.values()))
        if norm == 0.0:
            return {}
        return {t: w / norm for t, w in vec.items()}

    def query_vector(self, query_tokens: Sequence[str]) -> Dict[str, float]:
        """把查询文本转成同样规则的归一化稀疏向量（查询内词频同样计入）。"""
        tf = Counter(query_tokens)
        vec: Dict[str, float] = {}
        for term, freq in tf.items():
            # 查询词若不在语料词表中，IDF 取 1.0（不会命中任何文档向量，点积为 0）
            vec[term] = (1.0 + math.log(freq)) * self.idf.get(term, 1.0)
        return self._l2_normalize(vec)

    def score_all(self, query_tokens: Sequence[str]) -> List[float]:
        """计算查询与每篇文档的余弦相似度。用倒排表加速：只累加“查询词出现过的文档”。"""
        qvec = self.query_vector(query_tokens)
        scores = [0.0] * self.doc_count

        for term, q_weight in qvec.items():
            # 通过倒排表只访问包含该词的文档，避免 O(查询词数 × 全部文档数) 的全量扫描
            for doc_idx, d_weight in self.postings.get(term, ()):
                scores[doc_idx] += q_weight * d_weight
        return scores

    def search(self, query_tokens: Sequence[str], top_k: int = 10) -> List[Tuple[int, float]]:
        """返回 (文档下标, 余弦相似度) 降序列表，0 分不返回。"""
        scored = [(i, s) for i, s in enumerate(self.score_all(query_tokens)) if s > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]

    # ---------- 序列化 ----------

    def to_dict(self) -> Dict:
        return {
            "doc_count": self.doc_count,
            "idf": self.idf,
            "doc_vectors": self.doc_vectors,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "TfidfVectorIndex":
        obj = cls.__new__(cls)
        obj.doc_count = int(data["doc_count"])
        obj.idf = {k: float(v) for k, v in data["idf"].items()}
        obj.doc_vectors = [{k: float(v) for k, v in vec.items()} for vec in data["doc_vectors"]]
        obj._build_postings()
        return obj
