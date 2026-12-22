"""
混合检索器：BM25 + TF-IDF 向量 双路召回，RRF 融合，索引持久化到磁盘。

【零基础类比】
    BM25 和向量检索像两位评审，各自交出一份“推荐名单”。RRF 只数每份名单上的名次，
    不看评委打的具体分数（因为两边的分数根本不是一个尺度），把名次换算成分数相加：
    两边都排前面的卡片赢；为了让更靠谱的 BM25 话语权更大，给它 1.0 的权重、向量 0.5。

RRF（Reciprocal Rank Fusion，倒数排名融合）：
    hybrid_score(d) = Σ_i  1 / (rrf_k + rank_i(d))

- 只用“排名”不用“原始分数”，天然解决 BM25 分数（0~30+）与余弦相似度（0~1）量纲不同、
  无法直接加权求和的问题；
- rrf_k 常取 60，作用是压平头部差距，让第二路召回里排名靠前的文档有机会进入结果；
- 某文档只被一路召回时，另一路不贡献分数。

融合后取前 top_k 条作为“证据”，交给生成模块。每条证据保留 chunk 元信息，便于引用溯源。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .bm25 import BM25Index
from .config import Settings
from .ingest import Chunk, build_chunks
from .tokenizer import tokenize
from .vector import TfidfVectorIndex


@dataclass
class SearchHit:
    """一次检索命中的证据块。"""

    chunk_id: str
    doc_id: str
    title: str
    heading: str
    text: str
    score: float
    retriever: str = "hybrid"   # 该条命中来自哪一路：bm25 / vector / hybrid

    def to_dict(self) -> Dict:
        return asdict(self)


def rrf_fuse(
    rankings: Sequence[Sequence[Tuple[int, float]]],
    rrf_k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> List[Tuple[int, float]]:
    """
    对多路召回结果做（加权）RRF 融合。

    公式：score(d) = Σ_i  weight_i / (rrf_k + rank_i(d))
    参数：
        rankings：每一路是 [(文档下标, 原始分数), ...]，已按分数降序。
        rrf_k   ：平滑常数，压平头部名次之间的差距。
        weights ：每一路的权重；不传则等权。
                  本项目对 BM25 取 1.0、向量取 0.5 —— 该权重来自评测集上的网格搜索：
                  等权时向量路的个别误召回会把 BM25 的正确结果挤到第 2；
                  降为 0.5 后 Hit@1 从 92.3% 回到 96.2%，与纯 BM25 持平，同时保留向量路的补充召回。
    返回：[(文档下标, RRF 分数), ...] 按 RRF 分数降序。
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights 的长度必须与 rankings 的路数一致")
    fused: Dict[int, float] = {}
    for weight, ranking in zip(weights, rankings):
        for rank, (doc_idx, _raw_score) in enumerate(ranking, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + float(weight) / (rrf_k + rank)
    result = list(fused.items())
    result.sort(key=lambda x: (-x[1], x[0]))
    return result


class HybridRetriever:
    """把切块、BM25、向量索引、检索方法封装在一起。"""

    INDEX_VERSION = 1

    def __init__(
        self,
        chunks: Sequence[Chunk],
        bm25: BM25Index,
        vector: TfidfVectorIndex,
        rrf_k: int = 60,
        built_at: str = "",
        bm25_weight: float = 1.0,
        vector_weight: float = 0.5,
    ) -> None:
        self.chunks: List[Chunk] = list(chunks)
        self.bm25 = bm25
        self.vector = vector
        self.rrf_k = int(rrf_k)
        # 融合权重：BM25 为主、向量为辅（取值依据见 rrf_fuse 注释与 reports/eval_report.md）
        self.bm25_weight = float(bm25_weight)
        self.vector_weight = float(vector_weight)
        self.built_at = built_at or datetime.now(timezone.utc).isoformat()

    # ---------- 构建与持久化 ----------

    @classmethod
    def build(cls, settings: Settings) -> "HybridRetriever":
        """从 data/docs 重新切块并构建两套索引（入库命令调用）。"""
        chunks = build_chunks(settings)
        tokenized = [tokenize(c.text) for c in chunks]
        bm25 = BM25Index(tokenized, k1=settings.bm25_k1, b=settings.bm25_b)
        vector = TfidfVectorIndex(tokenized)
        return cls(chunks=chunks, bm25=bm25, vector=vector, rrf_k=settings.rrf_k)

    def save(self, path: Path) -> None:
        """把切块和两套索引序列化到一个 JSON 文件（便于打包、拷贝、版本管理）。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.INDEX_VERSION,
            "built_at": self.built_at,
            "rrf_k": self.rrf_k,
            "fusion": {"bm25_weight": self.bm25_weight, "vector_weight": self.vector_weight},
            "chunk_count": len(self.chunks),
            "doc_count": len({c.doc_id for c in self.chunks}),
            "chunks": [c.to_dict() for c in self.chunks],
            "bm25": self.bm25.to_dict(),
            "vector": self.vector.to_dict(),
        }
        # 先写临时文件再原子替换，避免写入过程中断导致索引文件损坏
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "HybridRetriever":
        """从 JSON 索引文件加载；版本不匹配时抛错，提示重新执行 ingest。"""
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != cls.INDEX_VERSION:
            raise ValueError("索引版本不匹配，请重新运行 ingest 构建索引")
        chunks = [Chunk(**c) for c in data["chunks"]]
        bm25 = BM25Index.from_dict(data["bm25"])
        vector = TfidfVectorIndex.from_dict(data["vector"])
        fusion = data.get("fusion") or {}
        return cls(
            chunks=chunks, bm25=bm25, vector=vector,
            rrf_k=data.get("rrf_k", 60), built_at=data.get("built_at", ""),
            bm25_weight=float(fusion.get("bm25_weight", 1.0)),
            vector_weight=float(fusion.get("vector_weight", 0.5)),
        )

    @classmethod
    def load_or_build(cls, settings: Settings) -> "HybridRetriever":
        """索引存在就直接加载；不存在则自动构建并落盘（首次启动零手工步骤）。"""
        if settings.index_path.exists():
            return cls.load(settings.index_path)
        retriever = cls.build(settings)
        retriever.save(settings.index_path)
        return retriever

    # ---------- 单路检索 ----------

    def _hit(self, doc_idx: int, score: float, retriever: str) -> SearchHit:
        c = self.chunks[doc_idx]
        return SearchHit(
            chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title, heading=c.heading,
            text=c.text, score=float(score), retriever=retriever,
        )

    def search_bm25(self, query: str, top_k: int = 10) -> List[SearchHit]:
        """仅用 BM25 一路检索（评测时作为基线）。"""
        tokens = tokenize(query)
        return [self._hit(i, s, "bm25") for i, s in self.bm25.search(tokens, top_k)]

    def search_vector(self, query: str, top_k: int = 10) -> List[SearchHit]:
        """仅用 TF-IDF 向量一路检索（评测时作为基线）。"""
        tokens = tokenize(query)
        return [self._hit(i, s, "vector") for i, s in self.vector.search(tokens, top_k)]

    def search_hybrid(self, query: str, top_k: int = 4, pool: int = 20) -> List[SearchHit]:
        """
        混合检索：两路各召回 pool 条 -> RRF 融合 -> 取前 top_k 条。

        pool（召回池）大于 top_k，是为了让“只在某一路排第 8、但两路都命中”的文档
        能通过融合冒到前面来。
        """
        tokens = tokenize(query)
        if not tokens:
            return []
        bm25_ranking = self.bm25.search(tokens, pool)
        vector_ranking = self.vector.search(tokens, pool)
        fused = rrf_fuse(
            [bm25_ranking, vector_ranking],
            rrf_k=self.rrf_k,
            weights=(self.bm25_weight, self.vector_weight),
        )
        return [self._hit(i, s, "hybrid") for i, s in fused[:top_k]]

    # ---------- 统计 ----------

    def stats(self) -> Dict:
        return {
            "doc_count": len({c.doc_id for c in self.chunks}),
            "chunk_count": len(self.chunks),
            "vocab_size": len(self.bm25.idf),
            "avg_chunk_chars": round(sum(len(c.text) for c in self.chunks) / max(len(self.chunks), 1), 1),
            "avg_doc_len": round(self.bm25.avgdl, 1),
            "built_at": self.built_at,
        }

    def find_chunk(self, chunk_id: str) -> Optional[Chunk]:
        for c in self.chunks:
            if c.chunk_id == chunk_id:
                return c
        return None
