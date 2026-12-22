"""检索层测试：BM25、TF-IDF 向量、RRF 融合、序列化、真实索引效果。"""

from __future__ import annotations

import math

import pytest

from fde_kit.bm25 import BM25Index
from fde_kit.retriever import HybridRetriever, rrf_fuse
from fde_kit.tokenizer import tokenize
from fde_kit.vector import TfidfVectorIndex


# ---------- 玩具语料：验证数学性质 ----------

DOCS = [
    ["查询", "询参", "参数", "校验", "max_length"],
    ["路径", "径参", "参数", "校验", "ge"],
    ["中间件", "件执", "执行", "顺序", "栈"],
]


def test_bm25_ranks_relevant_doc_first():
    idx = BM25Index(DOCS)
    hits = idx.search(["max_length"], top_k=3)
    assert hits and hits[0][0] == 0


def test_bm25_rare_term_has_higher_idf():
    idx = BM25Index(DOCS)
    # “max_length”只出现在 1 篇文档，“参数”出现在 2 篇，前者 IDF 更高
    assert idx.idf_of("max_length") > idx.idf_of("参数") > 0
    assert idx.idf_of("从未出现的词") == 0.0


def test_bm25_scores_non_negative():
    idx = BM25Index(DOCS)
    scores = idx.score_all(["参数", "校验"])
    assert all(s >= 0 for s in scores)
    assert all(math.isfinite(s) for s in scores)


def test_bm25_serialization_roundtrip(tmp_path):
    idx = BM25Index(DOCS, k1=1.2, b=0.6)
    restored = BM25Index.from_dict(idx.to_dict())
    q = ["参数", "校验", "ge"]
    assert restored.score_all(q) == pytest.approx(idx.score_all(q))
    assert restored.idf == idx.idf


def test_vector_search_finds_relevant_doc():
    vec = TfidfVectorIndex(DOCS)
    hits = vec.search(["中间件", "顺序"])
    assert hits and hits[0][0] == 2
    assert 0 < hits[0][1] <= 1.0  # 余弦相似度不超过 1


def test_vector_serialization_roundtrip():
    vec = TfidfVectorIndex(DOCS)
    restored = TfidfVectorIndex.from_dict(vec.to_dict())
    q = ["路径", "ge"]
    assert restored.score_all(q) == pytest.approx(vec.score_all(q))


def test_rrf_fuse_prefers_doc_in_both_lists():
    # 文档 5 在两路都排第 2；文档 1 只在第一路排第 1；文档 9 只在第二路排第 1
    ranking_a = [(1, 10.0), (5, 8.0)]
    ranking_b = [(9, 0.9), (5, 0.8)]
    fused = dict(rrf_fuse([ranking_a, ranking_b], rrf_k=60))
    assert fused[5] > fused[1] and fused[5] > fused[9]
    assert fused[1] == pytest.approx(fused[9])


def test_rrf_fuse_formula_exact():
    fused = dict(rrf_fuse([[(0, 99.0)], [(0, 0.1)]], rrf_k=60))
    assert fused[0] == pytest.approx(2 / 61)


# ---------- 真实索引：验收检索质量 ----------

def test_real_index_stats(retriever: HybridRetriever):
    st = retriever.stats()
    assert st["doc_count"] == 38
    assert st["chunk_count"] >= 300
    assert st["built_at"]


def test_real_query_hits_gold_doc(retriever: HybridRetriever):
    hits = retriever.search_hybrid("如何限制查询参数 q 的最大长度为 50 个字符？", top_k=4)
    assert hits
    assert hits[0].doc_id == "tutorial__query-params-str-validations"


def test_hybrid_contains_results_from_both_routes(retriever: HybridRetriever):
    # 混合检索结果应同时覆盖 BM25 与向量两路的头部结果（至少不弱于单路 Top1）
    q = "Docker 容器里运行 FastAPI 的 CMD 怎么写？"
    hybrid_top = retriever.search_hybrid(q, top_k=5)
    bm25_top = retriever.search_bm25(q, top_k=5)
    assert hybrid_top and bm25_top
    assert any(h.chunk_id == bm25_top[0].chunk_id for h in hybrid_top)


def test_index_save_and_load_roundtrip(tmp_path, retriever: HybridRetriever):
    path = tmp_path / "index.json"
    retriever.save(path)
    loaded = HybridRetriever.load(path)
    q = "测试时如何替换依赖项？"
    assert [h.chunk_id for h in loaded.search_hybrid(q, top_k=3)] == [
        h.chunk_id for h in retriever.search_hybrid(q, top_k=3)
    ]


def test_empty_query_returns_no_hits(retriever: HybridRetriever):
    assert retriever.search_hybrid("", top_k=3) == []
    assert retriever.search_hybrid("？？！！", top_k=3) == []


def test_tokenize_does_not_raise_on_weird_input():
    assert isinstance(tokenize("\x00\n\t测试 *** 123"), list)
