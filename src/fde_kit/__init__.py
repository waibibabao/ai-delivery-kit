"""
fde-kit：面向交付场景的轻量 RAG 知识库问答引擎。

模块划分（由底向上）：
    config     全局配置（路径、阈值、LLM 开关均可用环境变量覆盖）
    tokenizer  中英文混合分词（无第三方依赖，中文用字符二元组）
    ingest     Markdown 清洗、按标题分节、长文切块
    bm25       手写 BM25 稀疏检索
    vector     TF-IDF 向量检索（余弦相似度）
    retriever  BM25 + 向量 双路召回，RRF 融合排序，索引持久化
    generator  抽取式生成（离线兜底）与 LLM 提示词构造
    pipeline   问答主流程：检索 → 置信度判定 → 生成 → 引用校验 → 日志
    eval       检索对比、拒答阈值校准、端到端评测与报告生成
    server     FastAPI 服务（/api/ask、/api/feedback、/api/stats 等）
    cli        命令行入口（ingest / ask / eval / serve）
"""

__version__ = "1.0.0"
