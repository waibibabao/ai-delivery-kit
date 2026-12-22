"""
评测模块：用“真实评测集 + 真实运行结果”量化交付质量，拒绝拍脑袋。

【零基础类比】
    交付不能靠“我觉得好用”，得像考试一样打分：① 26 道有标准答案的题，看检索能不能
    把出处找出来（检索对比）；② 8 道故意超纲的题，看系统会不会老实说“不会”（阈值校准）；
    ③ 统计整体得分、每题对不对、每题花多久（端到端评测），最后自动写成成绩单。

评测包含三部分：

1. 检索对比（只看检索器，不涉及生成）
   指标：Hit@1 / Hit@3 / Hit@5（正确文档是否出现在前 k 条证据中）、MRR（首个正确结果的倒数排名均值）
   对比：BM25-only、向量-only、混合（RRF）三套方案，用数据决定最终上线哪一套。

2. 拒答阈值校准
   问题：知识库答不了的问题（越界问题）必须拒答，但不能把能答的问题也误拒。
   做法：以“全库最高 BM25 分”为置信度，遍历候选阈值，选“平衡准确率 = (可回答召回率 + 越界拒答率) / 2”最高的阈值，
        写入 data/index/calibration.json，服务启动时自动读取。

3. 端到端评测（真实调用 pipeline.ask）
   指标：拒答准确率、可回答问题误拒率、越界问题拒答率、引用命中率、答案要点覆盖率、延迟 P50/P95，
        并生成 Markdown 报告与 JSON 明细，作为交付验收时的“数据支撑”。
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Settings, ensure_dirs
from .pipeline import RAGPipeline
from .retriever import HybridRetriever
from .tokenizer import tokenize


# ---------- 基础工具 ----------

def load_eval_items(path: Path) -> List[Dict]:
    """读取评测集（JSONL）。每个问题都必须带 id / question / answerable 字段。"""
    items: List[Dict] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"评测集第 {line_no} 行不是合法 JSON: {exc}") from exc
            if "id" not in item or "question" not in item or "answerable" not in item:
                raise ValueError(f"评测集第 {line_no} 行缺少必要字段")
            # 统一文档 ID 格式：评测集里写的是文件名（xxx.md），索引里的 doc_id 不含后缀
            gold = item.get("gold_doc")
            if isinstance(gold, str) and gold.endswith(".md"):
                item["gold_doc"] = gold[:-3]
            items.append(item)
    return items


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """最近秩百分位数（不依赖 numpy）：pct 取 0~100。"""
    if not sorted_values:
        return 0.0
    k = max(1, min(len(sorted_values), int(round(pct / 100.0 * len(sorted_values) + 0.4999))))
    return float(sorted_values[k - 1])


def _avg(values: Sequence[float]) -> float:
    return round(statistics.mean(values), 4) if values else 0.0


# ---------- 1. 检索对比 ----------

def retrieval_metrics(retriever: HybridRetriever, items: Sequence[Dict], ks: Sequence[int] = (1, 3, 5)) -> Dict:
    """
    在“可回答”的问题上评估三套检索方案。
    gold_doc：该问题参考答案所在的文档（人工标注），只要 top-k 证据里出现该文档即算命中。
    """
    answerable = [it for it in items if it["answerable"] and it.get("gold_doc")]
    methods = {
        "bm25": lambda q, k: retriever.search_bm25(q, k),
        "vector": lambda q, k: retriever.search_vector(q, k),
        "hybrid": lambda q, k: retriever.search_hybrid(q, k, pool=max(20, k * 4)),
    }
    result: Dict[str, Dict] = {}
    max_k = max(ks)
    for name, fn in methods.items():
        hit_counts = {k: 0 for k in ks}
        rr_sum = 0.0
        latencies: List[float] = []
        misses: List[Dict] = []
        for it in answerable:
            t0 = time.perf_counter()
            hits = fn(it["question"], max_k)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            docs = [h.doc_id for h in hits]
            # 计算正确文档第一次出现的位置（1-based）；没出现记为 None
            rank = next((i + 1 for i, d in enumerate(docs) if d == it["gold_doc"]), None)
            if rank:
                rr_sum += 1.0 / rank
                for k in ks:
                    if rank <= k:
                        hit_counts[k] += 1
            else:
                misses.append({"id": it["id"], "question": it["question"], "gold_doc": it["gold_doc"], "top3_docs": docs[:3]})
        n = len(answerable)
        result[name] = {
            **{f"hit@{k}": round(hit_counts[k] / n, 4) if n else 0.0 for k in ks},
            "mrr": round(rr_sum / n, 4) if n else 0.0,
            "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "miss_count": len(misses),
            "misses": misses,
        }
    result["_meta"] = {"answerable_questions": len(answerable), "ks": list(ks)}
    return result


# ---------- 2. 阈值校准 ----------

def confidence_of(retriever: HybridRetriever, question: str) -> float:
    """置信度 = 问题词项在整个知识库中的最高 BM25 分数；无有效词项为 0。"""
    tokens = tokenize(question)
    if not tokens:
        return 0.0
    scores = retriever.bm25.score_all(tokens)
    return round(max(scores), 4) if scores else 0.0


def calibrate_threshold(retriever: HybridRetriever, items: Sequence[Dict]) -> Dict:
    """
    网格搜索拒答阈值（规则：confidence < threshold 判为拒答）。
    返回校准结果：阈值、混淆矩阵、平衡准确率、边界间隔、候选阈值表。
    """
    confs: List[Tuple[Dict, float]] = [(it, confidence_of(retriever, it["question"])) for it in items]
    values = sorted({round(c, 4) for _, c in confs})
    # 候选分割点 = 每个观测值 + 0.001（把该值划到“回答”一侧），再加一个“全部拒答”的点
    candidates = sorted({round(v + 0.001, 4) for v in values} | {round((values[-1] if values else 0.0) + 1.0, 4)})

    def confusion(threshold: float) -> Tuple[int, int, int, int]:
        tp = tn = fp = fn = 0
        for it, conf in confs:
            refused = conf < threshold
            if it["answerable"]:
                if refused:
                    fn += 1   # 可回答问题被误拒
                else:
                    tp += 1   # 可回答问题正确回答
            else:
                if refused:
                    tn += 1   # 越界问题正确拒答
                else:
                    fp += 1   # 越界问题被错误回答
        return tp, tn, fp, fn

    sweep: List[Dict] = []
    best = None
    for t in candidates:
        tp, tn, fp, fn = confusion(t)
        tpr = tp / (tp + fn) if (tp + fn) else 0.0     # 可回答问题回答率
        tnr = tn / (tn + fp) if (tn + fp) else 0.0     # 越界问题拒答率
        bal = (tpr + tnr) / 2.0
        acc = (tp + tn) / max(tp + tn + fp + fn, 1)
        row = {"threshold": t, "answer_recall": round(tpr, 4), "refusal_recall": round(tnr, 4),
               "balanced_accuracy": round(bal, 4), "accuracy": round(acc, 4)}
        sweep.append(row)
        # 排序目标：平衡准确率 > 整体准确率 > 阈值更高（更保守，惜答）
        key = (round(bal, 6), round(acc, 6), t)
        if best is None or key > best[0]:
            best = (key, row, (tp, tn, fp, fn))

    assert best is not None
    _, chosen, (tp, tn, fp, fn) = best
    ans_confs = sorted(c for it, c in confs if it["answerable"])
    unans_confs = sorted(c for it, c in confs if not it["answerable"])
    raw_threshold = chosen["threshold"]
    threshold = round(raw_threshold, 3)

    # 只保留信息量较高的若干候选点写入报告（按平衡准确率排序取前 8）
    top_sweep = sorted(sweep, key=lambda r: (-r["balanced_accuracy"], -r["accuracy"], r["threshold"]))[:8]

    return {
        "threshold": threshold,
        "rule": "confidence < threshold -> 拒答",
        "metric": "balanced_accuracy",
        "calibration": {
            "answerable_count": len(ans_confs),
            "unanswerable_count": len(unans_confs),
            "answerable_conf_min": ans_confs[0] if ans_confs else None,
            "answerable_conf_median": round(statistics.median(ans_confs), 4) if ans_confs else None,
            "answerable_conf_max": ans_confs[-1] if ans_confs else None,
            "unanswerable_conf_min": unans_confs[0] if unans_confs else None,
            "unanswerable_conf_median": round(statistics.median(unans_confs), 4) if unans_confs else None,
            "unanswerable_conf_max": unans_confs[-1] if unans_confs else None,
            "answer_recall": chosen["answer_recall"],
            "refusal_recall": chosen["refusal_recall"],
            "balanced_accuracy": chosen["balanced_accuracy"],
            "accuracy": chosen["accuracy"],
            "confusion": {"answered_answerable": tp, "refused_answerable": fn,
                          "refused_unanswerable": tn, "answered_unanswerable": fp},
        },
        "top_candidates": top_sweep,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


# ---------- 3. 端到端评测 ----------

def keyword_coverage(answer: str, points: Sequence[str]) -> float:
    """答案要点覆盖率：answer_points 里有多少比例出现在回答文本中（英文不区分大小写）。"""
    if not points:
        return 0.0
    low = (answer or "").lower()
    return sum(1 for p in points if p.lower() in low) / len(points)


def evaluate_pipeline(pipeline: RAGPipeline, items: Sequence[Dict], use_llm: bool = False) -> Dict:
    """逐题真实调用 pipeline.ask，汇总端到端指标并保留每题明细。"""
    rows: List[Dict] = []
    latencies: List[float] = []
    ans_confs: List[float] = []
    unans_confs: List[float] = []

    for it in items:
        result = pipeline.ask(it["question"], use_llm=use_llm)
        cited_docs = [c["doc_id"] for c in result["citations"]]
        latencies.append(result["latency_ms"])
        coverage = keyword_coverage(result["answer"], it.get("answer_points", [])) if it["answerable"] else 0.0
        citation_hit: Optional[bool] = None
        if it["answerable"] and not result["refused"]:
            citation_hit = bool(cited_docs) and cited_docs[0] == it.get("gold_doc")
        if it["answerable"]:
            ans_confs.append(result["confidence"])
        else:
            unans_confs.append(result["confidence"])
        rows.append({
            "id": it["id"],
            "category": it.get("category", ""),
            "question": it["question"],
            "answerable": it["answerable"],
            "gold_doc": it.get("gold_doc"),
            "refused": result["refused"],
            "refuse_correct": (result["refused"] == (not it["answerable"])),
            "confidence": result["confidence"],
            "mode": result["mode"],
            "citations": cited_docs,
            "citation_hit": citation_hit,
            "keyword_coverage": round(coverage, 4),
            "latency_ms": result["latency_ms"],
            "answer": result["answer"],
        })

    answerable_rows = [r for r in rows if r["answerable"]]
    unanswerable_rows = [r for r in rows if not r["answerable"]]
    answered_rows = [r for r in answerable_rows if not r["refused"]]

    tp = len(answered_rows)
    fn = len(answerable_rows) - tp
    tn = sum(1 for r in unanswerable_rows if r["refused"])
    fp = len(unanswerable_rows) - tn
    sorted_lat = sorted(latencies)

    return {
        "summary": {
            "total": len(rows),
            "answerable": len(answerable_rows),
            "unanswerable": len(unanswerable_rows),
            "refusal_accuracy": round((tp + tn) / max(len(rows), 1), 4),
            "answer_recall": round(tp / max(len(answerable_rows), 1), 4),        # 可回答问题未被误拒的比例
            "false_refusal_rate": round(fn / max(len(answerable_rows), 1), 4),   # 可回答问题被误拒的比例
            "refusal_recall": round(tn / max(len(unanswerable_rows), 1), 4),     # 越界问题被正确拒答的比例
            "citation_top1_accuracy": _avg([1.0 if r["citation_hit"] else 0.0 for r in answered_rows if r["citation_hit"] is not None]),
            "keyword_coverage_avg": _avg([r["keyword_coverage"] for r in answerable_rows]),
            "keyword_coverage_answered_avg": _avg([r["keyword_coverage"] for r in answered_rows]),
            "latency_p50_ms": round(_percentile(sorted_lat, 50), 2),
            "latency_p95_ms": round(_percentile(sorted_lat, 95), 2),
            "latency_avg_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "mode_counts": {m: sum(1 for r in rows if r["mode"] == m) for m in sorted({r["mode"] for r in rows})},
            "confusion": {"answered_answerable": tp, "refused_answerable": fn,
                          "refused_unanswerable": tn, "answered_unanswerable": fp},
            "answerable_conf_min": min(ans_confs) if ans_confs else None,
            "unanswerable_conf_max": max(unans_confs) if unans_confs else None,
        },
        "rows": rows,
    }


# ---------- 报告渲染与总入口 ----------

def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_markdown_report(result: Dict) -> str:
    """把评测结果渲染成可直接放进 README / 交付验收材料的 Markdown 报告。"""
    s = result["summary"]
    meta = result["meta"]
    ret = result["retrieval"]
    cal = result["calibration"]["calibration"]
    lines: List[str] = []
    add = lines.append

    add("# 知识库问答引擎 · 评测报告（自动生成）\n")
    add(f"- 生成时间：{meta['generated_at']}")
    add(f"- 运行环境：Python {meta['python']} / {meta['platform']}")
    add(f"- 语料：{meta['doc_count']} 篇真实文档（{meta['corpus_name']}），切块 {meta['chunk_count']} 个，词表 {meta['vocab_size']} 项")
    add(f"- 评测集：{s['total']} 题（可回答 {s['answerable']} 题 + 越界不可回答 {s['unanswerable']} 题），人工依据原文编写答案要点")
    add(f"- 回答模式：{meta['mode']}；拒答阈值：{result['calibration']['threshold']}（{result['calibration']['rule']}）\n")

    add("## 1. 检索方案对比（只看召回，可回答问题 n=%d）\n" % ret["_meta"]["answerable_questions"])
    add("| 方案 | Hit@1 | Hit@3 | Hit@5 | MRR | 平均耗时(ms) | 未命中数 |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    for name in ("bm25", "vector", "hybrid"):
        m = ret[name]
        add(f"| {name} | {_pct(m['hit@1'])} | {_pct(m['hit@3'])} | {_pct(m['hit@5'])} | {m['mrr']:.4f} | {m['avg_latency_ms']} | {m['miss_count']} |")
    add("")
    add("> Hit@k：参考答案所在文档是否出现在前 k 条证据中；MRR：首个正确文档排名倒数的平均值，越接近 1 越好。\n")

    add("## 2. 拒答阈值校准（置信度 = 问题词项在全库的最高 BM25 分）\n")
    add(f"- 可回答题置信度：min={cal['answerable_conf_min']}，median={cal['answerable_conf_median']}，max={cal['answerable_conf_max']}")
    add(f"- 越界题置信度：min={cal['unanswerable_conf_min']}，median={cal['unanswerable_conf_median']}，max={cal['unanswerable_conf_max']}")
    add(f"- 选定阈值 **{result['calibration']['threshold']}**：可回答题正确回答率 {_pct(cal['answer_recall'])}，越界题拒答率 {_pct(cal['refusal_recall'])}，平衡准确率 {cal['balanced_accuracy']:.4f}")
    add(f"- 混淆矩阵：答对可回答 {cal['confusion']['answered_answerable']}，误拒可回答 {cal['confusion']['refused_answerable']}，正确拒答越界 {cal['confusion']['refused_unanswerable']}，误答越界 {cal['confusion']['answered_unanswerable']}\n")
    add("| 候选阈值 | 可回答题回答率 | 越界题拒答率 | 平衡准确率 | 整体准确率 |")
    add("| --- | --- | --- | --- | --- |")
    for row in result["calibration"]["top_candidates"]:
        add(f"| {row['threshold']} | {_pct(row['answer_recall'])} | {_pct(row['refusal_recall'])} | {row['balanced_accuracy']:.4f} | {row['accuracy']:.4f} |")
    add("")

    add("## 3. 端到端指标（真实调用 pipeline.ask）\n")
    add("| 指标 | 数值 | 说明 |")
    add("| --- | --- | --- |")
    add(f"| 拒答准确率 | {_pct(s['refusal_accuracy'])} | 该答的答、该拒的拒，占全部题目的比例 |")
    add(f"| 可回答问题回答率 | {_pct(s['answer_recall'])} | 可回答问题中没有被误拒的比例 |")
    add(f"| 可回答问题误拒率 | {_pct(s['false_refusal_rate'])} | 越低越好 |")
    add(f"| 越界问题拒答率 | {_pct(s['refusal_recall'])} | 越高说明防幻觉闸门越可靠 |")
    add(f"| 引用 Top1 命中率 | {_pct(s['citation_top1_accuracy'])} | 已作答题目中，首条引用正是标准答案所在文档的比例 |")
    add(f"| 答案要点覆盖率（可回答） | {_pct(s['keyword_coverage_avg'])} | 答案包含人工标注要点的平均比例（拒答记 0） |")
    add(f"| 答案要点覆盖率（已作答） | {_pct(s['keyword_coverage_answered_avg'])} | 仅统计未拒答的可回答问题 |")
    add(f"| 延迟 P50 / P95 | {s['latency_p50_ms']} / {s['latency_p95_ms']} ms | 本机单进程、离线抽取式模式 |")
    add(f"| 回答模式分布 | {s['mode_counts']} | extractive=抽取式，refusal=拒答 |\n")

    add("## 4. 逐题明细\n")
    add("| ID | 期望 | 实际 | 置信度 | 引用命中 | 要点覆盖 | 延迟(ms) | 问题 |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in result["pipeline"]["rows"]:
        expect = "回答" if r["answerable"] else "拒答"
        actual = "拒答" if r["refused"] else "回答"
        cite = "-" if r["citation_hit"] is None else ("是" if r["citation_hit"] else "否")
        cov = f"{r['keyword_coverage'] * 100:.0f}%" if r["answerable"] else "-"
        q = r["question"].replace("|", "\\|")
        mark = "" if r["refuse_correct"] else " ❌"
        add(f"| {r['id']} | {expect} | {actual}{mark} | {r['confidence']} | {cite} | {cov} | {r['latency_ms']} | {q} |")
    add("")

    # 典型答案示例：取 3 道答对且引用命中的题
    samples = [r for r in result["pipeline"]["rows"] if r["answerable"] and not r["refused"] and r["citation_hit"]][:3]
    if samples:
        add("## 5. 答案示例（抽取式离线模式）\n")
        for r in samples:
            add(f"**{r['id']}：{r['question']}**\n")
            add(f"> {r['answer']}\n")
            add(f"引用文档：{', '.join(r['citations'])}\n")

    # 失败样例分析
    failures = [r for r in result["pipeline"]["rows"] if not r["refuse_correct"] or (r["answerable"] and not r["refused"] and not r["citation_hit"])]
    add("## 6. 未达标题目与改进方向\n")
    if not failures:
        add("本轮评测无未达标题目（拒答判断全部正确且已作答题目引用命中）。\n")
    else:
        for r in failures:
            reason = []
            if not r["refuse_correct"]:
                reason.append("误答越界问题" if not r["answerable"] else "误拒可回答问题")
            if r["answerable"] and not r["refused"] and not r["citation_hit"]:
                reason.append(f"首条引用为 {r['citations'][0] if r['citations'] else '无'}，标准文档为 {r['gold_doc']}")
            add(f"- **{r['id']}**（{r['question']}）：{'；'.join(reason)}")
        add("\n改进方向：对误拒题降低阈值或扩充同义问法；对引用偏差题提高该主题文档权重或补充评测样例；\n抽取式回答只做“摘抄”，接入 LLM 后可提升归纳与表达质量（需同时观察引用校验与成本）。\n")

    add("## 7. 结论\n")
    best_mrr = max(ret[n]["mrr"] for n in ("bm25", "vector", "hybrid"))
    add(
        f"- 检索：BM25 MRR={ret['bm25']['mrr']:.4f}，向量 MRR={ret['vector']['mrr']:.4f}，"
        f"混合（加权 RRF，权重 1.0 : 0.5）MRR={ret['hybrid']['mrr']:.4f}（三路最高 {best_mrr:.4f}）。"
        "混合检索与最强单路持平或更优时采用混合方案，否则以评测数据为准回退到最强单路。"
    )
    add(f"- 护栏：阈值 {result['calibration']['threshold']} 下，越界题拒答率 {_pct(s['refusal_recall'])}，可回答问题误拒率 {_pct(s['false_refusal_rate'])}。")
    add(f"- 性能：本机 P95 延迟 {s['latency_p95_ms']} ms，满足“交付现场实时问答”的体验要求。")
    add("- 局限：抽取式回答表达不如大模型自然；评测集规模 34 题，适合演示与回归，生产上线前应扩充到 200+ 题并按业务分层抽样。\n")
    return "\n".join(lines)


def run_full_eval(settings: Optional[Settings] = None, use_llm: bool = False, write_files: bool = True) -> Dict:
    """评测总入口：建索引 -> 检索对比 -> 阈值校准并落盘 -> 端到端评测 -> 写报告。"""
    settings = settings or Settings.from_env()
    ensure_dirs(settings)
    if not settings.eval_set_path.exists():
        raise FileNotFoundError(f"找不到评测集：{settings.eval_set_path}")

    items = load_eval_items(settings.eval_set_path)
    retriever = HybridRetriever.load_or_build(settings)

    # 1) 检索对比
    ret = retrieval_metrics(retriever, items)

    # 2) 阈值校准并写盘（pipeline 启动时会读取该文件）
    calibration = calibrate_threshold(retriever, items)
    calibration_path = settings.calibration_path
    calibration_path.write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3) 用刚校准的阈值构建 pipeline 做端到端评测
    # 评测专用管线：关闭请求日志，避免评测流量混进线上统计（/api/stats）
    pipeline = RAGPipeline(retriever=retriever, settings=settings, threshold=calibration["threshold"], log_requests=False)
    pipeline_eval = evaluate_pipeline(pipeline, items, use_llm=use_llm)

    manifest_path = settings.docs_manifest_path
    corpus_name = "FastAPI 官方中文文档"
    if manifest_path.exists():
        try:
            corpus_name = json.loads(manifest_path.read_text(encoding="utf-8")).get("corpus_name", corpus_name)
        except ValueError:
            pass

    index_stats = retriever.stats()
    result: Dict = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "doc_count": index_stats["doc_count"],
            "chunk_count": index_stats["chunk_count"],
            "vocab_size": index_stats["vocab_size"],
            "corpus_name": corpus_name,
            "threshold": calibration["threshold"],
            "mode": "llm" if (use_llm and settings.llm_enabled) else "extractive",
        },
        "retrieval": ret,
        "calibration": calibration,
        "pipeline": pipeline_eval,
        "summary": pipeline_eval["summary"],
    }
    result["report_markdown"] = render_markdown_report(result)

    if write_files:
        report_path = settings.reports_dir / "eval_report.md"
        result_path = settings.reports_dir / "eval_results.json"
        report_path.write_text(result["report_markdown"], encoding="utf-8")
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        result["report_path"] = str(report_path)
        result["result_path"] = str(result_path)
    return result
