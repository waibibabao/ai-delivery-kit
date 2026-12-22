"""
命令行入口：python run_demo.py <子命令>

子命令：
    ingest              重建索引（清洗文档 -> 切块 -> BM25/向量索引 -> 写 data/index/index.json）
    ask "问题..."        命令行提问（--json 输出完整 JSON；--no-llm 强制离线抽取式）
    eval                运行完整评测（检索对比 + 阈值校准 + 端到端指标 + 生成报告）
    serve               启动 Web 服务与演示页面（默认 http://127.0.0.1:8000）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

from .config import Settings, ensure_dirs
from .eval import run_full_eval
from .pipeline import RAGPipeline
from .retriever import HybridRetriever


def _fix_windows_console() -> None:
    """Windows 终端默认可能是 GBK 编码，强制用 UTF-8 输出，避免中文/符号打印报错。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if getattr(args, "max_chars", None):
        settings.chunk_max_chars = int(args.max_chars)
    ensure_dirs(settings)
    t0 = time.perf_counter()
    retriever = HybridRetriever.build(settings)
    retriever.save(settings.index_path)
    cost = (time.perf_counter() - t0) * 1000.0
    st = retriever.stats()
    print("入库完成：")
    print(f"  文档数        : {st['doc_count']}")
    print(f"  切块数        : {st['chunk_count']}")
    print(f"  词表大小      : {st['vocab_size']}")
    print(f"  平均块长度    : {st['avg_chunk_chars']} 字符")
    print(f"  索引文件      : {settings.index_path}")
    print(f"  耗时          : {cost:.0f} ms")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    pipeline = RAGPipeline.load_or_build(settings)
    try:
        result = pipeline.ask(args.question, top_k=args.top_k, use_llm=(False if args.no_llm else None))
    except ValueError as exc:
        print(f"输入有误：{exc}")
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(f"问题：{result['question']}")
    print(f"回答（{result['mode']}，置信度 {result['confidence']} / 阈值 {result['threshold']}，耗时 {result['latency_ms']} ms）：")
    print(result["answer"])
    if result["citations"]:
        print("\n引用来源：")
        for c in result["citations"]:
            heading = f" > {c['heading']}" if c.get("heading") else ""
            print(f"  [{c['index']}] 《{c['title']}》{heading}  ({c['chunk_id']})")
            if c.get("source_url"):
                print(f"      原文：{c['source_url']}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    result = run_full_eval(settings, use_llm=bool(args.use_llm))
    s = result["summary"]
    ret = result["retrieval"]
    print("检索方案对比（可回答问题）：")
    for name in ("bm25", "vector", "hybrid"):
        m = ret[name]
        print(f"  {name:<7} Hit@1={m['hit@1']:.1%}  Hit@3={m['hit@3']:.1%}  MRR={m['mrr']:.4f}  平均 {m['avg_latency_ms']} ms")
    print(f"\n拒答阈值校准：threshold={result['calibration']['threshold']}")
    print(f"端到端：拒答准确率 {s['refusal_accuracy']:.1%} | 可回答问题误拒率 {s['false_refusal_rate']:.1%} | "
          f"越界题拒答率 {s['refusal_recall']:.1%} | 引用命中率 {s['citation_top1_accuracy']:.1%} | "
          f"要点覆盖 {s['keyword_coverage_avg']:.1%}")
    print(f"延迟：P50 {s['latency_p50_ms']} ms / P95 {s['latency_p95_ms']} ms")
    print(f"\n报告已写入：{result.get('report_path')}")
    print(f"明细已写入：{result.get('result_path')}")
    return 0


def _port_in_use(host: str, port: int) -> bool:
    """探测本机某端口是否已被占用。

    做法：尝试用 TCP 连接过去，连得上就说明已有程序在监听。
    只是为了启动前给一句人话提示（例如“服务已在运行，直接打开页面即可”）。
    """
    import socket

    # 连 127.0.0.1 即可；若服务绑定在 0.0.0.0 上，访问本机回环地址同样能连上
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)  # 半秒内连不上就算没占用，避免启动被卡住
        return sock.connect_ex((probe_host, port)) == 0


def _open_browser_when_ready(base_url: str, timeout_s: float = 20.0) -> None:
    """等服务真正可访问后，再自动打开浏览器。

    为什么不在批处理里直接 start 浏览器：uvicorn 启动需要一两秒加载索引，
    先开浏览器会先看到“无法访问此网站”，体验差。
    这里起一个后台线程，反复请求 /health，返回 200 才打开页面。
    daemon=True 表示主程序退出时该线程自动结束，不会拖住退出。
    """
    import threading
    import time
    import urllib.request
    import webbrowser

    def worker() -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(base_url + "/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        webbrowser.open(base_url + "/")
                        return
            except Exception:
                # 连不上很正常：服务还没起来。等 0.3 秒再试
                time.sleep(0.3)

    threading.Thread(target=worker, name="open-browser", daemon=True).start()


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn  # 延迟导入，ingest/ask/eval 子命令无需加载 ASGI 服务器

    settings = Settings.from_env()
    ensure_dirs(settings)
    base_url = f"http://{args.host}:{args.port}"

    # 端口被占用时直接给出中文提示，而不是抛一长串英文堆栈
    if _port_in_use(args.host, args.port):
        print(f"[错误] 端口 {args.port} 已被占用：很可能演示服务已在运行，或别的程序占用了它。")
        print(f"       ① 先试试直接打开 {base_url}/ ；② 或换端口：run_demo.py serve --port 8001")
        return 1

    # 启动前先把管线加载好（索引不存在会自动构建），避免首个请求等待
    pipeline = RAGPipeline.load_or_build(settings)
    from .server import create_app

    app = create_app(settings=settings, pipeline=pipeline)
    print(f"演示页面：{base_url}/")
    print(f"接口文档：{base_url}/docs")
    print(f"当前模式：{pipeline.mode} | 知识库 {pipeline.retriever.stats()['doc_count']} 篇 / {pipeline.retriever.stats()['chunk_count']} 块 | 拒答阈值 {pipeline.threshold}")
    print("提示：关闭窗口或按 Ctrl+C 即可停止服务。")
    if getattr(args, "open_browser", False):
        _open_browser_when_ready(base_url)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    except OSError as exc:
        # 极端情况：上面探测时端口还空着，真正绑定的一瞬间被别的程序抢走
        print(f"[错误] 服务启动失败（端口 {args.port}）：{exc}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_demo.py", description="FDE 交付助手：知识库智能问答演示")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="重建知识库索引")
    p_ingest.add_argument("--max-chars", type=int, default=None, help="切块最大字符数（默认 520）")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="命令行提问")
    p_ask.add_argument("question", help="要问的问题")
    p_ask.add_argument("--top-k", type=int, default=None, help="返回证据条数")
    p_ask.add_argument("--json", action="store_true", help="输出完整 JSON")
    p_ask.add_argument("--no-llm", action="store_true", help="强制使用离线抽取式回答")
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="运行评测并生成报告")
    p_eval.add_argument("--use-llm", action="store_true", help="用 LLM 模式评测（需配置 API Key）")
    p_eval.set_defaults(func=cmd_eval)

    p_serve = sub.add_parser("serve", help="启动 Web 服务")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    # 加上这个参数后，服务就绪会自动弹浏览器（start_demo.bat 使用）
    p_serve.add_argument("--open-browser", action="store_true", help="服务就绪后自动打开演示页面")
    p_serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _fix_windows_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
