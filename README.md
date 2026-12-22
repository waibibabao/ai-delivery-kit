# 交付助手 · 知识库智能问答（FDE 交付实战 Demo）

> 一个**能离线跑、有真实数据、有评测数字、有清晰文档**的 AI 交付项目：
> 把 38 篇真实中文技术文档做成可溯源的问答助手，回答不了会明确拒答，自带 Web 页面、HTTP 接口、评测报告和 51 个自动化测试。

![首页](docs/assets/ui-welcome.png)

![问答效果](docs/assets/ui-answer.png)

---

## 1. 这个项目是什么

**业务场景（一句话）**：某开发者平台有几百篇 API 文档，用户找不到答案、客服重复回答同类问题。交付一个「文档智能问答助手」：用户用自然语言提问，系统从文档里检索证据，给出带引用出处的回答；知识库没有依据时明确拒答，而不是编造。

**它对应 FDE（Forward Deployed Engineer，向前部署工程师）的典型工作**：不是只写模型代码，而是把 AI 能力**真正落到客户场景里**——接数据、搭服务、做护栏、拿数据证明效果、写清交付边界。

| 工程能力项 | 这个项目里对应的东西 |
| --- | --- |
| 能把真实数据用起来 | `data/docs/` 38 篇 FastAPI 官方中文文档（215K 字），带 `manifest` 来源 URL 与许可 |
| 懂 RAG 原理，不是只会调库 | BM25、TF-IDF 向量、加权 RRF 全部手写；分块/清洗/拒答/引用校验逐行有中文注释 |
| 有工程能力，能上线 | FastAPI 接口、Web 演示页、CLI、JSONL 日志、`/api/stats` 监控、Dockerfile、GitHub Actions CI |
| 用数据说话，不拍脑袋 | 34 题评测集，三路检索对比、阈值网格校准、端到端指标、逐题明细，报告自动生成 |
| 懂取舍、知道局限 | 离线抽取式 vs LLM 模式、降级策略、阈值误拒换拒答的权衡、未达标题目如实列出 |
| 代码可读、能上手 | 各模块顶部有中文注释与【零基础类比】、51 个测试即改即验 |

---

## 2. 核心数据（本机真实跑出来的）

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| 知识库 | 38 篇 / 476 块 / 13,603 词项 | 真实 FastAPI 官方中文文档节选 |
| 评测集 | 34 题（26 可回答 + 8 越界） | 依据原文人工编写答案要点 |
| 检索 Hit@1 / MRR | BM25 96.2% / 0.9615；向量 88.5% / 0.9231；**混合 96.2% / 0.9615** | Hit@1 = 参考答案所在文档排在第一条的比例 |
| 拒答准确率 | **94.1%**（32/34） | 该答的答对 24 题、该拒的拒掉 8 题 |
| 越界题拒答率 | **100%**（8/8） | 防幻觉闸门：没依据就说“不知道” |
| 可回答问题误拒率 | 7.7%（2/26） | 阈值校准的代价，如实披露 |
| 引用 Top1 命中率 | **95.8%**（23/24 已作答） | 答案首条引用正是标准答案所在文档 |
| 答案要点覆盖率 | 57.7%（可回答）/ 62.5%（已作答） | 抽取式“摘抄”的局限，LLM 模式可提升 |
| 延迟 | P50 2.1 ms / P95 3.3 ms | 本机单进程离线模式，不含 LLM 调用 |
| 自动化测试 | **51 个用例全部通过** | 分词/清洗/检索/管线/评测/API |

> 以上数字来自 `reports/eval_report.md`（每次 `python run_demo.py eval` 实时重算）。数字因机器不同会有零点几毫秒波动，复现命令见下文。

---

## 3. 五分钟快速开始

**环境要求**：Python 3.10+（本机为 3.13.14）。已在 `.venv/` 建好虚拟环境并安装依赖，可直接运行。

### 方式 A：Windows 一键演示

双击 `scripts/start_demo.bat`，服务就绪后浏览器会自动打开 <http://127.0.0.1:8000/>（先等健康检查返回 200 再开页面，不会出现“无法访问”）。窗口需保持开启，关闭窗口即停止服务。

> 维护提醒：该 `.bat` 在中文 Windows 下以 **GBK + CRLF** 保存，请勿用现代编辑器把它另存为 UTF-8 / LF，否则 cmd 会按 GBK 解码中文而报“不是内部或外部命令”。

### 方式 B：命令行

```powershell
# 进入项目目录
cd C:\Users\A\WorkBuddy\2026-12-15-21-56-47\ai-delivery-kit

# （可选）如果 .venv 不存在，重新创建环境并装依赖
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 1) 重建索引：清洗 38 篇文档 -> 切成 476 块 -> 建 BM25/向量索引（约 0.15 秒）
.\.venv\Scripts\python.exe run_demo.py ingest

# 2) 命令行提问
.\.venv\Scripts\python.exe run_demo.py ask "在 Docker 容器里运行 FastAPI，Dockerfile 的 CMD 怎么写？"
.\.venv\Scripts\python.exe run_demo.py ask "FastAPI 的官方商业授权费用是多少？"    # 演示拒答

# 3) 跑评测，生成 reports/eval_report.md 与 eval_results.json（同时校准拒答阈值）
.\.venv\Scripts\python.exe run_demo.py eval

# 4) 跑全部测试（51 个）
.\.venv\Scripts\python.exe -m pytest

# 5) 启动 Web 服务（演示页 + 接口文档）
.\.venv\Scripts\python.exe run_demo.py serve --port 8000
# 打开 http://127.0.0.1:8000/       演示页面
# 打开 http://127.0.0.1:8000/docs   Swagger 接口文档
```

> 也可以用 Git Bash：`bash scripts/start_demo.sh`；或 `PYTHONPATH=src python -m fde_kit ask "..."`。
> 国内网络如果 pip 下载慢：`pip install -r requirements-dev.txt -i https://mirrors.aliyun.com/pypi/simple/`。

---

## 4. 项目结构

```text
ai-delivery-kit/
├── README.md                      # 你正在看的文件：安装、运行、接口、指标、局限
├── run_demo.py                    # 统一入口脚本：ingest / ask / eval / serve
├── requirements.txt               # 运行依赖（fastapi、uvicorn）
├── requirements-dev.txt           # 测试依赖（pytest、httpx）
├── pyproject.toml                 # 项目元数据 + pytest 配置
├── Dockerfile / .dockerignore     # 容器化交付（非 root 运行 + 健康检查）
├── .env.example                   # 环境变量样例（LLM、阈值、切块参数）
├── .github/workflows/ci.yml       # CI：建索引 -> 评测 -> 测试 -> 上传报告
├── scripts/
│   ├── start_demo.bat             # Windows 双击启动
│   └── start_demo.sh              # Git Bash / macOS / Linux 启动
├── data/
│   ├── docs/                      # 38 篇真实中文文档（Markdown，来自 FastAPI 官方仓库）
│   ├── docs_manifest.json         # 语料清单：标题、来源 URL、许可（MIT）、字数
│   ├── eval_set.jsonl             # 34 题评测集（问题、标准文档、答案要点、越界题）
│   └── index/                     # 运行产物：index.json（索引）、calibration.json（校准阈值）
├── src/fde_kit/                   # 核心代码（每个文件顶部都有“零基础类比”注释）
│   ├── config.py                  # 配置（路径、阈值、LLM 开关，均可用环境变量覆盖）
│   ├── tokenizer.py               # 中英文混合分词（中文二元组，零第三方依赖）
│   ├── ingest.py                  # Markdown 清洗 -> 分节 -> 切块 -> 碎片合并
│   ├── bm25.py                    # 手写 BM25 打分 + 序列化
│   ├── vector.py                  # TF-IDF 稀疏向量 + 倒排表 + 余弦相似度
│   ├── retriever.py               # 双路召回 + 加权 RRF 融合 + 索引读写
│   ├── generator.py               # 抽取式回答 / LLM 提示词 / 引用校验
│   ├── llm_client.py              # OpenAI 兼容客户端（仅标准库 urllib）
│   ├── pipeline.py                # 问答主流程：校验->检索->置信度->生成->引用->日志
│   ├── eval.py                    # 检索对比、阈值校准、端到端评测、报告渲染
│   ├── server.py                  # FastAPI 服务与接口
│   └── cli.py                     # 命令行实现
├── static/index.html              # 单文件 Web 演示页（无框架、无外链、断网可用）
├── tests/                         # 51 个 pytest 用例
├── reports/
│   ├── eval_report.md             # 自动生成的评测报告（可读版）
│   └── eval_results.json          # 评测明细（机器可读）
└── docs/
    └── assets/                    # 页面截图
```

---

## 5. 架构与一次提问的完整流程

```mermaid
flowchart LR
    subgraph 离线入库
        A[data/docs 真实文档] --> B[清洗 Markdown]
        B --> C[按标题分节 + 长节切块 + 碎片合并]
        C --> D[分词: 中文二元组/英文数字]
        D --> E1[BM25 索引]
        D --> E2[TF-IDF 向量索引]
        E1 --> F[data/index/index.json]
        E2 --> F
    end

    subgraph 在线问答
        Q[用户提问] --> V[输入清洗与长度校验]
        V --> R1[BM25 召回 Top20]
        V --> R2[向量召回 Top20]
        R1 --> RRF[加权 RRF 融合: 1.0 / 0.5]
        R2 --> RRF
        RRF --> G{置信度 >= 校准阈值?}
        G -- 否 --> REF[拒答: 没找到足够依据]
        G -- 是 --> GEN[抽取式生成 / LLM 生成]
        GEN --> CHK{引用校验通过?}
        CHK -- 否 --> GEN2[降级为抽取式]
        CHK -- 是 --> OUT[答案 + 引用卡片 + 指标]
        GEN2 --> OUT
    end

    subgraph 评测闭环
        EV[run_demo.py eval] --> CAL[阈值校准 -> calibration.json]
        CAL --> G
        EV --> RPT[reports/eval_report.md]
    end

    F --> R1
    F --> R2
    RRF -.读取阈值.-> G
```

**一次 `/api/ask` 的 8 个步骤**（对应 `pipeline.py::ask`）：

1. **输入清洗**：去掉控制字符、压缩空白；空问题或超过 500 字直接拒绝（422）。
2. **混合检索**：BM25 和向量各召回 20 条候选 → 加权 RRF 融合 → 取前 `top_k`（默认 4）条证据块。
3. **置信度计算**：问题词项在全库的最高 BM25 原始分。
4. **拒答判定**：置信度 < 校准阈值（13.464）→ 直接拒答，不调用生成模型。
5. **生成答案**：默认抽取式（从证据里抽最相关的 3 句原文并标 `[1][2]`）；配置了 LLM 时调用 LLM。
6. **引用校验**：LLM 必须标注来源编号且编号不能越界，否则判定不可信、自动降级抽取式（`llm_fallback`）。
7. **组装引用卡片**：标题、小节、摘要片段、原文链接（来自语料清单）。
8. **写访问日志**：JSONL 追加，`/api/stats` 实时聚合请求量、拒答率、P50/P95 延迟、好评率。

---

## 6. HTTP 接口

启动后访问 <http://127.0.0.1:8000/docs> 可在线调试。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | Web 演示页 |
| GET | `/health` | 健康检查：版本、文档数、块数、模式、阈值 |
| GET | `/api/kb` | 知识库概况 + 38 篇文档清单（标题、来源 URL、许可） |
| POST | `/api/ask` | 提问：`{"question": "...", "top_k": 4}`，`top_k` 范围 1~10 |
| POST | `/api/feedback` | 反馈：`{"request_id": "...", "helpful": true, "comment": ""}` |
| GET | `/api/stats` | 运行统计：请求量、拒答率、延迟、反馈好评率 |

```bash
# 提问
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "添加多个中间件时，哪个中间件最先处理请求？"}'
```

```json
{
  "request_id": "62c89b59956b",
  "question": "添加多个中间件时，哪个中间件最先处理请求？",
  "answer": "当你使用 @app.middleware() 装饰器或 app.add_middleware() 方法添加多个中间件时，每个新中间件都会包裹应用，形成一个栈。[1] 最后添加的中间件是“最外层”的，最先添加的是“最内层”的。[1]",
  "refused": false,
  "confidence": 43.5368,
  "threshold": 13.464,
  "mode": "extractive",
  "citations": [
    {
      "index": 1,
      "chunk_id": "tutorial__middleware::002",
      "doc_id": "tutorial__middleware",
      "title": "中间件",
      "heading": "多个中间件的执行顺序 / 其他中间件",
      "snippet": "...",
      "source_url": "https://github.com/fastapi/fastapi/blob/master/docs/zh/docs/tutorial/middleware.md"
    }
  ],
  "latency_ms": 3.5,
  "usage": null,
  "error": null
}
```

**错误约定**：字段缺失/为空/超长/`top_k` 越界 → Pydantic 自动返回 `422`；服务内部异常 → 只返回 `500` 和笼统提示，详细堆栈写服务端日志（`logs/requests.jsonl` 不含堆栈、不含密钥）。

---

## 7. 配置项（环境变量）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `FDE_CHUNK_MAX_CHARS` | `520` | 单个切块最大字符数 |
| `FDE_CHUNK_OVERLAP_CHARS` | `80` | 相邻块重叠字符数 |
| `FDE_TOP_K` | `4` | 默认证据条数 |
| `FDE_MIN_CONFIDENCE` | `13.46` | 无校准文件时的拒答阈值；正式值以 `data/index/calibration.json` 为准 |
| `FDE_LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口地址 |
| `FDE_LLM_API_KEY` | 空 | 留空 = 离线抽取式模式；**只从环境变量读取，绝不写进代码** |
| `FDE_LLM_MODEL` | `gpt-4o-mini` | 模型名 |
| `FDE_LLM_TIMEOUT_S` | `30` | LLM 超时秒数，超时自动降级 |

**接入真实大模型**（PowerShell 示例）：

```powershell
$env:FDE_LLM_BASE_URL = "https://api.deepseek.com/v1"   # 或 OpenAI / 通义千问兼容模式 / 本地 Ollama
$env:FDE_LLM_API_KEY  = "sk-你的key"
$env:FDE_LLM_MODEL    = "deepseek-chat"
.\.venv\Scripts\python.exe run_demo.py serve
# /health 中 mode 变为 llm；页面顶栏显示“大模型 + 检索”
```

> 没有 Key 也能完整演示：抽取式模式就是为“客户内网无外网 / 预算未批 / 模型接口临时故障”准备的可靠兜底。

---

## 8. 评测怎么读（以及我们没做好的地方）

完整报告见 [`reports/eval_report.md`](reports/eval_report.md)，核心结论：

- **检索**：BM25 单独用已经很强（Hit@1 96.2%）。等权 RRF 时向量路的个别误召回把正确结果挤到第 2（Hit@1 掉到 92.3%）；改成加权 RRF（BM25 1.0 : 向量 0.5）后回到 96.2%，同时保留向量路的补充召回。**所以最终用加权混合检索，而不是“觉得混合一定更好”**。
- **拒答阈值**：26 个可回答题的置信度最低 11.14，8 个越界题最高 13.46，两者有重叠。阈值 13.464 下：越界题 100% 拒答、可回答问题 92.3% 作答——用 2 道误拒换 0 道误答。如果业务更不能容忍误拒，可以调低到 12.2（可回答 96.2%、越界拒答 87.5%），报告第 2 节有候选表。
- **没达标的三道题（如实列出）**：
  - `q10`「测试用哪个客户端」：检索 Top5 没进 `testing` 文档 → 引用偏到 `lifespan` 文档。原因是问题口语化（“客户端/额外依赖”）与原文关键词（TestClient/httpx）没有词面重叠。
  - `q16`「如何返回 404 错误」、`q19`「如何把路由拆分到多个文件」：置信度 11.14 / 12.81，低于阈值被误拒。
- **抽取式的固有局限**：要点覆盖率只有 57.7%——用户问“耗时操作返回后执行”，原文写的是 `BackgroundTasks`，没有语义映射就摘不到关键词。这正好说明**为什么要预留 LLM 模式**（`generator.py` 已实现，配 Key 即用）。
- **评测集只有 34 题**：足够演示与回归，但生产验收前应扩到 200+ 题、按业务线分层抽样，并加入真实用户问法。

---

## 9. 测试与质量门禁

```powershell
.\.venv\Scripts\python.exe -m pytest
# 51 passed
```

覆盖：分词（二元组、停用词、英文/数字）、清洗与切块（锚点/指令/折叠区/碎片合并/真实语料完整性）、BM25 数学性质与序列化、向量检索与余弦相似度、RRF 公式与“两路都命中者胜出”、真实索引 Hit 验收、抽取式回答、拒答护栏、阈值开关、输入校验、日志写入、LLM 异常降级、引用校验、无效引用降级、评测指标与报告落盘、HTTP 接口与 422 校验、反馈与统计。

CI（`.github/workflows/ci.yml`）每次提交自动执行：`ingest → eval → pytest → 上传 reports/`。

---

## 10. Docker 部署

```bash
docker build -t fde-kit:1.0 .
docker run --rm -p 8000:8000 -v "$(pwd)/logs:/app/logs" fde-kit:1.0
```

镜像内只装运行依赖（fastapi、uvicorn），非 root 用户运行，带 `HEALTHCHECK`；首次启动自动建索引。若前面有 Nginx/Traefik，请按 FastAPI 官方文档给 uvicorn 加 `--proxy-headers`。

---

## 11. 常见问题排查

| 现象 | 原因与处理 |
| --- | --- |
| 8000 端口被占用 | 脚本会直接提示。可直接打开页面（服务已在跑），或 `run_demo.py serve --port 8001` |
| 双击 bat 满屏乱码 / “不是内部或外部命令” | `.bat` 必须是 GBK + CRLF（现版本已修正）。不要用 VS Code 默认 UTF-8 保存该文件；或改用 `bash scripts/start_demo.sh` |
| `python` 命令不对 | 用 `.\.venv\Scripts\python.exe` 显式调用虚拟环境解释器 |
| 提示索引版本不匹配 | 代码升级后重建：`python run_demo.py ingest` |
| 页面能开但提问报错 | 看终端日志；确认服务已完整启动（`/health` 返回 ok） |
| pip 安装慢/失败 | 换源：`-i https://mirrors.aliyun.com/pypi/simple/` |
| 中文输出乱码 | CLI 已强制 UTF-8；若在老旧终端，请用 Windows Terminal 或 PowerShell 7 |
| PowerShell 无法运行脚本 | 用 `python run_demo.py ...` 直接调用，不依赖激活脚本 |

---

## 12. 数据来源与许可

- 语料：FastAPI 官方文档简体中文版（<https://github.com/fastapi/fastapi>，`docs/zh/docs/`），MIT 许可，38 篇节选；每篇的来源链接、字数见 `data/docs_manifest.json`。仅用于技术演示，版权归 FastAPI 项目所有。
- 代码：本项目为原创演示代码，可自由用于学习与技术展示。

## 13. 已知局限与下一步

- **抽取式表达不够自然**：已预留 OpenAI 兼容接口，配 Key 即切换 LLM 模式，并保留引用校验 + 失败降级。
- **评测集偏小、问题偏“书面化”**：下一步补 200+ 题、真实用户日志回捞、按主题分层统计。
- **向量检索是稀疏 TF-IDF**：可替换为 `bge-m3` 等 embedding 模型做真正的语义召回（`vector.py` 接口保持不变即可替换）。
- **单进程 JSON 索引**：语料到百万级需换 Elasticsearch/OpenSearch + 向量库；当前规模（476 块）全量加载 < 0.2 秒，够用且部署最简。
- **无鉴权/限流**：演示环境开放了 CORS 与匿名访问，生产需要网关鉴权、按租户限流、日志脱敏。
- **尚无多轮对话**：当前每次提问独立检索，多轮改写（指代消解）列入路线图。

---

## 14. 文档导航

1. [`reports/eval_report.md`](reports/eval_report.md) — 自动生成的评测报告：三路检索对比、阈值校准、端到端指标、逐题明细
2. [`data/docs_manifest.json`](data/docs_manifest.json) — 语料清单：38 篇文档的来源 URL、字数与许可
3. [`reports/eval_results.json`](reports/eval_results.json) — 评测明细（机器可读，含逐题结果与校准过程）
