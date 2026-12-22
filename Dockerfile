# ============================================================
# 交付镜像：把“代码 + 真实语料 + 启动脚本”打进一个自包含镜像
# 构建：docker build -t fde-kit:1.0 .
# 运行：docker run --rm -p 8000:8000 fde-kit:1.0
# 说明：容器首次启动会自动完成切块与建索引（约 1 秒），无需额外步骤。
# ============================================================
FROM python:3.12-slim

# Python 运行行为：不写 .pyc、日志实时刷新、pip 不缓存（减小镜像体积）
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 先拷贝依赖清单再安装：只要依赖不变，这一层会被 Docker 缓存，重建更快
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# 再拷贝项目文件
COPY run_demo.py ./
COPY src ./src
COPY static ./static
COPY data/docs ./data/docs
COPY data/docs_manifest.json data/eval_set.jsonl ./data/

# 运行期日志/索引目录（建议生产环境把 /app/logs 挂载到宿主机或日志采集卷）
RUN mkdir -p /app/logs /app/reports /app/data/index

# 非 root 用户运行，降低容器被攻破后的影响面
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# 容器健康检查：/health 返回 200 即视为健康
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

# 生产环境前面通常还有 Nginx/Traefik 做 TLS 终止，按官方文档应加 --proxy-headers；
# 这里用 uvicorn 直接监听，本地/内网演示足够。
CMD ["python", "run_demo.py", "serve", "--host", "0.0.0.0", "--port", "8000"]
