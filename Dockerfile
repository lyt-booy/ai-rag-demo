# Python 3.12 精简版基础镜像（与本地 .venv 的 Python 版本一致）
FROM python:3.12-slim

WORKDIR /app

# PyPI 源可通过 build-arg 覆盖，避免跨境下载拖垮构建：
#   - GitHub Actions（海外 runner）：用默认官方源
#   - 国内服务器：docker build --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ARG PIP_INDEX_URL=https://pypi.org/simple/

# 先复制依赖清单，利用 Docker 层缓存：依赖不变时代码改动不会触发重装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i "$PIP_INDEX_URL"

# 复制项目代码（.dockerignore 已排除 .env、chroma_db 等）
COPY . .

# 知识库数据目录：运行时必须挂载卷到宿主机，容器销毁数据不丢
ENV CHROMA_PATH=/data/chroma_db
VOLUME /data/chroma_db

# 非 root 运行，降低容器逃逸后的危害；数据目录授权给 appuser
RUN useradd -m -s /bin/bash appuser && \
    mkdir -p /data/chroma_db && \
    chown -R appuser:appuser /app /data/chroma_db
USER appuser

EXPOSE 8000

# 健康检查：调用 /health 业务健康端点（含 ChromaDB/密钥检查），非 200 即 unhealthy
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import requests,sys; r=requests.get('http://localhost:8000/health', timeout=3).json(); sys.exit(0 if r.get('data',{}).get('status')=='ok' else 1)" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
