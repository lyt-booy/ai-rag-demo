#!/usr/bin/env bash
# deploy/deploy.sh —— 一键部署：拉代码 → 构建镜像 → 跑测试 → 重启服务 → 验收
#
# 用法：
#   bash deploy/deploy.sh                  # 首次使用前先跑 deploy/setup.sh 装 Docker
#   BRANCH=main bash deploy/deploy.sh      # 指定分支（默认取当前分支）
#   SKIP_TESTS=1 bash deploy/deploy.sh     # 跳过测试（赶时间时用）
#
# 前置条件：
#   1. 已安装 Docker + Docker Compose v2
#   2. 仓库根目录有 .env，且 DASHSCOPE_API_KEY 已填
set -euo pipefail

cd "$(dirname "$0")/.."   # 切到仓库根目录
APP_DIR="$(pwd)"
COMPOSE_FILE="deploy/docker-compose.prod.yml"
PIP_INDEX="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"

# ---------- 预检 ----------
command -v docker >/dev/null 2>&1 || { echo "❌ 未安装 Docker，先执行 bash deploy/setup.sh"; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "❌ 缺少 Docker Compose v2"; exit 1; }
[ -f "$COMPOSE_FILE" ] || { echo "❌ 找不到 $COMPOSE_FILE"; exit 1; }
[ -f .env ] || { echo "❌ 找不到 .env，执行：cp .env.example .env 并填入 DASHSCOPE_API_KEY"; exit 1; }
grep -q "^DASHSCOPE_API_KEY=[^[:space:]]" .env || { echo "❌ .env 里的 DASHSCOPE_API_KEY 还没填"; exit 1; }

# ---------- [1/5] 拉取最新代码 ----------
if [ -d .git ]; then
    BRANCH="${BRANCH:-$(git rev-parse --abbrev-ref HEAD)}"
    echo "== [1/5] 拉取 origin/$BRANCH =="
    git fetch origin "$BRANCH"
    git reset --hard "origin/$BRANCH"
else
    echo "== [1/5] 当前目录不是 git 仓库，跳过拉取（请确认代码已同步）=="
fi

# ---------- [2/5] 构建镜像 ----------
echo "== [2/5] 构建镜像 =="
docker compose -f "$COMPOSE_FILE" build

# ---------- [3/5] 运行测试 ----------
# 直接复用刚构建好的后端镜像跑 pytest：依赖已装好，只需补一个 pytest，
# pip 缓存挂到命名卷，第二次起几乎瞬间完成。
if [ "${SKIP_TESTS:-0}" = "1" ]; then
    echo "== [3/5] 跳过测试（SKIP_TESTS=1）=="
else
    echo "== [3/5] 运行测试 =="
    docker run --rm --user root \
        -e DASHSCOPE_API_KEY=test-key \
        -v rag-pip-cache:/root/.cache/pip \
        ai-rag-backend:latest \
        sh -c "unset CHROMA_PATH; pip install -q pytest -i $PIP_INDEX && python -m pytest tests/ -q"
fi

# ---------- [4/5] 重启服务 ----------
echo "== [4/5] 重启服务 =="
docker compose -f "$COMPOSE_FILE" up -d

# ---------- [5/5] 等待健康 + 验收 ----------
echo "== [5/5] 等待 backend 健康 =="
for _ in $(seq 1 20); do
    if [ "$(docker inspect -f '{{.State.Health.Status}}' rag-backend 2>/dev/null)" = "healthy" ]; then
        echo "✅ backend healthy"
        break
    fi
    sleep 3
done

if [ "$(docker inspect -f '{{.State.Health.Status}}' rag-backend 2>/dev/null)" != "healthy" ]; then
    echo "⚠️ backend 未在 60 秒内变为 healthy，最近日志："
    docker logs rag-backend --tail 30 || true
    exit 1
fi

# 公网 IP：优先用 PUBLIC_IP 环境变量，其次查外网回显服务，最后退回本机首个 IP
PUBLIC_IP="${PUBLIC_IP:-$(curl -s -m 3 http://members.3322.org/dyndns/getip 2>/dev/null | tr -d '[:space:]')}"
PUBLIC_IP="${PUBLIC_IP:-$(hostname -I 2>/dev/null | awk '{print $1}')}"

echo ""
echo "== 验收 =="
ok=1
for item in "backend|http://127.0.0.1:8000/health" "frontend|http://127.0.0.1:7860/" "nginx|http://127.0.0.1/api/health"; do
    name="${item%%|*}"; url="${item#*|}"
    if curl -sf --max-time 5 "$url" >/dev/null 2>&1; then
        echo "  ${name} → ✅"
    else
        echo "  ${name} → ❌"
        ok=0
    fi
done

if [ "$ok" -ne 1 ]; then
    echo ""
    echo "❌ 验收未通过，排查：docker compose -f $COMPOSE_FILE logs --tail 100"
    exit 1
fi

echo ""
echo "✅ 部署完成！"
echo "  界面：      http://${PUBLIC_IP}/"
echo "  API 文档：  http://${PUBLIC_IP}/api/docs"
echo ""
echo "常用命令："
echo "  docker compose -f $COMPOSE_FILE ps"
echo "  docker compose -f $COMPOSE_FILE logs --tail 100"
echo "  docker compose -f $COMPOSE_FILE down"
echo "  docker image prune -f"
