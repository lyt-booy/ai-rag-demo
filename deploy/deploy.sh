#!/usr/bin/env bash
# deploy/deploy.sh —— 一键部署生产服务
# 用法：
#   1. 服务器上先跑 setup.sh 装 Docker
#   2. git clone git@github.com:lyt-booy/ai-rag-demo.git  （或 HTTPS）
#   3. cd ai-rag-demo && cp .env.example .env && vim .env   # 填真实 DASHSCOPE_API_KEY
#   4. bash deploy/deploy.sh
set -euo pipefail

cd "$(dirname "$0")/.."   # 切到仓库根目录

APP_DIR="$(pwd)"
DEPLOY_COMPOSE="deploy/docker-compose.prod.yml"

# ---------- 预检 ----------
command -v docker >/dev/null 2>&1 || { echo "❌ Docker 没装，先跑 bash deploy/setup.sh"; exit 1; }
command -v docker-compose >/dev/null 2>&1 || docker compose version >/dev/null 2>&1 || { echo "❌ Docker Compose v2 没装"; exit 1; }

[ -f .env ] || { echo "❌ 找不到 .env，执行：cp .env.example .env && vim .env 填 DASHSCOPE_API_KEY"; exit 1; }
[ -s .env ] || { echo "❌ .env 是空的，填完 DASHSCOPE_API_KEY 再跑"; exit 1; }
grep -q "^DASHSCOPE_API_KEY=[^[:space:]]" .env || { echo "❌ .env 里 DASHSCOPE_API_KEY 还没填"; exit 1; }

[ -f "$DEPLOY_COMPOSE" ] || { echo "❌ $DEPLOY_COMPOSE 不存在"; exit 1; }

# ---------- server_name 替换 ----------
SERVER_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [ -n "$SERVER_IP" ] && grep -q "server_name your-domain.com" nginx/nginx.conf; then
    echo "== 把 nginx.conf 的 server_name 从占位符改成本机公网 IP =="
    sed -i "s/server_name your-domain.com/server_name ${SERVER_IP}/" nginx/nginx.conf
fi

# ---------- 起服务 ----------
echo "== 构建镜像 + 起服务 =="
docker compose -f "$DEPLOY_COMPOSE" up -d --build

# ---------- 等 backend healthy ----------
echo "== 等 backend 健康（60 秒内）=="
for i in $(seq 1 20); do
    if [ "$(docker inspect -f '{{.State.Health.Status}}' rag-backend 2>/dev/null)" = "healthy" ]; then
        echo "✅ backend healthy"
        break
    fi
    sleep 3
done

if [ "$(docker inspect -f '{{.State.Health.Status}}' rag-backend 2>/dev/null)" != "healthy" ]; then
    echo "⚠️ backend 还在 starting，日志："
    docker logs rag-backend --tail 20 || true
fi

# ---------- 验证 ----------
echo ""
echo "== 验收 =="
BACKEND_OK=1
curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1 || BACKEND_OK=0
FRONTEND_OK=1
curl -sf http://127.0.0.1:7860/ >/dev/null 2>&1 || FRONTEND_OK=0
NGINX_OK=1
curl -sf http://127.0.0.1/api/health >/dev/null 2>&1 || NGINX_OK=0

echo "  backend 直连 /health → $([ $BACKEND_OK -eq 1 ] && echo ✅ || echo ❌)"
echo "  frontend 直连 /     → $([ $FRONTEND_OK -eq 1 ] && echo ✅ || echo ❌)"
echo "  nginx 反代 /api/health → $([ $NGINX_OK -eq 1 ] && echo ✅ || echo ❌)"

echo ""
echo "== 公网访问 =="
echo "  浏览器打开：http://${SERVER_IP:-服务器IP}/            （Gradio 问答界面）"
echo "  API 文档：  http://${SERVER_IP:-服务器IP}/api/docs    （Swagger UI）"
echo ""
echo "管理命令："
echo "  docker compose -f $DEPLOY_COMPOSE ps    # 看容器状态"
echo "  docker compose -f $DEPLOY_COMPOSE logs --tail 100  # 看日志"
echo "  docker compose -f $DEPLOY_COMPOSE down  # 停服务"
echo "  docker image prune -f                   # 清旧镜像"
