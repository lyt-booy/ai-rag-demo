#!/usr/bin/env bash
# deploy/setup.sh —— 云服务器一键装 Docker（Ubuntu 22.04 LTS 验证过）
# 用法：bash deploy/setup.sh
set -euo pipefail

echo "== [1/4] 系统更新 + 装依赖 =="
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl git

echo "== [2/4] 官方脚本装 Docker Engine（含 docker compose v2）=="
curl -fsSL https://get.docker.com | sudo sh
sudo systemctl enable --now docker

echo "== [3/4] 当前用户免 sudo 跑 docker（新 shell 生效）=="
sudo usermod -aG docker "$USER" || true

echo "== [4/4] 验证 =="
docker --version
docker compose version

echo ""
echo "✅ Docker 装好啦！"
echo "请重新登录 shell（或执行 newgrp docker）再跑 deploy/deploy.sh"
