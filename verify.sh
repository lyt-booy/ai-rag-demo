#!/usr/bin/env bash
# verify.sh — RAG 项目容器化验收一键自检
# 用法：在宿主机终端执行  bash verify.sh
# 说明：第 16 项会发起一次真实大模型调用（需已注入 API Key）
cd "$(dirname "$0")" || exit 1

pass=0; fail=0
check() {
  if bash -c "$2" >/dev/null 2>&1; then
    echo "PASS  $1"; pass=$((pass+1))
  else
    echo "FAIL  $1"; fail=$((fail+1))
  fi
}

echo "== A. 服务运行 =="
check "1  容器运行且健康（HEALTHCHECK 通过）" '[ "$(docker inspect -f "{{.State.Health.Status}}" rag-backend 2>/dev/null)" = "healthy" ]'
check "2  服务可访问（/openapi.json 200）"   'curl -sf http://localhost:8000/openapi.json'
check "3  日志可查（uvicorn 请求日志）"      'docker logs rag-backend 2>&1 | grep -q INFO'

echo "== B. 密钥安全 =="
check "4  密钥通过环境变量注入容器"          'docker exec rag-backend env | grep -q "^DASHSCOPE_API_KEY=sk-"'
check "5  代码无硬编码密钥"                  '! grep -Eq "sk-[A-Za-z0-9]{16,}" main.py'
check "6  镜像 ENV 中无密钥"                 '[ -z "$(docker inspect rag-demo:v1.0 --format "{{range .Config.Env}}{{println .}}{{end}}" | grep "^DASHSCOPE_API_KEY")" ]'
check "7  镜像内部无 .env 文件"              '! docker run --rm rag-demo:v1.0 ls -A /app | grep -q "^\.env$"'
check "8  .dockerignore 拦截 .env"           'grep -qx ".env" .dockerignore'

echo "== C. 数据持久化 =="
check "9  卷挂载到宿主机 chroma_data"        'docker inspect rag-backend --format "{{json .HostConfig.Binds}}" | grep -q "chroma_data:/data/chroma_db"'
check "10 宿主机向量库数据存在且非空"        '[ -s chroma_data/chroma.sqlite3 ]'

echo "== D. Dockerfile 规范 =="
check "11 使用 slim 精简基础镜像"            'grep -q "python:3.12-slim" Dockerfile'
check "12 非 root 用户运行（appuser）"       'grep -q "^USER appuser" Dockerfile'
check "13 配置 HEALTHCHECK 健康检查"         'grep -q "^HEALTHCHECK" Dockerfile'
check "14 依赖层缓存优化（先 COPY 清单）"    'grep -q "COPY requirements.txt" Dockerfile'

echo "== E. 交付物 =="
check "15 镜像压缩包 gzip 完整（184MB）"     'gzip -t rag-demo-v1.0.tar.gz'
check "16 真实 RAG 问答（调用大模型）"       'curl -s -X POST -H "Content-Type: application/json" -d "{\"question\":\"hi\"}" http://localhost:8000/chat | grep -q content'

echo "== F. 工程质量 =="
check "17 单元测试通过（pytest）"            '.venv/bin/python -m pytest -q'
check "18 无硬编码密钥（月检）"              '! grep -RqE "sk-[A-Za-z0-9]{16,}" --include="*.py" . --exclude-dir=.venv'

echo
echo "结果：$pass 通过 / $fail 未通过"
if [ "$fail" -eq 0 ]; then
  echo "全部验收项通过"
else
  echo "存在未通过项，请检查上方 FAIL 行"
fi
