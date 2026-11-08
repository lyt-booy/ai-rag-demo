"""
多 Agent 协作的 PDF RAG 问答系统（第 5 课）

架构：FastAPI 单进程承载三个 Agent（检索/评估/生成），
保留第 3-4 课的 /upload /chat 接口不变，前端无需改动。
"""
import os
import json
import time
import logging
import logging.handlers
import uuid
from typing import Dict, Any

import chromadb
import dashscope
import httpx
from fastapi import Body, FastAPI, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader

from agents.retriever import retrieve
from agents.evaluator import evaluate
from agents.generator import generate
from middleware.logging_config import log_error, log_event, setup_logging
from middleware.rate_limiter import rate_limiter

# ---------- 环境变量（可配置，带默认值） ----------
API_KEY = os.environ.get("DASHSCOPE_API_KEY")
if not API_KEY:
    raise ValueError("未设置 DASHSCOPE_API_KEY 环境变量，请检查 .env 配置或通过 -e 参数注入")
dashscope.api_key = API_KEY

CHROMA_PATH = os.environ.get("CHROMA_PATH", "/data/chroma_db")
EMB_MODEL = os.environ.get("EMB_MODEL", "text-embedding-v3")
GEN_MODEL = os.environ.get("GEN_MODEL", "qwen-plus")
EVAL_MODEL = os.environ.get("EVALUATOR_MODEL", "qwen-turbo")
LOG_DIR = os.environ.get("LOG_DIR", "/app/logs")
RATE_LIMIT_RPM = int(os.environ.get("RATE_LIMIT_PER_MIN", "10"))
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))

chroma = chromadb.PersistentClient(path=CHROMA_PATH)
col = chroma.get_or_create_collection("pdf_demo")

# ---------- 结构化日志（控制台 + 轮转文件，配置见 middleware/logging_config.py） ----------
logger = setup_logging(LOG_DIR)

app = FastAPI(title="Multi-Agent PDF RAG", docs_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- 请求跟踪 + 请求/响应日志 + 限流 ----------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.time()
    # 限流：仅针对 /chat，按客户端 IP 每分钟计数
    if request.url.path == "/chat":
        ip = request.client.host if request.client else "unknown"
        if not rate_limiter.is_allowed(ip, RATE_LIMIT_RPM):
            remaining = rate_limiter.get_remaining(ip, RATE_LIMIT_RPM)
            log_event("rate_limit", ip=ip, request_id=request_id)
            return app.router.default_response_class if False else _json_response(
                {"error": f"请求过于频繁，请稍后再试（限制{RATE_LIMIT_RPM}次/分钟）",
                 "rate_limit": RATE_LIMIT_RPM, "retry_after_seconds": 60}, 429)
    response = await call_next(request)
    log_event("request", request_id=request_id, method=request.method,
              path=request.url.path, status=response.status_code,
              duration_ms=round((time.time() - start) * 1000, 1))
    return response


def _json_response(payload: Dict[str, Any], status_code: int):
    from fastapi.responses import JSONResponse
    return JSONResponse(content=payload, status_code=status_code)


# ---------- DashScope 调用封装 ----------
def get_embedding(text: str) -> list:
    resp = dashscope.TextEmbedding.call(model=EMB_MODEL, input=[text])
    if resp.status_code != 200:
        raise RuntimeError(f"向量模型调用失败: {resp.code} {resp.message}")
    return resp.output["embeddings"][0]["embedding"]


def call_generation(prompt: str, model: str = None) -> Dict[str, Any]:
    """返回 {'content': str, 'prompt_tokens': int, 'completion_tokens': int}"""
    url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": model or GEN_MODEL, "messages": [{"role": "user", "content": prompt}]}
    with httpx.Client(timeout=60) as cli:
        r = cli.post(url, headers=headers, json=payload)
    r.raise_for_status()
    data = r.json()
    usage = data.get("usage", {}) or {}
    return {
        "content": data["choices"][0]["message"]["content"],
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


# ---------- 健康检查（课程格式：status/timestamp + 组件明细） ----------
@app.get("/health")
def health():
    checks = {"api": "ok"}
    status = "ok"
    try:
        col.count()
        checks["chroma"] = "ok"
    except Exception as e:
        checks["chroma"] = f"fail: {e}"
        status = "unhealthy"
    checks["dashscope"] = "configured" if API_KEY else "missing"
    return {"status": status,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "checks": checks, "model": GEN_MODEL}


# ---------- 上传：解析 PDF 入库（原接口不变，返回附带 chunk_count） ----------
@app.post("/upload")
async def upload(file: UploadFile):
    rid = uuid.uuid4().hex[:8]
    start = time.time()
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        return {"error": "文件过大，限制10MB"}
    reader = PdfReader(__import__("io").BytesIO(raw))
    text = "".join((p.extract_text() or "") + "\n" for p in reader.pages)
    if not text.strip():
        return {"error": "PDF中未提取到文字（可能是扫描件）"}

    # 滑动窗口切块
    chunks = [text[i:i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE)]
    resp = dashscope.TextEmbedding.call(model=EMB_MODEL, input=chunks)
    if resp.status_code != 200:
        return {"error": f"向量模型调用失败: {resp.code} {resp.message}"}
    embs = [e["embedding"] for e in resp.output["embeddings"]]
    col.add(
        documents=chunks,
        embeddings=embs,
        metadatas=[{"source": file.filename or "upload.pdf", "chunk_index": i}
                   for i in range(len(chunks))],
        ids=[f"{rid}_{i}" for i in range(len(chunks))],
    )
    log_event("upload", request_id=rid, file=file.filename, size=len(raw),
              pages=len(reader.pages), chunks=len(chunks),
              duration_ms=round((time.time() - start) * 1000, 1))
    return {"msg": "上传成功", "chunks": len(chunks), "chunk_count": len(chunks)}


# ---------- 问答：多 Agent 流水线（原 /chat 接口不变） ----------
@app.post("/chat")
async def chat(request: Request, question: str = Body(..., embed=True)):
    rid = request.state.request_id if hasattr(request.state, "request_id") else uuid.uuid4().hex[:8]
    t0 = time.time()
    try:
        # Agent 1: 检索（召回 top_k=5 + 余弦重排序）
        docs = retrieve(question, col, get_embedding, top_k=5, log_event=log_event, request_id=rid)

        # Agent 2: 评估（qwen-turbo 逐块 YES/NO 过滤）
        relevant = evaluate(question, docs, call_generation, EVAL_MODEL,
                            fallback_model=GEN_MODEL,
                            log_event=log_event, request_id=rid)

        # Agent 3: 生成（带引用编号）
        answer, sources, usage = generate(question, relevant, call_generation,
                                          log_event=log_event, request_id=rid)
    except Exception as e:
        log_error(exc=e, request_id=rid, question=question[:100])
        return _json_response({"error": "服务内部错误，请稍后重试", "request_id": rid}, 500)

    log_event("answer", request_id=rid,
              answer_preview=answer[:120],
              total_duration_ms=round((time.time() - t0) * 1000, 1),
              sources=sources)

    # 保持原 OpenAI 兼容响应结构，前端无需改动；附带 answer/sources 与 agent 信息
    return {
        "choices": [{"message": {"content": answer}}],
        "answer": answer,
        "sources": sources,
        "agents": {
            "retrieval": {"chunks_found": len(docs),
                          "scores": [d["score"] for d in docs]},
            "evaluation": {"model": EVAL_MODEL,
                           "kept": [d["index"] for d in relevant],
                           "dropped": len(docs) - len(relevant)},
            "generation": {"model": GEN_MODEL, **usage},
        },
        "request_id": rid,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
