"""服务层：外部依赖适配与 RAG 流水线。

把"模型/向量库/PDF 解析"收敛到这里，Agent 只保留纯逻辑；
所有外部异常在边界处转换为 AppError，避免堆栈外泄。
"""
import io
import time
import uuid

import dashscope
import httpx
from pypdf import PdfReader

from agents.evaluator import evaluate
from agents.generator import generate
from agents.retriever import retrieve
from errors import (
    FileTooLargeError,
    PdfNoTextError,
    PdfParseError,
    UpstreamError,
    VectorStoreError,
)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


# ---------- 外部依赖构建 ----------
def build_embedder(settings):
    """返回批量向量化函数：texts -> list[list[float]]。"""
    dashscope.api_key = settings.DASHSCOPE_API_KEY

    def embed(texts: list[str]) -> list[list[float]]:
        try:
            resp = dashscope.TextEmbedding.call(model=settings.EMBEDDING_MODEL, input=texts)
        except Exception as exc:
            # 网络超时、连接失败等统一转为结构化错误（502 + code 3001）
            raise UpstreamError(f"向量模型调用失败: {exc}") from exc
        if resp.status_code != 200:
            raise UpstreamError(f"向量模型调用失败: {resp.code} {resp.message}")
        try:
            return [item["embedding"] for item in resp.output["embeddings"]]
        except (KeyError, TypeError) as exc:
            raise UpstreamError("向量模型返回格式异常") from exc

    return embed


def build_llm(settings):
    """返回生成函数：call_generation(prompt, model=None) -> usage dict。"""
    dashscope.api_key = settings.DASHSCOPE_API_KEY
    headers = {
        "Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}",
        "Content-Type": "application/json",
    }

    def call_generation(prompt: str, model: str | None = None) -> dict:
        payload = {
            "model": model or settings.GENERATOR_MODEL,
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            with httpx.Client(timeout=settings.REQUEST_TIMEOUT_S) as cli:
                response = cli.post(settings.LLM_BASE_URL, headers=headers, json=payload)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise UpstreamError(f"生成模型调用失败: {exc}") from exc
        try:
            data = response.json()
            usage = data.get("usage") or {}
            return {
                "content": data["choices"][0]["message"]["content"],
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
            }
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise UpstreamError("生成模型返回格式异常") from exc

    return call_generation


def build_collection(settings):
    """初始化 Chroma 集合（延迟导入，测试环境可注入替身）。"""
    try:
        import chromadb

        client = chromadb.PersistentClient(path=settings.CHROMA_PATH)
        return client.get_or_create_collection(settings.COLLECTION_NAME)
    except Exception as exc:
        raise VectorStoreError(f"向量库初始化失败: {exc}") from exc


# ---------- PDF 入库 ----------
def extract_pdf_text(raw: bytes) -> tuple[str, int]:
    """解析 PDF：返回 (全文, 页数)，失败时抛出 AppError。"""
    try:
        reader = PdfReader(io.BytesIO(raw))
        pages = len(reader.pages)
        text = "".join((page.extract_text() or "") + "\n" for page in reader.pages)
    except Exception as exc:
        raise PdfParseError(f"PDF 解析失败: {exc}") from exc
    if not text.strip():
        raise PdfNoTextError()
    return text, pages


def split_chunks(text: str, chunk_size: int) -> list[str]:
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def ingest_pdf(raw: bytes, filename: str, collection, embedder, settings) -> dict:
    """校验 -> 解析 -> 切块 -> 向量化 -> 入库，返回 pages/chunks 统计。"""
    if len(raw) > settings.MAX_UPLOAD_BYTES:
        limit_mb = settings.MAX_UPLOAD_BYTES // (1024 * 1024)
        raise FileTooLargeError(f"文件过大，限制{limit_mb}MB")

    text, pages = extract_pdf_text(raw)
    chunks = split_chunks(text, settings.CHUNK_SIZE)
    embeddings = embedder(chunks)

    upload_id = uuid.uuid4().hex[:8]
    try:
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"source": filename, "chunk_index": i}
                       for i in range(len(chunks))],
            ids=[f"{upload_id}_{i}" for i in range(len(chunks))],
        )
    except Exception as exc:
        raise VectorStoreError(f"向量入库失败: {exc}") from exc
    return {"pages": pages, "chunks": len(chunks)}


# ---------- RAG 流水线 ----------
def run_chat(question: str, collection, embedder, llm, settings,
             request_id: str = "", log_event=None) -> dict:
    """检索 -> 评估 -> 生成，返回答案、引用、Agent 明细与阶段耗时。"""
    started = time.perf_counter()

    step = time.perf_counter()
    docs = retrieve(question, collection, lambda text: embedder([text])[0],
                    top_k=settings.TOP_K, log_event=log_event, request_id=request_id)
    retrieval_ms = _ms(step)

    step = time.perf_counter()
    relevant = evaluate(question, docs, llm, settings.EVALUATOR_MODEL,
                        fallback_model=settings.GENERATOR_MODEL,
                        log_event=log_event, request_id=request_id)
    evaluation_ms = _ms(step)

    step = time.perf_counter()
    answer, sources, usage = generate(question, relevant, llm,
                                      log_event=log_event, request_id=request_id)
    generation_ms = _ms(step)

    return {
        "docs": docs,
        "relevant": relevant,
        "answer": answer,
        "sources": sources,
        "usage": usage,
        "timings": {
            "retrieval_ms": retrieval_ms,
            "evaluation_ms": evaluation_ms,
            "generation_ms": generation_ms,
            "total_ms": _ms(started),
        },
    }
