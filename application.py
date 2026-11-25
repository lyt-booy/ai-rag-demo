"""应用工厂：装配配置、外部依赖、中间件、异常处理与路由。

测试时可通过依赖注入传入 collection/embedder/llm 替身，
避免单元测试触发真实模型调用或向量库 IO。
"""
import logging
import time
import uuid

from fastapi import FastAPI, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import services
from config import Settings, settings as default_settings
from errors import RateLimitedError, error_response, register_exception_handlers
from metrics import Metrics
from middleware.logging_config import log_event, setup_logging
from middleware.rate_limiter import SlidingWindowRateLimiter
from models.request import ChatRequest
from models.response import (
    APIResponse,
    AgentsInfo,
    ChatChoice,
    ChatMessage,
    ChatResponse,
    ErrorCode,
    EvaluationInfo,
    GenerationInfo,
    HealthResponse,
    RetrievalInfo,
    Timings,
    UploadResponse,
)

# OpenAPI 中声明的通用错误响应契约
ERROR_RESPONSES = {
    status: {"model": APIResponse}
    for status in (400, 413, 422, 429, 500, 502, 503)
}


def _route_path(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", "<unmatched>")


def create_app(settings: Settings | None = None, *, collection=None,
               embedder=None, llm=None) -> FastAPI:
    settings = settings or default_settings
    setup_logging(settings.LOG_DIR, settings.LOG_LEVEL)

    if collection is None:
        collection = services.build_collection(settings)
    if embedder is None:
        embedder = services.build_embedder(settings)
    if llm is None:
        llm = services.build_llm(settings)

    app = FastAPI(title="Multi-Agent PDF RAG", version="1.2.0",
                  docs_url="/docs", redoc_url="/redoc", openapi_url="/openapi.json")
    app.state.settings = settings
    app.state.collection = collection
    app.state.embedder = embedder
    app.state.llm = llm
    app.state.metrics = Metrics(settings.METRICS_SAMPLE_LIMIT)
    app.state.rate_limiter = SlidingWindowRateLimiter()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---------- 请求追踪 + 限流 + 性能打点 + 访问日志 ----------
    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        request_id = uuid.uuid4().hex[:8]
        request.state.request_id = request_id
        started = time.perf_counter()

        if request.url.path == "/chat":
            ip = request.client.host if request.client else "unknown"
            if not app.state.rate_limiter.is_allowed(ip, settings.RATE_LIMIT_PER_MIN):
                duration_ms = round((time.perf_counter() - started) * 1000, 1)
                app.state.metrics.record_http("/chat", 429, duration_ms)
                app.state.metrics.record_error(int(ErrorCode.RATE_LIMITED))
                log_event("rate_limit", ip=ip, request_id=request_id)
                error = RateLimitedError(
                    f"请求过于频繁，请稍后再试（限制{settings.RATE_LIMIT_PER_MIN}次/分钟）",
                    details={"rate_limit": settings.RATE_LIMIT_PER_MIN,
                             "retry_after_seconds": 60},
                )
                return error_response(error, request_id)

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000, 1)
            app.state.metrics.record_http(_route_path(request), 500, duration_ms)
            log_event("request", request_id=request_id, method=request.method,
                      path=request.url.path, status=500, duration_ms=duration_ms)
            raise

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        app.state.metrics.record_http(_route_path(request), response.status_code, duration_ms)
        log_event("request", request_id=request_id, method=request.method,
                  path=request.url.path, status=response.status_code,
                  duration_ms=duration_ms)
        return response

    register_exception_handlers(app)

    # ---------- 健康检查 ----------
    @app.get("/health", response_model=APIResponse)
    def health():
        checks = {"api": "ok"}
        status = "ok"
        try:
            app.state.collection.count()
            checks["chroma"] = "ok"
        except Exception as exc:  # 对外只暴露异常类型，不暴露细节
            checks["chroma"] = f"fail: {type(exc).__name__}"
            status = "unhealthy"
        checks["dashscope"] = "configured" if settings.DASHSCOPE_API_KEY else "missing"
        data = HealthResponse(
            status=status,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            checks=checks,
            model=settings.GENERATOR_MODEL,
        )
        return APIResponse(data=data.model_dump())

    # ---------- 上传：解析 PDF 入库 ----------
    @app.post("/upload", response_model=APIResponse, responses=ERROR_RESPONSES)
    async def upload(request: Request, file: UploadFile):
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex[:8])
        started = time.perf_counter()
        raw = await file.read()
        stats = services.ingest_pdf(raw, file.filename or "upload.pdf",
                                    app.state.collection, app.state.embedder, settings)
        log_event("upload", request_id=request_id, file=file.filename, size=len(raw),
                  pages=stats["pages"], chunks=stats["chunks"],
                  duration_ms=round((time.perf_counter() - started) * 1000, 1))
        data = UploadResponse(msg="上传成功", chunk_count=stats["chunks"])
        return APIResponse(data=data.model_dump())

    # ---------- 问答：多 Agent 流水线 ----------
    @app.post("/chat", response_model=APIResponse, responses=ERROR_RESPONSES)
    async def chat(request: Request, payload: ChatRequest):
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex[:8])
        result = services.run_chat(
            payload.question, app.state.collection, app.state.embedder,
            app.state.llm, settings, request_id=request_id, log_event=log_event,
        )
        docs, relevant, usage = result["docs"], result["relevant"], result["usage"]
        timings = result["timings"]

        for stage, value in timings.items():
            app.state.metrics.record_stage(stage, value)

        logging.getLogger("rag").info(
            "Chat 总耗时 %.3fs, Retriever %.3fs, Evaluator %.3fs, Generator %.3fs",
            timings["total_ms"] / 1000,
            timings["retrieval_ms"] / 1000,
            timings["evaluation_ms"] / 1000,
            timings["generation_ms"] / 1000,
        )

        log_event("answer", request_id=request_id,
                  answer_preview=result["answer"][:120],
                  total_duration_ms=timings["total_ms"],
                  sources=result["sources"])

        data = ChatResponse(
            choices=[ChatChoice(message=ChatMessage(content=result["answer"]))],
            answer=result["answer"],
            sources=result["sources"],
            agents=AgentsInfo(
                retrieval=RetrievalInfo(chunks_found=len(docs),
                                        scores=[d["score"] for d in docs]),
                evaluation=EvaluationInfo(
                    model=settings.EVALUATOR_MODEL,
                    kept=[d["index"] for d in relevant],
                    dropped=len(docs) - len(relevant),
                ),
                generation=GenerationInfo(model=settings.GENERATOR_MODEL, **usage),
            ),
            timings=Timings(**timings),
            request_id=request_id,
        )
        return APIResponse(data=data.model_dump())

    # ---------- 性能指标 ----------
    @app.get("/metrics", response_model=APIResponse)
    def metrics_endpoint():
        return APIResponse(data=app.state.metrics.snapshot())

    return app
