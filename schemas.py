"""接口契约：请求/响应的唯一事实来源，同时用于运行时校验与 OpenAPI 文档。"""
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ---------- 通用 ----------
class ErrorResponse(BaseModel):
    error: str = Field(..., description="人类可读的错误信息")
    code: int = Field(..., description="业务错误码，例如 40002")
    code_name: str = Field(..., description="错误码符号名，例如 FILE_TOO_LARGE")
    request_id: Optional[str] = Field(None, description="请求追踪 ID")
    details: Optional[dict] = Field(None, description="可选的补充信息（如字段校验明细）")


# ---------- /chat ----------
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户问题")


class ChatMessage(BaseModel):
    content: str


class ChatChoice(BaseModel):
    message: ChatMessage


class RetrievalInfo(BaseModel):
    chunks_found: int
    scores: List[float]


class EvaluationInfo(BaseModel):
    model: str
    kept: List[int]
    dropped: int


class GenerationInfo(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    duration_ms: float


class AgentsInfo(BaseModel):
    retrieval: RetrievalInfo
    evaluation: EvaluationInfo
    generation: GenerationInfo


class Timings(BaseModel):
    retrieval_ms: float
    evaluation_ms: float
    generation_ms: float
    total_ms: float


class ChatResponse(BaseModel):
    choices: List[ChatChoice] = Field(..., description="OpenAI 兼容结构，前端可直接复用")
    answer: str
    sources: List[int] = Field(..., description="回答中实际引用的资料编号")
    agents: AgentsInfo
    timings: Timings
    request_id: str


# ---------- /upload ----------
class UploadResponse(BaseModel):
    msg: str
    chunks: int
    chunk_count: int


# ---------- /health ----------
class HealthResponse(BaseModel):
    status: str
    timestamp: str
    checks: Dict[str, str]
    model: str


# ---------- /metrics ----------
class LatencyStats(BaseModel):
    count: int
    avg_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


class HttpMetrics(BaseModel):
    total: int
    by_status: Dict[str, int]
    by_path: Dict[str, int]
    latency_ms: LatencyStats


class ErrorMetrics(BaseModel):
    total: int
    by_code: Dict[str, int]


class MetricsResponse(BaseModel):
    uptime_seconds: float
    http: HttpMetrics
    stages: Dict[str, LatencyStats]
    errors: ErrorMetrics
