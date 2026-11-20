"""响应体 Pydantic 模型与统一错误码。"""
from enum import IntEnum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ErrorCode(IntEnum):
    INVALID_REQUEST = 40001
    FILE_TOO_LARGE = 40002
    PDF_NO_TEXT = 40003
    PDF_PARSE_FAILED = 40004
    NOT_FOUND = 40401
    METHOD_NOT_ALLOWED = 40501
    RATE_LIMITED = 42901
    INTERNAL_ERROR = 50000
    UPSTREAM_ERROR = 50201
    VECTOR_STORE_ERROR = 50301


class ErrorResponse(BaseModel):
    error: str = Field(..., description="人类可读的错误信息")
    code: int = Field(..., description="业务错误码，例如 40002")
    code_name: str = Field(..., description="错误码符号名，例如 FILE_TOO_LARGE")
    request_id: Optional[str] = Field(None, description="请求追踪 ID")
    details: Optional[dict] = Field(None, description="可选的补充信息（如字段校验明细）")


# ---------- /chat ----------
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
