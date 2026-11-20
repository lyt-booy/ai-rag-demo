"""响应体 Pydantic 模型与统一错误码（接口契约的唯一事实来源）。"""
from enum import IntEnum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ErrorCode(IntEnum):
    SUCCESS = 0
    INVALID_REQUEST = 1000      # 参数校验失败 / 接口不存在
    DOC_PARSE_ERROR = 1001      # 文档解析失败
    FILE_TOO_LARGE = 1002       # 文件超过大小限制
    RETRIEVE_TIMEOUT = 2001     # 检索超时 / 向量库不可用
    LLM_CALL_FAILED = 3001      # LLM 调用失败 / 未捕获异常
    RATE_LIMITED = 4001         # 请求超限


class APIResponse(BaseModel):
    """统一响应包裹：成功 code=0，失败 code 见 ErrorCode。"""
    code: int = 0
    msg: str = "success"
    data: Optional[dict] = None


# ---------- /chat 的 data 载荷 ----------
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


# ---------- /upload 的 data 载荷 ----------
class UploadResponse(BaseModel):
    msg: str
    chunk_count: int


# ---------- /health 的 data 载荷 ----------
class HealthResponse(BaseModel):
    status: str
    timestamp: str
    checks: Dict[str, str]
    model: str


# ---------- /metrics 的 data 载荷 ----------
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
