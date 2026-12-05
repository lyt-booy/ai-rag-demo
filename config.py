"""统一配置入口：所有可变参数集中管理，业务代码不再出现 os.getenv/os.environ。

环境变量名与字段同名（如 DASHSCOPE_API_KEY），缺少必填项时导入即报错退出。
"""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- 密钥（必填）----
    DASHSCOPE_API_KEY: str

    # ---- 模型 ----
    EMBEDDING_MODEL: str = "text-embedding-v3"
    GENERATOR_MODEL: str = "qwen-plus"
    EVALUATOR_MODEL: str = "qwen-turbo"
    LLM_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

    # ---- 存储与日志 ----
    CHROMA_PATH: str = "./chroma_data"
    COLLECTION_NAME: str = "pdf_demo"
    LOG_DIR: str = "./logs"
    LOG_LEVEL: str = "INFO"

    # ---- 业务参数 ----
    RATE_LIMIT_PER_MIN: int = Field(10, ge=0, description="每个客户端每分钟 /chat 次数上限")
    CHUNK_STRATEGY: Literal["fixed", "recursive"] = Field(
        "recursive", description="分块策略：fixed=固定长度（兼容旧逻辑），recursive=递归字符")
    CHUNK_SIZE: int = Field(500, gt=0, description="PDF 切块字符数")
    CHUNK_OVERLAP: int = Field(50, ge=0, description="相邻块重叠字符数，0 表示不重叠")
    TOP_K: int = Field(4, gt=0, description="向量召回条数")
    SIMILARITY_THRESHOLD: float = Field(
        0.3, ge=-1.0, le=1.0,
        description="余弦相似度下限，低于该值的召回块直接丢弃")
    DISTANCE_METRIC: Literal["cosine", "l2", "ip"] = Field(
        "cosine", description="新建集合使用的向量距离度量：cosine / l2 / ip")
    REQUEST_TIMEOUT_S: float = Field(60.0, gt=0, description="上游模型调用超时（秒）")
    MAX_UPLOAD_BYTES: int = Field(10 * 1024 * 1024, gt=0, description="上传文件大小上限（字节）")
    METRICS_SAMPLE_LIMIT: int = Field(1000, gt=0, description="性能采样窗口大小")

    @field_validator("DASHSCOPE_API_KEY")
    @classmethod
    def _api_key_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("DASHSCOPE_API_KEY 不能为空")
        return value

    @model_validator(mode="after")
    def _overlap_lt_chunk_size(self):
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP 必须小于 CHUNK_SIZE")
        return self


# 进程级唯一配置实例：缺少必填项时导入即失败（服务启动立即退出）
settings = Settings()
