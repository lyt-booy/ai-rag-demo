"""集中配置：所有可变参数统一从环境变量/.env 读取，禁止在业务代码中硬编码。

环境变量与字段同名（大小写不敏感），例如 DASHSCOPE_API_KEY -> dashscope_api_key。
"""
from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- 密钥 ----
    dashscope_api_key: SecretStr = Field(..., description="DashScope API Key")

    # ---- 模型 ----
    emb_model: str = "text-embedding-v3"
    gen_model: str = "qwen-plus"
    evaluator_model: str = "qwen-turbo"
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

    # ---- 存储与日志 ----
    chroma_path: str = "/data/chroma_db"
    collection_name: str = "pdf_demo"
    log_dir: str = "/app/logs"
    log_level: str = "INFO"

    # ---- 业务参数 ----
    rate_limit_per_min: int = Field(10, ge=0, description="每个客户端每分钟 /chat 次数上限")
    chunk_size: int = Field(500, gt=0, description="PDF 切块字符数")
    top_k: int = Field(5, gt=0, description="向量召回条数")
    request_timeout_s: float = Field(60.0, gt=0, description="上游模型调用超时（秒）")
    max_upload_bytes: int = Field(10 * 1024 * 1024, gt=0, description="上传文件大小上限（字节）")
    metrics_sample_limit: int = Field(1000, gt=0, description="性能采样窗口大小")

    @field_validator("dashscope_api_key")
    @classmethod
    def _api_key_not_empty(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("DASHSCOPE_API_KEY 不能为空")
        return value

    @property
    def api_key(self) -> str:
        """供需要明文字符串的调用方使用（dashscope/httpx）。"""
        return self.dashscope_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    """进程级单例；测试中可直接构造 Settings 或调用 cache_clear()。"""
    return Settings()
