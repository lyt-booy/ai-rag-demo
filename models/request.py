"""请求体 Pydantic 模型。"""
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., description="用户问题", min_length=1, max_length=2000,
                          examples=["什么是RAG？"])
