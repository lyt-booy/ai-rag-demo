"""分块策略抽象基类与工厂。

新增策略只需实现 BaseChunker.split 并在 _REGISTRY 注册，
业务代码（入库/评估）不随策略增加而改动。
"""
from abc import ABC, abstractmethod


class BaseChunker(ABC):
    """把整篇文档切分为若干块；块内文本顺序与原文一致。"""

    def __init__(self, chunk_size: int, chunk_overlap: int = 0):
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap 不能为负数")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def split(self, text: str) -> list[str]:
        """返回非空文本块列表；空输入返回空列表。"""


_REGISTRY: dict[str, type[BaseChunker]] = {}


def register(name: str):
    """策略注册装饰器。"""
    def _wrap(cls: type[BaseChunker]) -> type[BaseChunker]:
        _REGISTRY[name] = cls
        return cls
    return _wrap


def get_chunker(name: str, chunk_size: int, chunk_overlap: int = 0) -> BaseChunker:
    """按配置名构造分块器；未知策略直接报错，避免静默降级。"""
    key = (name or "").strip().lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"未知分块策略: {name!r}，可选: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[key](chunk_size, chunk_overlap)


def available_strategies() -> list[str]:
    return sorted(_REGISTRY)
