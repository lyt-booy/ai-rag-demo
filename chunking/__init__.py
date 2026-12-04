"""可插拔分块策略：上层只依赖 get_chunker，不感知具体实现。"""
from chunking.base import BaseChunker, get_chunker
from chunking.fixed import FixedSizeChunker
from chunking.recursive import RecursiveCharacterChunker

__all__ = ["BaseChunker", "get_chunker", "FixedSizeChunker", "RecursiveCharacterChunker"]
