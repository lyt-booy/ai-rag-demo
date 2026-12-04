"""固定长度分块：与旧版 split_chunks 完全兼容（overlap=0 时逐字切片）。"""
from chunking.base import BaseChunker, register


@register("fixed")
class FixedSizeChunker(BaseChunker):
    def split(self, text: str) -> list[str]:
        if not text:
            return []
        if self.chunk_overlap == 0:
            return [text[i:i + self.chunk_size]
                    for i in range(0, len(text), self.chunk_size)]
        step = self.chunk_size - self.chunk_overlap
        return [text[i:i + self.chunk_size] for i in range(0, len(text), step)]
