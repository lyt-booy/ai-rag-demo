"""递归字符分块：优先按段落/句子边界切分，超长片段再按字符兜底切分。

相比固定长度切片，能尽量保持语义单元完整，减少"一句话被切成两半"。
"""
from chunking.base import BaseChunker, register

DEFAULT_SEPARATORS = ("\n\n", "\n", "。", "！", "？", "；", "，", " ")


@register("recursive")
class RecursiveCharacterChunker(BaseChunker):
    def __init__(self, chunk_size: int, chunk_overlap: int = 0,
                 separators: tuple[str, ...] = DEFAULT_SEPARATORS):
        super().__init__(chunk_size, chunk_overlap)
        self.separators = separators

    def split(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        pieces = self._split_text(text, self.separators)
        chunks = self._merge(pieces)
        return [c for c in chunks if c.strip()]

    def _split_text(self, text: str, separators: tuple[str, ...]) -> list[str]:
        """递归切分，保证每个片段长度 <= chunk_size。"""
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            # 无可用分隔符：按字符硬切，保证不超长
            return [text[i:i + self.chunk_size]
                    for i in range(0, len(text), self.chunk_size)]

        sep, rest = separators[0], separators[1:]
        if sep not in text:
            return self._split_text(text, rest)

        # 保留分隔符在前一段末尾，避免句子边界信息丢失
        raw_parts = text.split(sep)
        parts = [p + sep for p in raw_parts[:-1]] + raw_parts[-1:]

        out: list[str] = []
        for part in parts:
            if not part:
                continue
            if len(part) <= self.chunk_size:
                out.append(part)
            else:
                out.extend(self._split_text(part, rest))
        return out

    def _merge(self, pieces: list[str]) -> list[str]:
        """把相邻小片段合并到 chunk_size，相邻块之间保留 overlap 字符。"""
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            if not current:
                current = piece
            elif len(current) + len(piece) <= self.chunk_size:
                current += piece
            else:
                chunks.append(current)
                tail = current[-self.chunk_overlap:] if self.chunk_overlap else ""
                # overlap 与下一片段拼起来也不能超长
                current = tail + piece if len(tail) + len(piece) <= self.chunk_size else piece
        if current:
            chunks.append(current)
        return chunks
