"""分块策略单元测试：验证兼容性、边界与 overlap 行为。"""
import pytest

from chunking import FixedSizeChunker, RecursiveChunker, get_chunker


def test_fixed_chunker_matches_legacy_slicing():
    assert get_chunker("fixed", 4).split("abcdefghij") == ["abcd", "efgh", "ij"]


def test_fixed_chunker_supports_overlap():
    chunks = get_chunker("fixed", 4, chunk_overlap=2).split("abcdefgh")
    assert chunks == ["abcd", "cdef", "efgh", "gh"]


def test_recursive_chunker_course_defaults():
    chunker = RecursiveChunker()
    assert chunker.chunk_size == 500
    assert chunker.chunk_overlap == 50


def test_recursive_chunker_respects_chunk_size_and_keeps_content():
    text = "第一句话。" * 20
    chunks = RecursiveChunker(30, 0).split(text)

    assert all(0 < len(c) <= 30 for c in chunks)
    assert "".join(chunks) == text


def test_recursive_chunker_applies_overlap_between_chunks():
    chunks = RecursiveChunker(20, chunk_overlap=5).split("第一句话。" * 20)

    assert all(len(c) <= 20 for c in chunks)
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.startswith(prev[-5:])


def test_empty_text_returns_no_chunks():
    assert FixedSizeChunker(10).split("") == []
    assert RecursiveChunker(10, 0).split("") == []


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="未知分块策略"):
        get_chunker("semantic", 10)


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        FixedSizeChunker(10, chunk_overlap=10)
