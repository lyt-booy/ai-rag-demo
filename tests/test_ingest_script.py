"""重新入库脚本的分块对比逻辑测试（不触碰 Chroma / 模型）。"""
from scripts.ingest import (
    chunk_stats,
    compare_strategies,
    first_broken_boundary,
)

TEXT = "第一句话内容。第二句话内容。第三句话内容。第四句话内容。"


def test_chunk_stats_counts_lengths_and_broken_boundaries():
    stats = chunk_stats(["abc。", "def", "ghi"])

    assert stats["count"] == 3
    assert stats["avg_len"] == 3.3
    assert stats["max_len"] == 4
    assert stats["broken_boundaries"] == 1


def test_recursive_keeps_sentence_boundaries_better_than_fixed():
    result = compare_strategies(TEXT, chunk_size=10, chunk_overlap=0)

    assert result["fixed"]["stats"]["broken_boundaries"] > 0
    assert result["recursive"]["stats"]["broken_boundaries"] == 0
    assert "‖" in result["fixed"]["sample"]
    assert result["recursive"]["sample"].startswith("无")


def test_compare_returns_chunks_for_both_strategies():
    result = compare_strategies(TEXT, chunk_size=10, chunk_overlap=0)

    assert result["fixed"]["chunks"]
    assert result["recursive"]["chunks"]
    assert "".join(result["recursive"]["chunks"]) == TEXT


def test_first_broken_boundary_returns_none_marker_when_clean():
    assert first_broken_boundary(["第一句。", "第二句。"]).startswith("无")
