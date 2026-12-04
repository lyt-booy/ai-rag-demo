"""离线评估指标与 mock 评估链路测试（不依赖真实 API）。"""
from pathlib import Path

import pytest

from evals.metrics import aggregate, answer_hit, overlap_scores, source_hit, tokenize
from evals.run_eval import _mock_rows, load_dataset

DATASET = Path(__file__).resolve().parents[1] / "evals" / "dataset.jsonl"


def test_tokenize_uses_chinese_bigrams_and_latin_words():
    tokens = tokenize("RAG 检索增强")

    assert "rag" in tokens
    assert "检索" in tokens
    assert "增强" in tokens


def test_overlap_scores_perfect_match():
    scores = overlap_scores("检索增强生成", "检索增强生成")

    assert scores == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_overlap_scores_are_zero_for_empty_input():
    assert overlap_scores("", "答案")["f1"] == 0.0


def test_answer_hit_is_threshold_based():
    expected = "流式输出降低首字延迟"

    assert answer_hit("流式输出可以降低首字延迟", expected)
    assert not answer_hit("完全无关的回答", expected)


def test_source_hit_checks_expected_document():
    assert source_hit(["a.md", "b.md"], "a.md")
    assert not source_hit(["b.md"], "a.md")
    assert not source_hit([], "a.md")


def test_aggregate_averages_rows():
    rows = [
        {"f1": 1.0, "answer_hit": True, "source_hit": True, "latency_ms": 10},
        {"f1": 0.0, "answer_hit": False, "source_hit": False, "latency_ms": 30},
    ]
    summary = aggregate(rows)

    assert summary == {"count": 2, "avg_f1": 0.5, "answer_hit_rate": 0.5,
                       "source_hit_rate": 0.5, "avg_latency_ms": 20.0}


def test_dataset_has_enough_cases():
    dataset = load_dataset(DATASET)

    assert len(dataset) >= 10
    for entry in dataset:
        assert {"id", "question", "expected_answer", "source", "context"} <= set(entry)


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_mock_evaluation_runs_end_to_end(strategy):
    entry = load_dataset(DATASET)[0]
    row = _mock_rows(entry, strategy, chunk_size=60, chunk_overlap=10, top_k=3)

    assert row["strategy"] == strategy
    assert row["answer"]
    assert row["source_hit"] is True
    assert 0.0 <= row["f1"] <= 1.0
    assert row["latency_ms"] >= 0
