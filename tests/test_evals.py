"""离线评估指标、mock 评估链路与 Markdown 报告测试（不依赖真实 API）。"""
import os
import subprocess
import sys
from pathlib import Path

from evals.metrics import (
    is_refusal,
    keyword_hit,
    summarize,
    tokenize,
    word_overlap,
)
from evals.run_eval import (
    REFUSAL_ANSWER,
    _build_corpus,
    _mock_rows,
    build_markdown,
    load_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evals" / "dataset.jsonl"


def test_tokenize_uses_chinese_bigrams_and_latin_words():
    tokens = tokenize("RAG 检索增强")

    assert "rag" in tokens
    assert "检索" in tokens
    assert "增强" in tokens


def test_word_overlap_and_keyword_hit():
    expected = "流式输出降低首字延迟"

    assert word_overlap(expected, expected) == 1.0
    assert word_overlap("流式输出可以降低首字延迟", expected) > 0.8
    assert keyword_hit("流式输出可以降低首字延迟", expected)
    assert not keyword_hit("完全无关的回答", expected)
    assert word_overlap("", expected) == 0.0


def test_is_refusal_recognizes_common_phrases():
    assert is_refusal(REFUSAL_ANSWER)
    assert is_refusal("抱歉，资料中没有相关信息")
    assert not is_refusal("RAG 是检索增强生成")


def test_summarize_computes_four_metrics():
    rows = [
        {"should_answer": True, "hit": True, "word_overlap": 0.8,
         "refused": False, "latency_ms": 10},
        {"should_answer": True, "hit": False, "word_overlap": 0.2,
         "refused": False, "latency_ms": 20},
        {"should_answer": False, "hit": None, "word_overlap": None,
         "refused": True, "latency_ms": 30},
        {"should_answer": False, "hit": None, "word_overlap": None,
         "refused": False, "latency_ms": 40},
    ]

    summary = summarize(rows)

    assert summary == {"count": 4, "answerable": 2, "unanswerable": 2,
                       "hit_rate": 0.5, "word_overlap": 0.5,
                       "refusal_accuracy": 0.5, "avg_latency_ms": 25.0}


def test_dataset_has_required_fields_and_unanswerable_cases():
    dataset = load_dataset(DATASET)
    required = {"question", "expected_answer", "source_doc", "should_answer"}

    assert len(dataset) >= 15
    assert all(required <= set(entry) for entry in dataset)
    assert sum(1 for e in dataset if not e["should_answer"]) >= 4


def test_mock_rows_answer_question_and_refuse_unanswerable():
    dataset = load_dataset(DATASET)
    corpus = _build_corpus(dataset, "recursive", 80, 10)
    answerable = next(e for e in dataset if e["should_answer"])
    unanswerable = next(e for e in dataset if not e["should_answer"])

    answered = _mock_rows(answerable, "recursive", 80, 10, 4, corpus, 1)
    refused = _mock_rows(unanswerable, "recursive", 80, 10, 4, corpus, 2)

    assert not answered["refused"]
    assert isinstance(answered["hit"], bool)
    assert 0.0 <= answered["word_overlap"] <= 1.0
    assert refused["refused"] is True
    assert refused["hit"] is None


def test_build_markdown_contains_summary_and_details():
    dataset = load_dataset(DATASET)
    reports = {}
    for strategy in ("fixed", "recursive"):
        corpus = _build_corpus(dataset, strategy, 80, 10)
        reports[strategy] = [
            _mock_rows(entry, strategy, 80, 10, 4, corpus, index)
            for index, entry in enumerate(dataset, 1)
        ]

    report = build_markdown(reports, len(dataset), "mock", "2026-12-05 10:00:00")

    assert "# RAG 离线评估报告" in report
    assert "命中率" in report and "词重叠率" in report
    assert "拒答准确率" in report and "平均耗时" in report
    assert "| fixed |" in report and "| recursive |" in report
    assert "## 明细：fixed" in report


def test_cli_limit_generates_smoke_report(tmp_path):
    output = tmp_path / "smoke.md"
    result = subprocess.run(
        [sys.executable, "evals/run_eval.py", "--mock", "--limit", "3",
         "--output", str(output)],
        cwd=ROOT, env={**os.environ}, capture_output=True, text=True, timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert "评估集规模：3 条" in output.read_text(encoding="utf-8")
