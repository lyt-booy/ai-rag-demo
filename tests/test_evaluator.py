import logging

from agents.evaluator import evaluate

DOCS = [
    {"index": 1, "text": "相关内容 A", "score": 0.9},
    {"index": 2, "text": "无关内容 B", "score": 0.5},
]


def test_evaluate_keeps_only_yes_chunks():
    def llm(prompt, model=None):
        return {"content": "YES" if "相关内容 A" in prompt else "NO"}

    kept = evaluate("问题", DOCS, llm, "qwen-turbo")
    assert [d["index"] for d in kept] == [1]


def test_evaluate_falls_back_when_primary_model_fails():
    calls = []

    def llm(prompt, model=None):
        calls.append(model)
        if model == "qwen-turbo":
            raise RuntimeError("rate limited")
        return {"content": "YES"}

    kept = evaluate("问题", DOCS[:1], llm, "qwen-turbo", fallback_model="qwen-plus")
    assert [d["index"] for d in kept] == [1]
    assert calls == ["qwen-turbo", "qwen-plus"]


def test_evaluate_passes_all_chunks_when_llm_fails():
    def llm(prompt, model=None):
        raise RuntimeError("rate limited")

    events = []
    kept = evaluate("问题", DOCS, llm, "qwen-turbo",
                    log_event=lambda event_type, **fields: events.append((event_type, fields)),
                    request_id="rid-3")

    assert kept == DOCS
    assert events[0][0] == "evaluation_degraded"
    assert events[0][1]["input_chunks"] == 2
    assert events[0][1]["error"] == "RuntimeError"


def test_evaluate_logs_kept_and_dropped():
    events = []

    def llm(prompt, model=None):
        return {"content": "NO"}

    evaluate("问题", DOCS, llm, "qwen-turbo",
             log_event=lambda event_type, **fields: events.append((event_type, fields)),
             request_id="rid-2")

    event_type, fields = events[0]
    assert event_type == "evaluation"
    assert fields["kept"] == []
    assert [item["index"] for item in fields["dropped"]] == [1, 2]
    assert fields["request_id"] == "rid-2"


def test_evaluate_logs_human_readable_timing(caplog):
    def llm(prompt, model=None):
        return {"content": "YES"}

    with caplog.at_level(logging.INFO, logger="rag"):
        evaluate("问题", DOCS, llm, "qwen-turbo")

    assert "Evaluator 耗时" in caplog.text
    assert "保留 2/2 条" in caplog.text
