import logging

from agents.generator import FALLBACK_ANSWER, generate


def test_generate_extracts_only_valid_citations():
    captured = {}

    def llm(prompt, model=None):
        captured["prompt"] = prompt
        return {"content": "答案 [1]，补充 [2]，越界 [9]",
                "prompt_tokens": 11, "completion_tokens": 7}

    answer, sources, usage = generate(
        "问题", [{"index": 1, "text": "甲"}, {"index": 2, "text": "乙"}], llm)

    assert answer == "答案 [1]，补充 [2]，越界 [9]"
    assert sources == [1, 2]
    assert "[1] 甲" in captured["prompt"]
    assert "[2] 乙" in captured["prompt"]
    assert "问题" in captured["prompt"]
    assert usage["prompt_tokens"] == 11
    assert usage["completion_tokens"] == 7
    assert usage["duration_ms"] >= 0


def test_generate_handles_empty_context():
    def llm(prompt, model=None):
        assert "(无可用资料)" in prompt
        return {"content": "根据提供的资料未找到相关内容",
                "prompt_tokens": 0, "completion_tokens": 0}

    answer, sources, _ = generate("问题", [], llm)
    assert answer == "根据提供的资料未找到相关内容"
    assert sources == []


def test_generate_degrades_when_llm_unavailable():
    def llm(prompt, model=None):
        raise RuntimeError("connection timeout")

    events = []
    answer, sources, usage = generate(
        "问题", [{"index": 1, "text": "甲"}], llm,
        log_event=lambda event_type, **fields: events.append((event_type, fields)),
        request_id="rid-4")

    assert answer == FALLBACK_ANSWER == "抱歉，生成服务暂时不可用"
    assert sources == []
    assert usage["prompt_tokens"] == 0
    assert usage["completion_tokens"] == 0
    assert events[0][0] == "generation_degraded"
    assert events[0][1]["request_id"] == "rid-4"


def test_generate_logs_human_readable_timing(caplog):
    def llm(prompt, model=None):
        return {"content": "答案 [1]", "prompt_tokens": 1, "completion_tokens": 1}

    with caplog.at_level(logging.INFO, logger="rag"):
        generate("问题", [{"index": 1, "text": "甲"}], llm)

    assert "Generator 耗时" in caplog.text
    assert "引用 1 处" in caplog.text
