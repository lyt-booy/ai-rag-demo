from agents.generator import generate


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
