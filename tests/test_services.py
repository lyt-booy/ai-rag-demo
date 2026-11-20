"""服务层边界测试：验证真实适配器在 mock 外部 HTTP 后可离线运行。"""
from unittest.mock import patch

from fastapi.testclient import TestClient

from application import create_app
from services import build_embedder, build_llm


def test_build_embedder_uses_mocked_dashscope(mock_embedding, settings):
    embed = build_embedder(settings)

    vectors = embed(["你好", "什么是RAG？"])

    assert vectors == [[0.1] * 8, [0.1] * 8]
    assert mock_embedding.call_count == 1


def test_build_llm_parses_mocked_response(mock_llm, settings):
    call_generation = build_llm(settings)

    result = call_generation("测试提示词")

    assert result == {"content": "这是模拟答案",
                      "prompt_tokens": 10, "completion_tokens": 5}
    _, kwargs = mock_llm.return_value.post.call_args
    assert kwargs["json"]["messages"][0]["content"] == "测试提示词"


def test_chat_pipeline_runs_without_real_api_calls(
        mock_embedding, mock_llm, settings, fake_collection):
    # 与 mock_embedding 的固定向量维度保持一致
    fake_collection.embeddings = [[0.1] * 8, [0.2] * 8]
    app = create_app(settings, collection=fake_collection)
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/chat", json={"question": "什么是RAG？"})

    assert response.status_code == 200
    assert response.json()["data"]["answer"] == "这是模拟答案"
    assert mock_embedding.called
    assert mock_llm.return_value.post.called


def test_embedding_timeout_returns_structured_error(settings, fake_collection):
    """模拟 API 超时：返回 502 + 错误码，且不含堆栈。"""
    with patch("dashscope.TextEmbedding.call", side_effect=TimeoutError("请求超时")):
        app = create_app(settings, collection=fake_collection)
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/chat", json={"question": "什么是RAG？"})

    assert response.status_code == 502
    body = response.json()
    assert body["code"] == 3001
    assert "请求超时" in body["msg"]
    assert "Traceback" not in response.text
