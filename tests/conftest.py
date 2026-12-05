"""测试公共夹具：全部使用替身，不触发真实模型调用或向量库 IO。"""
import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# 测试不依赖真实 .env：在导入 config 前注入占位密钥
os.environ.setdefault("DASHSCOPE_API_KEY", "test-key")

from config import Settings  # noqa: E402


class FakeCollection:
    def __init__(self, documents=None, embeddings=None):
        self.documents = documents or []
        self.embeddings = embeddings or []
        self.added = []

    def query(self, query_embeddings, n_results, include):
        return {
            "documents": [self.documents[:n_results]],
            "embeddings": [self.embeddings[:n_results]],
            "distances": [[0.0] * min(n_results, len(self.documents))],
        }

    def count(self):
        return len(self.documents)

    def add(self, documents, embeddings, metadatas, ids):
        self.added.append({
            "documents": documents,
            "embeddings": embeddings,
            "metadatas": metadatas,
            "ids": ids,
        })


def make_embedder(vector=(1.0, 0.0)):
    def embed(texts):
        return [list(vector) for _ in texts]

    return embed


def make_llm(answer="根据资料 [1] 可知。", verdict="YES"):
    def call_generation(prompt, model=None):
        content = verdict if "只回答YES或NO" in prompt else answer
        return {"content": content, "prompt_tokens": 10, "completion_tokens": 5}

    return call_generation


def make_llm_stream(answer="根据资料 [1] 可知。"):
    """把答案拆成两段产出，模拟真实流式增量。"""
    def call_stream(prompt, model=None):
        mid = len(answer) // 2
        for piece in (answer[:mid], answer[mid:]):
            if piece:
                yield piece

    return call_stream


@pytest.fixture
def mock_embedding():
    """模拟 DashScope Embedding 返回固定向量，杜绝真实 HTTP 请求与计费。"""
    def _call(model, input):
        response = MagicMock()
        response.status_code = 200
        response.output = {"embeddings": [{"embedding": [0.1] * 8} for _ in input]}
        return response

    with patch("dashscope.TextEmbedding.call", side_effect=_call) as mock:
        yield mock


@pytest.fixture
def mock_llm():
    """模拟 LLM 返回固定文本，杜绝真实 HTTP 请求与计费。"""
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "choices": [{"message": {"content": "这是模拟答案"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    client = MagicMock()
    client.__enter__.return_value = client
    client.post.return_value = response

    with patch("services.httpx.Client", return_value=client) as mock:
        yield mock


@pytest.fixture
def settings(tmp_path):
    # 测试固定阈值 0.0：替身向量存在正交块，需要保留全部候选以覆盖多片段契约
    return Settings(
        _env_file=None,
        DASHSCOPE_API_KEY="test-key",
        LOG_DIR=str(tmp_path / "logs"),
        CHROMA_PATH=str(tmp_path / "chroma"),
        SIMILARITY_THRESHOLD=0.0,
    )


@pytest.fixture
def fake_collection():
    return FakeCollection(
        documents=["doc-a", "doc-b"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
    )


@pytest.fixture
def fake_embedder():
    return make_embedder()


@pytest.fixture
def fake_llm():
    return make_llm()


@pytest.fixture
def make_client(settings):
    """按需构造应用；支持覆盖配置或注入异常替身。"""
    def _make(*, collection=None, embedder=None, llm=None, llm_stream=None,
              overrides=None):
        from application import create_app

        cfg = settings.model_copy(update=overrides or {})
        app = create_app(
            cfg,
            collection=collection if collection is not None else FakeCollection(
                documents=["doc-a", "doc-b"],
                embeddings=[[1.0, 0.0], [0.0, 1.0]],
            ),
            embedder=embedder or make_embedder(),
            llm=llm or make_llm(),
            llm_stream=llm_stream or make_llm_stream(),
        )
        return TestClient(app, raise_server_exceptions=False)

    return _make


@pytest.fixture
def client(make_client):
    return make_client()
