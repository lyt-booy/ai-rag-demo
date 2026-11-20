import json
from pathlib import Path

import services
from errors import UpstreamError


def test_health_contract(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"code", "msg", "data"}
    assert body["code"] == 0
    assert body["msg"] == "success"
    assert body["data"]["status"] == "ok"
    assert body["data"]["checks"] == {
        "api": "ok", "chroma": "ok", "dashscope": "configured",
    }


def test_chat_success_contract(client):
    response = client.post("/chat", json={"question": "文档讲了什么？"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"code", "msg", "data"}
    assert body["code"] == 0

    data = body["data"]
    assert set(data) == {"choices", "answer", "sources", "agents", "timings", "request_id"}
    assert data["choices"][0]["message"]["content"] == data["answer"]
    assert data["sources"] == [1]
    assert data["agents"]["retrieval"] == {"chunks_found": 2, "scores": [1.0, 0.0]}
    assert data["agents"]["evaluation"] == {"model": "qwen-turbo", "kept": [1, 2], "dropped": 0}
    assert data["agents"]["generation"]["model"] == "qwen3.5-turbo"
    assert set(data["timings"]) == {"retrieval_ms", "evaluation_ms", "generation_ms", "total_ms"}
    assert len(data["request_id"]) == 8


def test_chat_validation_error_contract(client):
    response = client.post("/chat", json={"question": ""})

    assert response.status_code == 400
    body = response.json()
    assert body["code"] == 1000
    assert body["msg"] == "请求参数校验失败"
    assert body["data"]["details"]["fields"][0]["field"] == "body.question"
    assert len(body["data"]["request_id"]) == 8
    assert "Traceback" not in response.text


def test_unknown_route_returns_structured_404(client):
    response = client.get("/not-exist")

    assert response.status_code == 404
    body = response.json()
    assert body["code"] == 1000
    assert body["msg"] == "接口不存在"


def test_llm_failure_degrades_to_friendly_answer(make_client):
    def broken_llm(prompt, model=None):
        raise UpstreamError("模型限流")

    client = make_client(llm=broken_llm)
    response = client.post("/chat", json={"question": "q"})

    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["data"]["answer"] == "抱歉，生成服务暂时不可用"
    assert body["data"]["sources"] == []
    assert body["data"]["agents"]["retrieval"]["chunks_found"] == 2


def test_network_failure_returns_structured_error(make_client):
    def broken_embedder(texts):
        raise UpstreamError("无法连接 DashScope")

    client = make_client(embedder=broken_embedder)
    response = client.post("/chat", json={"question": "q"})

    assert response.status_code == 502
    body = response.json()
    assert body["code"] == 3001
    assert body["msg"] == "无法连接 DashScope"
    assert "Traceback" not in response.text


def test_chroma_failure_degrades_to_empty_retrieval(make_client):
    class BrokenCollection:
        def count(self):
            return 0

        def query(self, **kwargs):
            raise RuntimeError("chroma connection refused")

    client = make_client(collection=BrokenCollection())
    response = client.post("/chat", json={"question": "q"})

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["agents"]["retrieval"]["chunks_found"] == 0
    assert body["data"]["agents"]["evaluation"]["dropped"] == 0


def test_unexpected_error_hides_internal_details(make_client):
    def broken_embedder(texts):
        raise RuntimeError("数据库密码是 secret")

    client = make_client(embedder=broken_embedder)
    response = client.post("/chat", json={"question": "q"})

    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 3001
    assert body["msg"] == "服务内部错误，请稍后重试"
    assert "数据库密码" not in response.text
    assert "Traceback" not in response.text


def test_rate_limit_returns_429_contract(make_client):
    client = make_client(overrides={"RATE_LIMIT_PER_MIN": 1})

    assert client.post("/chat", json={"question": "q"}).status_code == 200
    response = client.post("/chat", json={"question": "q"})

    assert response.status_code == 429
    body = response.json()
    assert body["code"] == 4001
    assert body["data"]["details"]["rate_limit"] == 1
    assert body["data"]["request_id"]


def test_upload_too_large_is_rejected(make_client):
    client = make_client(overrides={"MAX_UPLOAD_BYTES": 8})
    response = client.post(
        "/upload", files={"file": ("a.pdf", b"0123456789", "application/pdf")})

    assert response.status_code == 413
    assert response.json()["code"] == 1002


def test_upload_invalid_pdf_is_rejected(client):
    response = client.post(
        "/upload", files={"file": ("a.pdf", b"not a pdf", "application/pdf")})

    assert response.status_code == 422
    assert response.json()["code"] == 1001


def test_upload_success_contract(make_client, fake_collection, monkeypatch):
    monkeypatch.setattr(services, "extract_pdf_text", lambda raw: ("abcdefghij", 2))
    client = make_client(collection=fake_collection)

    response = client.post(
        "/upload", files={"file": ("a.pdf", b"%PDF-fake", "application/pdf")})

    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["data"] == {"msg": "上传成功", "chunk_count": 1}
    assert fake_collection.added[0]["documents"] == ["abcdefghij"]


def test_health_reports_unhealthy_without_leaking_details(make_client):
    class BrokenCollection:
        def count(self):
            raise RuntimeError("连接串 mysql://user:pass@host")

    client = make_client(collection=BrokenCollection())
    body = client.get("/health").json()

    assert body["code"] == 0
    assert body["data"]["status"] == "unhealthy"
    assert body["data"]["checks"]["chroma"] == "fail: RuntimeError"
    assert "mysql://" not in json.dumps(body, ensure_ascii=False)


def test_metrics_endpoint_contract(make_client):
    client = make_client(overrides={"RATE_LIMIT_PER_MIN": 1})
    client.post("/chat", json={"question": "q"})
    client.post("/chat", json={"question": "q"})

    body = client.get("/metrics").json()

    assert body["code"] == 0
    data = body["data"]
    assert set(data) == {"uptime_seconds", "http", "stages", "errors"}
    assert data["http"]["total"] == 2
    assert data["http"]["by_path"] == {"/chat": 2}
    assert data["errors"]["by_code"] == {"4001": 1}
    assert data["stages"]["retrieval_ms"]["count"] == 1


def test_chat_logs_each_agent_and_total_duration(make_client, settings):
    client = make_client()
    assert client.post("/chat", json={"question": "q"}).status_code == 200

    log_text = (Path(settings.LOG_DIR) / "app.log").read_text(encoding="utf-8")
    for label in ("Retriever 耗时", "Evaluator 耗时", "Generator 耗时", "Chat 总耗时"):
        assert label in log_text


def test_openapi_exposes_interface_contract(client):
    spec = client.get("/openapi.json").json()

    assert "/chat" in spec["paths"]
    assert "/upload" in spec["paths"]
    schemas = spec["components"]["schemas"]
    for name in ("APIResponse", "ChatRequest"):
        assert name in schemas
    assert schemas["ChatRequest"]["properties"]["question"]["examples"] == ["什么是RAG？"]

    chat_200 = spec["paths"]["/chat"]["post"]["responses"]["200"]["content"]["application/json"]
    assert chat_200["schema"]["$ref"].endswith("/APIResponse")
    assert "429" in spec["paths"]["/chat"]["post"]["responses"]
