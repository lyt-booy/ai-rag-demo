import json

import services
from errors import UpstreamError


def test_health_contract(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"status", "timestamp", "checks", "model"}
    assert body["status"] == "ok"
    assert body["checks"] == {"api": "ok", "chroma": "ok", "dashscope": "configured"}


def test_chat_success_contract(client):
    response = client.post("/chat", json={"question": "文档讲了什么？"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"choices", "answer", "sources", "agents", "timings", "request_id"}
    assert body["choices"][0]["message"]["content"] == body["answer"]
    assert body["sources"] == [1]
    assert body["agents"]["retrieval"] == {"chunks_found": 2, "scores": [1.0, 0.0]}
    assert body["agents"]["evaluation"] == {"model": "qwen-turbo", "kept": [1, 2], "dropped": 0}
    assert body["agents"]["generation"]["model"] == "qwen3.5-turbo"
    assert set(body["timings"]) == {"retrieval_ms", "evaluation_ms", "generation_ms", "total_ms"}
    assert len(body["request_id"]) == 8


def test_chat_validation_error_contract(client):
    response = client.post("/chat", json={"question": ""})

    assert response.status_code == 400
    body = response.json()
    assert body["code"] == 40001
    assert body["code_name"] == "INVALID_REQUEST"
    assert body["details"]["fields"][0]["field"] == "body.question"
    assert len(body["request_id"]) == 8
    assert "Traceback" not in response.text


def test_unknown_route_returns_structured_404(client):
    response = client.get("/not-exist")

    assert response.status_code == 404
    assert response.json()["code"] == 40401
    assert response.json()["code_name"] == "NOT_FOUND"


def test_upstream_error_is_mapped_to_502(make_client):
    def broken_llm(prompt, model=None):
        raise UpstreamError("模型限流")

    client = make_client(llm=broken_llm)
    response = client.post("/chat", json={"question": "q"})

    assert response.status_code == 502
    assert response.json()["code"] == 50201
    assert response.json()["code_name"] == "UPSTREAM_ERROR"


def test_unexpected_error_hides_internal_details(make_client):
    def broken_llm(prompt, model=None):
        raise RuntimeError("数据库密码是 secret")

    client = make_client(llm=broken_llm)
    response = client.post("/chat", json={"question": "q"})

    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 50000
    assert body["error"] == "服务内部错误，请稍后重试"
    assert "数据库密码" not in response.text
    assert "Traceback" not in response.text


def test_rate_limit_returns_429_contract(make_client):
    client = make_client(overrides={"RATE_LIMIT_PER_MIN": 1})

    assert client.post("/chat", json={"question": "q"}).status_code == 200
    response = client.post("/chat", json={"question": "q"})

    assert response.status_code == 429
    body = response.json()
    assert body["code"] == 42901
    assert body["details"]["rate_limit"] == 1
    assert body["request_id"]


def test_upload_too_large_is_rejected(make_client):
    client = make_client(overrides={"MAX_UPLOAD_BYTES": 8})
    response = client.post(
        "/upload", files={"file": ("a.pdf", b"0123456789", "application/pdf")})

    assert response.status_code == 413
    assert response.json()["code"] == 40002


def test_upload_invalid_pdf_is_rejected(client):
    response = client.post(
        "/upload", files={"file": ("a.pdf", b"not a pdf", "application/pdf")})

    assert response.status_code == 422
    assert response.json()["code"] == 40004


def test_upload_success_contract(make_client, fake_collection, monkeypatch):
    monkeypatch.setattr(services, "extract_pdf_text", lambda raw: ("abcdefghij", 2))
    client = make_client(collection=fake_collection)

    response = client.post(
        "/upload", files={"file": ("a.pdf", b"%PDF-fake", "application/pdf")})

    assert response.status_code == 200
    assert response.json() == {"msg": "上传成功", "chunks": 1, "chunk_count": 1}
    assert fake_collection.added[0]["documents"] == ["abcdefghij"]


def test_health_reports_unhealthy_without_leaking_details(make_client):
    class BrokenCollection:
        def count(self):
            raise RuntimeError("连接串 mysql://user:pass@host")

    client = make_client(collection=BrokenCollection())
    body = client.get("/health").json()

    assert body["status"] == "unhealthy"
    assert body["checks"]["chroma"] == "fail: RuntimeError"
    assert "mysql://" not in json.dumps(body, ensure_ascii=False)


def test_metrics_endpoint_contract(make_client):
    client = make_client(overrides={"RATE_LIMIT_PER_MIN": 1})
    client.post("/chat", json={"question": "q"})
    client.post("/chat", json={"question": "q"})

    body = client.get("/metrics").json()

    assert set(body) == {"uptime_seconds", "http", "stages", "errors"}
    assert body["http"]["total"] == 2
    assert body["http"]["by_path"] == {"/chat": 2}
    assert body["errors"]["by_code"] == {"42901": 1}
    assert body["stages"]["retrieval_ms"]["count"] == 1


def test_openapi_exposes_interface_contract(client):
    spec = client.get("/openapi.json").json()

    assert "/chat" in spec["paths"]
    assert "/upload" in spec["paths"]
    schemas = spec["components"]["schemas"]
    for name in ("ChatRequest", "ChatResponse", "UploadResponse", "ErrorResponse"):
        assert name in schemas
    assert "429" in spec["paths"]["/chat"]["post"]["responses"]
