"""流式问答接口测试：SSE 事件协议与失败降级。"""
import json

from errors import UpstreamError


def parse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if event:
            events.append((event, data))
    return events


def test_stream_returns_retrieval_deltas_and_done(client):
    response = client.post("/chat/stream", json={"question": "文档讲了什么？"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-request-id"]

    events = parse_events(response.text)
    names = [name for name, _ in events]
    assert names[0] == "retrieval"
    assert names.count("delta") == 2
    assert names[-1] == "done"

    retrieval = events[0][1]
    assert retrieval["chunks_found"] == 2
    assert retrieval["scores"] == [1.0, 0.0]

    done = events[-1][1]
    assert done["answer"] == "根据资料 [1] 可知。"
    assert done["sources"] == [1]
    assert len(done["request_id"]) == 8
    assert "".join(data["content"] for name, data in events if name == "delta") == done["answer"]


def test_stream_degrades_when_generation_fails(make_client):
    def broken_stream(prompt, model=None):
        raise UpstreamError("模型限流")
        yield  # pragma: no cover

    client = make_client(llm_stream=broken_stream)
    events = parse_events(client.post("/chat/stream", json={"question": "q"}).text)

    assert events[-1][0] == "error"
    assert events[-1][1] == {"code": 3001, "msg": "抱歉，生成服务暂时不可用"}


def test_stream_reports_retrieval_failure_as_error_event(make_client):
    def broken_embedder(texts):
        raise UpstreamError("无法连接 DashScope")

    client = make_client(embedder=broken_embedder)
    events = parse_events(client.post("/chat/stream", json={"question": "q"}).text)

    assert events == [("error", {"code": 3001, "msg": "检索服务暂时不可用"})]


def test_stream_shares_rate_limit_with_chat(make_client):
    client = make_client(overrides={"RATE_LIMIT_PER_MIN": 1})

    assert client.post("/chat/stream", json={"question": "q"}).status_code == 200
    response = client.post("/chat/stream", json={"question": "q"})

    assert response.status_code == 429
    assert response.json()["code"] == 4001
