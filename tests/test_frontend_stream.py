"""前端流式客户端测试：SSE 解析与错误事件展示（不依赖 Gradio）。"""
import frontend_client as frontend


class FakeResponse:
    def __init__(self, lines=(), status_code=200, payload=None):
        self.lines = lines
        self.status_code = status_code
        self._payload = payload or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_lines(self):
        return iter(self.lines)

    def json(self):
        return self._payload


def test_parse_sse_lines_supports_named_events_and_plain_data():
    lines = [
        b"event: retrieval",
        b'data: {"chunks_found": 1}',
        b"",
        "event: delta",
        'data: {"content": "你"}',
        "",
        ": heartbeat",
        "",
        'data: {"plain": true}',
        "",
    ]

    assert frontend.parse_sse_lines(lines) == [
        ("retrieval", {"chunks_found": 1}),
        ("delta", {"content": "你"}),
        ("message", {"plain": True}),
    ]


def test_chat_message_streams_deltas_and_final_answer(monkeypatch):
    lines = [
        "event: retrieval", 'data: {"chunks_found": 1}', "",
        "event: delta", 'data: {"content": "你"}', "",
        "event: delta", 'data: {"content": "好"}', "",
        "event: done", 'data: {"answer": "你好", "sources": [1]}', "",
    ]
    monkeypatch.setattr(frontend.requests, "post",
                        lambda *a, **k: FakeResponse(lines))

    history = []
    outputs = list(frontend.chat_message("问题", history))

    assert outputs[0][0] == [("问题", "")]
    assert outputs[1][0][-1][1] == "你"
    assert outputs[2][0][-1][1] == "你好"
    assert outputs[-1][0] == [("问题", "你好\n\n参考片段：[1]")]
    assert history == []  # 不原地修改传入历史


def test_chat_message_shows_friendly_error_event(monkeypatch):
    lines = [
        "event: delta", 'data: {"content": "部分"}', "",
        "event: error", 'data: {"code": 3001, "msg": "生成服务暂时不可用"}', "",
    ]
    monkeypatch.setattr(frontend.requests, "post",
                        lambda *a, **k: FakeResponse(lines))

    outputs = list(frontend.chat_message("问题", []))

    assert outputs[-1][0][-1][1] == "抱歉，生成服务暂时不可用"


def test_chat_message_handles_connection_failure(monkeypatch):
    def broken_post(*args, **kwargs):
        raise frontend.requests.ConnectionError("network down")

    monkeypatch.setattr(frontend.requests, "post", broken_post)

    outputs = list(frontend.chat_message("问题", []))

    assert "无法连接后端服务" in outputs[-1][0][-1][1]


def test_chat_message_handles_http_error(monkeypatch):
    monkeypatch.setattr(
        frontend.requests, "post",
        lambda *a, **k: FakeResponse(status_code=429,
                                     payload={"code": 4001, "msg": "请求过于频繁"}))

    outputs = list(frontend.chat_message("问题", []))

    assert outputs[-1][0][-1][1] == "请求失败：请求过于频繁"
