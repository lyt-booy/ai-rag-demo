"""前端流式客户端：SSE 解析与逐段生成逻辑（不依赖 Gradio，便于测试与复用）。"""
import json
import os

import requests

# API后端地址（Docker Compose网络中使用服务名）
API_BASE_URL = os.getenv("API_BASE_URL", "http://backend:8000")
# (连接超时, 读取超时)：流式响应可能持续较久，读超时放宽
STREAM_TIMEOUT = (5, 120)


def _decode_line(line) -> str:
    if isinstance(line, bytes):
        return line.decode("utf-8", errors="replace")
    return line


def iter_sse(lines):
    """逐行解析 SSE，产出 (event, data)。

    服务端协议：event: delta / done / error，data 为 JSON。
    空行表示一个事件结束；多行 data 会拼接后再解析。
    """
    event = None
    data_lines = []

    def build():
        raw = "\n".join(data_lines).strip()
        try:
            data = json.loads(raw) if raw else {}
        except ValueError:
            data = {"raw": raw}
        return event or "message", data

    for line in lines:
        line = _decode_line(line).rstrip("\r\n")
        if not line:
            if event is not None or data_lines:
                yield build()
            event, data_lines = None, []
        elif line.startswith(":"):
            continue  # SSE 注释/心跳
        elif line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].strip())

    if event is not None or data_lines:
        yield build()


def parse_sse_lines(lines) -> list:
    """解析完整 SSE 文本（便于单元测试与离线回放）。"""
    return list(iter_sse(lines))


def chat_message(question, history):
    """生成器式问答：逐段 yield 对话记录，前端实时展示流式文字。"""
    question = (question or "").strip()
    base = list(history or [])
    if not question:
        yield base, ""
        return

    answer = ""
    yield base + [(question, "")], ""

    try:
        with requests.post(
            f"{API_BASE_URL}/chat/stream",
            json={"question": question},
            headers={"Content-Type": "application/json",
                     "Accept": "text/event-stream"},
            stream=True,
            timeout=STREAM_TIMEOUT,
        ) as resp:
            if resp.status_code >= 400:
                try:
                    result = resp.json()
                except ValueError:
                    result = {}
                msg = result.get("msg") or f"HTTP {resp.status_code}"
                yield base + [(question, f"请求失败：{msg}")], ""
                return

            for event, data in iter_sse(resp.iter_lines()):
                if event == "delta":
                    answer += data.get("content", "")
                    yield base + [(question, answer)], ""
                elif event == "error":
                    # 后端已发送结构化 error 事件：展示友好提示而不是断开
                    msg = data.get("msg") or "生成服务暂时不可用，请稍后重试"
                    yield base + [(question, f"抱歉，{msg}")], ""
                    return
                elif event == "done":
                    answer = data.get("answer") or answer
                    sources = data.get("sources") or []
                    if sources:
                        answer += f"\n\n参考片段：{sources}"
                    yield base + [(question, answer)], ""
                    return

        if not answer:
            yield base + [(question, "未收到有效回答")], ""
    except requests.RequestException:
        # 网络中断/后端不可达：同样给出友好提示，不把堆栈抛到界面
        yield base + [(question, "请求失败：无法连接后端服务，请稍后重试")], ""
