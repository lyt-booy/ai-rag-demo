"""流式生成 Agent：把生成结果逐段产出，降低用户感知首字延迟。

事件协议（供 API 层转为 SSE）：
  {"event": "delta", "data": {"content": "..."}}
  {"event": "done",  "data": {"answer": ..., "sources": [...], "duration_ms": ...}}
  {"event": "error", "data": {"code": 3001, "msg": "..."}}
"""
import logging
import re
import time

from agents.generator import FALLBACK_ANSWER, PROMPT
from middleware.logging_config import log_timing


def generate_stream(question: str, relevant: list, call_stream,
                    log_event=None, request_id: str = ""):
    """逐段产出生成事件；生成失败时产出 error 事件而不是抛异常。"""
    t0 = time.perf_counter()
    context = "\n".join(f"[{d['index']}] {d['text']}" for d in relevant) or "(无可用资料)"
    prompt = PROMPT.format(question=question, context=context)

    parts: list[str] = []
    try:
        for piece in call_stream(prompt):
            if not piece:
                continue
            parts.append(piece)
            yield {"event": "delta", "data": {"content": piece}}
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        log_timing("Generator(stream)", elapsed, 状态="流式生成降级")
        if log_event:
            log_event("generation_degraded", level=logging.WARNING,
                      request_id=request_id, stream=True,
                      error=type(exc).__name__, detail=str(exc)[:200],
                      duration_ms=round(elapsed * 1000, 1))
        yield {"event": "error",
               "data": {"code": 3001, "msg": FALLBACK_ANSWER}}
        return

    answer = "".join(parts)
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    valid_ids = {d["index"] for d in relevant}
    sources = [n for n in cited if n in valid_ids]

    elapsed = time.perf_counter() - t0
    log_timing("Generator(stream)", elapsed, 首字延迟="流式", 引用=f"{len(sources)} 处")
    if log_event:
        log_event("generation", request_id=request_id, stream=True,
                  sources=sources, answer_length=len(answer),
                  duration_ms=round(elapsed * 1000, 1))
    yield {"event": "done",
           "data": {"answer": answer, "sources": sources,
                    "duration_ms": round(elapsed * 1000, 1),
                    "request_id": request_id}}
