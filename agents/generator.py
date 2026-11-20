"""生成 Agent：组装 RAG Prompt → 生成答案 → 提取引用片段编号（来源可追溯）。

降级策略：生成模型不可用（超时/非 200）时返回固定友好提示，不抛异常。
"""
import logging
import re
import time

from middleware.logging_config import log_timing

PROMPT = """你是知识库问答助手。请只根据下面的资料回答用户问题。

用户问题: {question}

资料:
{context}

要求:
- 只根据资料内容回答，不要编造
- 在回答中用 [编号] 标注你引用的资料，例如 [1]、[2]
- 如果资料中没有相关信息，明确回答"根据提供的资料未找到相关内容"
- 回答要准确、简洁、有条理"""

FALLBACK_ANSWER = "抱歉，生成服务暂时不可用"


def generate(question: str, relevant: list, call_generation,
             log_event=None, request_id: str = "") -> tuple:
    """
    返回 (answer, sources, usage)。
    sources 为回答中实际引用的资料编号列表；无引用时为 []。
    """
    t0 = time.perf_counter()
    context = "\n".join(f"[{d['index']}] {d['text']}" for d in relevant) or "(无可用资料)"

    try:
        r = call_generation(PROMPT.format(question=question, context=context))
        answer = r["content"]
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        log_timing("Generator", elapsed, 状态="生成降级")
        if log_event:
            log_event("generation_degraded", level=logging.WARNING,
                      request_id=request_id,
                      error=type(exc).__name__, detail=str(exc)[:200],
                      duration_ms=round(elapsed * 1000, 1))
        return FALLBACK_ANSWER, [], {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "duration_ms": round(elapsed * 1000, 1),
        }

    # 从回答中解析 [n] 引用，映射回资料编号
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    valid_ids = {d["index"] for d in relevant}
    sources = [n for n in cited if n in valid_ids]

    elapsed = time.perf_counter() - t0
    log_timing("Generator", elapsed, 引用=f"{len(sources)} 处")
    if log_event:
        log_event("generation", request_id=request_id,
                  sources=sources,
                  prompt_tokens=r["prompt_tokens"],
                  completion_tokens=r["completion_tokens"],
                  duration_ms=round(elapsed * 1000, 1))
    return answer, sources, {
        "prompt_tokens": r["prompt_tokens"],
        "completion_tokens": r["completion_tokens"],
        "duration_ms": round(elapsed * 1000, 1),
    }
