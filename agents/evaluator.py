"""评估 Agent：逐块判断相关性（YES/NO），过滤不相关片段，避免噪声进入生成环节。

降级策略：评估模型超时/失败时跳过评估，直接放行全部检索片段。
"""
import logging
import time

from middleware.logging_config import log_timing

PROMPT = "请判断以下资料是否与问题相关，只回答YES或NO。\n问题：{q}\n资料：{doc}"


def _judge(call_generation, prompt: str, eval_model: str, fallback_model: str = None) -> str:
    """调评估模型；遇限流等异常时回退到 fallback_model（通常是生成模型）。"""
    try:
        return call_generation(prompt, model=eval_model)["content"]
    except Exception:
        if not fallback_model or fallback_model == eval_model:
            raise
        return call_generation(prompt, model=fallback_model)["content"]


def evaluate(question: str, docs: list, call_generation, eval_model: str,
             fallback_model: str = None, log_event=None, request_id: str = "") -> list:
    """
    对每个召回块调用便宜模型判断相关性，返回过滤后的块列表（保持原 index 编号）。
    任一判断失败（含回退仍失败）则整体降级：放行全部片段。
    """
    t0 = time.perf_counter()
    kept, dropped = [], []
    try:
        for d in docs:
            raw = _judge(call_generation, PROMPT.format(q=question, doc=d["text"]),
                         eval_model, fallback_model)
            if raw.strip().upper().startswith("YES"):
                kept.append(d)
            else:
                dropped.append({"index": d["index"], "verdict": raw.strip()[:20]})
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        log_timing("Evaluator", elapsed, 放行=f"{len(docs)} 条", 状态="评估降级")
        if log_event:
            log_event("evaluation_degraded", level=logging.WARNING,
                      request_id=request_id, model=eval_model,
                      input_chunks=len(docs),
                      error=type(exc).__name__, detail=str(exc)[:200])
        return list(docs)

    elapsed = time.perf_counter() - t0
    log_timing("Evaluator", elapsed, 保留=f"{len(kept)}/{len(docs)} 条")
    if log_event:
        log_event("evaluation", request_id=request_id,
                  model=eval_model,
                  input_chunks=len(docs), kept=[d["index"] for d in kept],
                  dropped=dropped,
                  duration_ms=round(elapsed * 1000, 1))
    return kept
