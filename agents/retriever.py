"""检索 Agent：向量召回 top-k + 余弦相似度二次重排序。

降级策略：向量库不可用时返回空列表，让上层继续走"无资料"分支，
不把 ChromaDB 的连接异常抛给 API 层。
"""
import logging
import time

import numpy as np

from middleware.logging_config import log_timing


def _cosine(a: list, b: list) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-9
    return float(np.dot(a, b) / denom)


def retrieve(question: str, col, get_embedding, top_k: int = 5,
             min_score: float = -1.0, metric: str = "cosine",
             log_event=None, request_id: str = "") -> list:
    """
    返回 [{'index', 'text', 'score', 'distance'}, ...]，按余弦相似度降序。
    流程：问题向量化 → Chroma 召回 top_k（带 distances）→ 余弦重排序 → 阈值过滤。

    min_score 为相似度下限（默认 -1.0 不过滤），低于该值的块直接丢弃；
    过滤后重新编号，保证引用编号连续。
    score 统一用余弦相似度计算，避免历史集合距离空间不一致导致阈值语义漂移；
    distance 保留 Chroma 原始距离，供日志分析与不同度量对比。

    向量化失败（网络/模型异常）向上抛出，由 API 层转为结构化错误；
    ChromaDB 查询失败则降级为空列表。
    """
    t0 = time.perf_counter()
    q_vec = get_embedding(question)

    try:
        res = col.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            include=["documents", "embeddings", "distances"],
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        log_timing("Retriever", elapsed, 召回="0 条（向量库降级）")
        if log_event:
            log_event("retrieval_degraded", level=logging.WARNING,
                      request_id=request_id, query=question,
                      error=type(exc).__name__, detail=str(exc)[:200])
        return []

    docs = res["documents"][0] if res and res.get("documents") else []
    embs = res["embeddings"][0] if res and res.get("embeddings") is not None else []
    dists = res["distances"][0] if res and res.get("distances") is not None else []

    # 重排序：统一用余弦相似度二次排序，distance 保留原值供分析
    ranked = [
        {"index": i + 1, "text": d,
         "score": round(_cosine(q_vec, embs[i]), 4) if i < len(embs) else 0.0,
         "distance": round(float(dists[i]), 4) if i < len(dists) else None}
        for i, d in enumerate(docs)
    ]
    ranked.sort(key=lambda x: x["score"], reverse=True)
    # 相似度阈值过滤：低质量块不进入下游，减少噪声与生成成本
    if min_score > -1.0:
        ranked = [x for x in ranked if x["score"] >= min_score]
    # 重排后重新编号，供生成环节引用
    for i, item in enumerate(ranked):
        item["index"] = i + 1

    elapsed = time.perf_counter() - t0
    log_timing("Retriever", elapsed,
               召回=f"{len(ranked)} 条" + (f"（阈值 {min_score}）" if min_score > -1.0 else ""))
    if log_event:
        log_event("retrieval", request_id=request_id, query=question,
                  metric=metric, threshold=min_score,
                  chunks_found=len(ranked),
                  scores=[x["score"] for x in ranked],
                  chunks=[{"index": x["index"], "score": x["score"],
                           "distance": x["distance"]} for x in ranked],
                  duration_ms=round(elapsed * 1000, 1))
    return ranked
