"""检索 Agent：向量召回 top-k + 余弦相似度二次重排序。"""
import time

import numpy as np


def _cosine(a: list, b: list) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-9
    return float(np.dot(a, b) / denom)


def retrieve(question: str, col, get_embedding, top_k: int = 5,
             log_event=None, request_id: str = "") -> list:
    """
    返回 [{'index': i, 'text': str, 'score': float}, ...]，按余弦相似度降序。
    流程：问题向量化 → ChromaDB 召回 top_k → 用问题向量与每块向量算余弦相似度重排序。
    """
    t0 = time.time()
    q_vec = get_embedding(question)
    res = col.query(
        query_embeddings=[q_vec],
        n_results=top_k,
        include=["documents", "embeddings", "distances"],
    )
    docs = res["documents"][0] if res and res.get("documents") else []
    embs = res["embeddings"][0] if res and res.get("embeddings") is not None else []

    # 重排序：余弦相似度二次排序（Chroma 默认按距离，这里显式用相似度重排）
    ranked = [
        {"index": i + 1, "text": d,
         "score": round(_cosine(q_vec, embs[i]), 4) if i < len(embs) else 0.0}
        for i, d in enumerate(docs)
    ]
    ranked.sort(key=lambda x: x["score"], reverse=True)
    # 重排后重新编号，供生成环节引用
    for i, item in enumerate(ranked):
        item["index"] = i + 1

    if log_event:
        log_event("retrieval", request_id=request_id, query=question,
                  chunks_found=len(ranked),
                  scores=[x["score"] for x in ranked],
                  duration_ms=round((time.time() - t0) * 1000, 1))
    return ranked
