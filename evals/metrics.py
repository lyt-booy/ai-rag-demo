"""离线评估指标：中文友好的词重叠与命中判定。

中文没有空格分词，这里用"字符二元组（bigram）"近似词；
英文/数字按单词切分。这样无需引入 jieba 等额外依赖。
"""
import re

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
LATIN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> set[str]:
    """把文本转为 token 集合：英文单词 + 中文字符 bigram。"""
    text = (text or "").lower()
    tokens = set(LATIN_RE.findall(text))
    for seq in CJK_RE.findall(text):
        if len(seq) == 1:
            tokens.add(seq)
        else:
            tokens.update(seq[i:i + 2] for i in range(len(seq) - 1))
    return tokens


def overlap_scores(pred: str, ref: str) -> dict:
    """预测答案与参考答案的 token 覆盖率：precision / recall / f1。"""
    p, r = tokenize(pred), tokenize(ref)
    if not p or not r:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    inter = len(p & r)
    precision = inter / len(p)
    recall = inter / len(r)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)}


def answer_hit(pred: str, ref: str, threshold: float = 0.6) -> bool:
    """答案命中：参考答案的 token 至少被覆盖 threshold 比例。"""
    return overlap_scores(pred, ref)["recall"] >= threshold


def source_hit(retrieved_sources: list, expected_source: str) -> bool:
    """来源命中：期望文档出现在召回来源中。"""
    return bool(expected_source) and expected_source in set(retrieved_sources or [])


def aggregate(rows: list) -> dict:
    """对逐题结果求平均，输出可直接写进对比报告的汇总指标。"""
    if not rows:
        return {"count": 0, "avg_f1": 0.0, "answer_hit_rate": 0.0,
                "source_hit_rate": 0.0, "avg_latency_ms": 0.0}
    n = len(rows)
    return {
        "count": n,
        "avg_f1": round(sum(r["f1"] for r in rows) / n, 4),
        "answer_hit_rate": round(sum(1 for r in rows if r["answer_hit"]) / n, 4),
        "source_hit_rate": round(sum(1 for r in rows if r["source_hit"]) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 2),
    }
