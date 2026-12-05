"""离线评估指标：中文友好的关键词命中、词重叠、拒答判定与汇总。

中文没有空格分词，这里用"字符二元组（bigram）"近似词；
英文/数字按单词切分。这样无需引入 jieba 等额外依赖。
"""
import re

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
LATIN_RE = re.compile(r"[a-zA-Z0-9_]+")

# 模型拒答时常见的表述（中英文）
REFUSAL_MARKERS = (
    "未找到相关内容", "未找到相关", "没有找到相关", "未找到",
    "资料中没有", "资料未提及", "未提及", "没有相关信息", "无相关信息",
    "无法回答", "无法根据", "不包含相关", "不知道", "抱歉",
    "not found", "no relevant", "cannot answer", "insufficient information",
)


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


def word_overlap(pred: str, ref: str) -> float:
    """词重叠率：参考答案 token 中被回答覆盖的比例（交集/参考答案，类 ROUGE 召回）。"""
    return overlap_scores(pred, ref)["recall"]


def keyword_hit(pred: str, ref: str, threshold: float = 0.6) -> bool:
    """命中判定：参考答案的关键词至少有 threshold 比例出现在回答中。"""
    return word_overlap(pred, ref) >= threshold


def is_refusal(answer: str) -> bool:
    """判断回答是否为拒答/未找到相关内容。"""
    text = (answer or "").strip().lower()
    return any(marker in text for marker in REFUSAL_MARKERS)


def summarize(rows: list[dict]) -> dict:
    """汇总指标：命中率与词重叠只看可回答题，拒答准确率只看无答案题。"""
    answerable = [r for r in rows if r["should_answer"]]
    unanswerable = [r for r in rows if not r["should_answer"]]
    return {
        "count": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "hit_rate": (round(sum(1 for r in answerable if r["hit"]) / len(answerable), 4)
                     if answerable else 0.0),
        "word_overlap": (round(sum(r["word_overlap"] for r in answerable) / len(answerable), 4)
                         if answerable else 0.0),
        "refusal_accuracy": (round(sum(1 for r in unanswerable if r["refused"]) / len(unanswerable), 4)
                             if unanswerable else 0.0),
        "avg_latency_ms": (round(sum(r["latency_ms"] for r in rows) / len(rows), 2)
                          if rows else 0.0),
    }
