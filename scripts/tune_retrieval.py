"""检索参数扫描：同一组问题对比 TOP_K 与相似度阈值的召回效果。

用法：
  # 离线 mock：不需要真实 API / 向量库
  python scripts/tune_retrieval.py --mock

  # 真实模式：对已入库知识库检索，并用 Evaluator 判定相关性
  python scripts/tune_retrieval.py

输出：每个 (TOP_K, 阈值) 组合的平均召回片段数、有召回题目数、Evaluator 通过率；
      以及无关问题在阈值提高后的召回下降情况。
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.metrics import tokenize  # noqa: E402
from evals.run_eval import _build_corpus, load_dataset  # noqa: E402

TOP_KS = (2, 4, 6)
THRESHOLDS = (0.0, 0.3, 0.5)
MAX_K = max(TOP_KS)
MOCK_JUDGE_THRESHOLD = 0.2
IRRELEVANT_QUESTIONS = [
    "今天天气怎么样？",
    "如何做红烧肉？",
    "推荐一部好看的科幻电影。",
]


def _idf_table(tokenized: list[set[str]]) -> tuple[dict, float]:
    n = len(tokenized)
    df = Counter(tok for tokens in tokenized for tok in tokens)
    unseen = math.log(1 + n) + 1
    return {tok: math.log((1 + n) / (1 + count)) + 1
            for tok, count in df.items()}, unseen


def _mock_score(q_tokens: set[str], chunk_tokens: set[str],
                idf: dict, unseen: float) -> float:
    """IDF 加权关键词覆盖率：问题词权重中被块覆盖的比例，取值 0~1。"""
    denom = sum(idf.get(t, unseen) for t in q_tokens)
    if not denom:
        return 0.0
    matched = sum(idf.get(t, unseen) for t in (q_tokens & chunk_tokens))
    return round(matched / denom, 4)


def _mock_cases(questions: list[str], dataset: list[dict],
                strategy: str, chunk_size: int, chunk_overlap: int) -> list[dict]:
    corpus = _build_corpus(dataset, strategy, chunk_size, chunk_overlap)
    tokenized = [tokenize(item["text"]) for item in corpus]
    idf, unseen = _idf_table(tokenized)

    cases = []
    for question in questions:
        q_tokens = tokenize(question)
        scored = []
        for item, toks in zip(corpus, tokenized):
            score = _mock_score(q_tokens, toks, idf, unseen)
            scored.append({**item, "score": score,
                           "relevant": score >= MOCK_JUDGE_THRESHOLD})
        scored.sort(key=lambda x: x["score"], reverse=True)
        cases.append({"question": question, "docs": scored[:MAX_K]})
    return cases


def _real_cases(questions: list[str]) -> list[dict]:
    from agents.evaluator import evaluate
    from config import Settings
    import services

    cfg = Settings().model_copy(
        update={"TOP_K": MAX_K, "SIMILARITY_THRESHOLD": -1.0})
    collection = services.build_collection(cfg)
    embedder = services.build_embedder(cfg)
    llm = services.build_llm(cfg)

    cases = []
    for question in questions:
        docs = services.retrieve_docs(question, collection, embedder, cfg)
        kept = {d["index"] for d in evaluate(
            question, docs, llm, cfg.EVALUATOR_MODEL,
            fallback_model=cfg.GENERATOR_MODEL)}
        cases.append({
            "question": question,
            "docs": [{"score": d["score"], "relevant": d["index"] in kept,
                      "source": "retrieved", "text": d["text"]} for d in docs],
        })
    return cases


def simulate(cases: list[dict]) -> list[dict]:
    """按 TOP_K × 阈值模拟过滤，统计召回数量与 Evaluator 通过率。"""
    rows = []
    for k in TOP_KS:
        for threshold in THRESHOLDS:
            retrieved = passed = questions_with_hits = 0
            for case in cases:
                subset = [d for d in case["docs"][:k] if d["score"] >= threshold]
                retrieved += len(subset)
                passed += sum(1 for d in subset if d["relevant"])
                questions_with_hits += 1 if subset else 0
            rows.append({
                "top_k": k,
                "threshold": threshold,
                "questions": len(cases),
                "avg_retrieved": round(retrieved / len(cases), 2) if cases else 0.0,
                "questions_with_hits": questions_with_hits,
                "evaluator_pass_rate": (round(passed / retrieved, 4)
                                       if retrieved else 0.0),
            })
    return rows


def print_table(title: str, rows: list[dict]) -> None:
    print(f"\n== {title} ==")
    print(f"{'TOP_K':<8}{'阈值':<8}{'题目数':<8}{'平均召回':<10}"
          f"{'有召回题目':<12}Evaluator通过率")
    for row in rows:
        print(f"{row['top_k']:<8}{row['threshold']:<8}{row['questions']:<8}"
              f"{row['avg_retrieved']:<10}{row['questions_with_hits']:<12}"
              f"{row['evaluator_pass_rate']}")


def print_score_samples(cases: list[dict], limit: int = 2) -> None:
    print("\n== 片段分数示例（最高 6 条候选，阈值 0）==")
    for case in cases[:limit]:
        print(f"[{case['question']}]")
        if not case["docs"]:
            print("  (无召回)")
        for i, doc in enumerate(case["docs"], 1):
            preview = doc.get("text", "")[:30].replace("\n", " ")
            print(f"  {i}. score={doc['score']:<7} relevant={doc['relevant']} "
                  f"text={preview}")


def main() -> None:
    parser = argparse.ArgumentParser(description="检索参数扫描")
    parser.add_argument("--dataset", default=str(Path(ROOT) / "evals" / "dataset.jsonl"))
    parser.add_argument("--strategy", choices=["fixed", "recursive"], default="recursive")
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--chunk-overlap", type=int, default=20)
    parser.add_argument("--mock", action="store_true",
                        help="不调用真实 API / 向量库，用本地语料模拟")
    parser.add_argument("--output", help="把完整结果写成 JSON 报告")
    args = parser.parse_args()

    dataset = load_dataset(Path(args.dataset))
    questions = [entry["question"] for entry in dataset]

    if args.mock:
        related = _mock_cases(questions, dataset, args.strategy,
                              args.chunk_size, args.chunk_overlap)
        unrelated = _mock_cases(IRRELEVANT_QUESTIONS, dataset, args.strategy,
                                args.chunk_size, args.chunk_overlap)
    else:
        related = _real_cases(questions)
        unrelated = _real_cases(IRRELEVANT_QUESTIONS)

    related_rows = simulate(related)
    unrelated_rows = simulate(unrelated)
    print_table("相关问题：TOP_K × 阈值", related_rows)
    print_table("无关问题：阈值提高后召回下降", unrelated_rows)
    print_score_samples(related[:1] + unrelated[:1], limit=2)

    if args.output:
        Path(args.output).write_text(json.dumps({
            "related": related_rows,
            "unrelated": unrelated_rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告已写入: {args.output}")


if __name__ == "__main__":
    main()
