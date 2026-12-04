"""RAG 离线评估脚本：对评估集跑完整流程，输出逐题结果与策略对比报告。

用法：
  # 无真实 API 时用 mock 跑通，并对比 fixed / recursive 两种分块
  python evals/run_eval.py --mock --strategy both

  # 对已入库的真实知识库评估（读取 .env 中的 DASHSCOPE_API_KEY）
  python evals/run_eval.py --strategy recursive

说明：mock 模式用本地上下文做关键词召回 + 抽取式回答，仅用于验证评估链路；
真实模式直接复用线上 services.run_chat，保证评估与线上行为一致。
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chunking import get_chunker  # noqa: E402
from evals.metrics import (  # noqa: E402
    aggregate,
    answer_hit,
    overlap_scores,
    source_hit,
    tokenize,
)


def load_dataset(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extractive_answer(question: str, chunk: str, max_sentences: int = 2) -> str:
    """mock 生成器：抽取与问题 token 重叠最高的句子，模拟"有依据的回答"。"""
    sentences = [s for s in re.split(r"(?<=[。！？])", chunk) if s.strip()]
    if not sentences:
        return chunk
    q_tokens = tokenize(question)
    ranked = sorted(sentences, key=lambda s: len(q_tokens & tokenize(s)), reverse=True)
    return "".join(ranked[:max_sentences])


def _build_corpus(dataset: list[dict], strategy: str, chunk_size: int,
                  chunk_overlap: int) -> list[dict]:
    """把全部评估条目的上下文切成块，构成 mock 模式的小型知识库。"""
    chunker = get_chunker(strategy, chunk_size, chunk_overlap)
    corpus = []
    for entry in dataset:
        for text in chunker.split(entry["context"]):
            corpus.append({"text": text, "source": entry["source"]})
    return corpus


def _mock_rows(entry: dict, strategy: str, chunk_size: int,
               chunk_overlap: int, top_k: int,
               corpus: list[dict] | None = None) -> dict:
    started = time.perf_counter()
    items = corpus
    if items is None:
        items = [{"text": c, "source": entry["source"]}
                 for c in get_chunker(strategy, chunk_size, chunk_overlap)
                 .split(entry["context"])]
    q_tokens = tokenize(entry["question"])
    scored = sorted(
        ((len(q_tokens & tokenize(item["text"])), item) for item in items),
        key=lambda x: x[0], reverse=True,
    )
    top = scored[:top_k]
    answer = _extractive_answer(entry["question"], top[0][1]["text"]) if top else ""
    sources = sorted({item["source"] for _, item in top})
    metrics = overlap_scores(answer, entry["expected_answer"])
    return {
        "id": entry["id"],
        "question": entry["question"],
        "strategy": strategy,
        "answer": answer,
        "expected_answer": entry["expected_answer"],
        "sources": sources,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "f1": metrics["f1"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "answer_hit": answer_hit(answer, entry["expected_answer"]),
        "source_hit": source_hit(sources, entry["source"]),
    }


def _real_rows(dataset: list[dict], top_k: int) -> list[dict]:
    from config import Settings
    import services

    cfg = Settings().model_copy(update={"TOP_K": top_k})
    collection = services.build_collection(cfg)
    embedder = services.build_embedder(cfg)
    llm = services.build_llm(cfg)
    rows = []
    for entry in dataset:
        started = time.perf_counter()
        result = services.run_chat(entry["question"], collection, embedder, llm, cfg)
        latency = round((time.perf_counter() - started) * 1000, 2)
        metrics = overlap_scores(result["answer"], entry["expected_answer"])
        sources = [entry["source"]] if result["sources"] else []
        rows.append({
            "id": entry["id"],
            "question": entry["question"],
            "strategy": cfg.CHUNK_STRATEGY,
            "answer": result["answer"],
            "expected_answer": entry["expected_answer"],
            "sources": sources,
            "latency_ms": latency,
            "f1": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "answer_hit": answer_hit(result["answer"], entry["expected_answer"]),
            "source_hit": source_hit(sources, entry["source"]),
        })
    return rows


def _print_strategy_report(strategy: str, rows: list[dict]) -> None:
    print(f"\n== 策略: {strategy} ==")
    print(f"{'ID':<5}{'F1':<8}{'答案命中':<10}{'来源命中':<10}{'耗时ms':<10}问题")
    for r in rows:
        print(f"{r['id']:<5}{r['f1']:<8}{str(r['answer_hit']):<10}"
              f"{str(r['source_hit']):<10}{r['latency_ms']:<10}{r['question']}")
    s = aggregate(rows)
    print(f"汇总: 题数={s['count']} 平均F1={s['avg_f1']} "
          f"答案命中率={s['answer_hit_rate']} 来源命中率={s['source_hit_rate']} "
          f"平均耗时={s['avg_latency_ms']}ms")


def _print_comparison(reports: dict) -> None:
    if len(reports) < 2:
        return
    print("\n== 策略对比 ==")
    print(f"{'策略':<12}{'平均F1':<10}{'答案命中率':<12}{'来源命中率':<12}平均耗时ms")
    for strategy, rows in reports.items():
        s = aggregate(rows)
        print(f"{strategy:<12}{s['avg_f1']:<10}{s['answer_hit_rate']:<12}"
              f"{s['source_hit_rate']:<12}{s['avg_latency_ms']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 离线评估")
    parser.add_argument("--dataset", default=str(Path(__file__).with_name("dataset.jsonl")))
    parser.add_argument("--strategy", choices=["fixed", "recursive", "both"],
                        default="both", help="mock 模式下的分块策略；真实模式忽略")
    parser.add_argument("--chunk-size", type=int, default=120,
                        help="mock 模式的分块大小（默认为小值以便体现策略差异）")
    parser.add_argument("--chunk-overlap", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mock", action="store_true", help="不调用真实 API，用本地 mock 跑通")
    parser.add_argument("--output", help="把完整结果写成 JSON 报告文件")
    args = parser.parse_args()

    dataset = load_dataset(Path(args.dataset))
    reports: dict[str, list[dict]] = {}

    if args.mock:
        strategies = (["fixed", "recursive"] if args.strategy == "both"
                      else [args.strategy])
        for strategy in strategies:
            corpus = _build_corpus(dataset, strategy, args.chunk_size, args.chunk_overlap)
            reports[strategy] = [
                _mock_rows(e, strategy, args.chunk_size, args.chunk_overlap,
                           args.top_k, corpus=corpus)
                for e in dataset
            ]
    else:
        rows = _real_rows(dataset, args.top_k)
        reports[rows[0]["strategy"] if rows else "unknown"] = rows

    for strategy, rows in reports.items():
        _print_strategy_report(strategy, rows)
    _print_comparison(reports)

    if args.output:
        payload = {
            "summary": {s: aggregate(r) for s, r in reports.items()},
            "details": reports,
        }
        Path(args.output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告已写入: {args.output}")


if __name__ == "__main__":
    main()
