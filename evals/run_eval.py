"""RAG 离线评估：遍历评估集，汇总指标并生成 Markdown 报告。

用法：
  # 默认 mock 模式：无需真实 API，自动对比 fixed / recursive 分块
  python evals/run_eval.py

  # 只看某一种分块策略
  python evals/run_eval.py --strategy recursive

  # 对真实知识库评估（读取 .env，调用 /chat 同款流水线）
  python evals/run_eval.py --real

默认报告写入 evals/report.md，可用 --output 指定路径。
mock 模式用本地语料做关键词召回 + 抽取式回答，仅用于验证评估链路与配置对比。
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
    is_refusal,
    keyword_hit,
    summarize,
    tokenize,
    word_overlap,
)

REFUSAL_ANSWER = "根据提供的资料未找到相关内容"
MOCK_ANSWER_THRESHOLD = 0.3


def load_dataset(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_corpus(dataset: list[dict], strategy: str, chunk_size: int,
                  chunk_overlap: int) -> list[dict]:
    """把可回答条目的上下文切成块，构成 mock 模式的小型知识库。"""
    chunker = get_chunker(strategy, chunk_size, chunk_overlap)
    corpus = []
    for entry in dataset:
        context = entry.get("context")
        if not context:
            continue
        for text in chunker.split(context):
            corpus.append({"text": text, "source_doc": entry.get("source_doc", "")})
    return corpus


def _extractive_answer(question: str, chunk: str, max_sentences: int = 2) -> str:
    """mock 生成器：抽取与问题 token 重叠最高的句子。"""
    sentences = [s for s in re.split(r"(?<=[。！？])", chunk) if s.strip()]
    if not sentences:
        return chunk
    q_tokens = tokenize(question)
    ranked = sorted(sentences, key=lambda s: len(q_tokens & tokenize(s)), reverse=True)
    return "".join(ranked[:max_sentences])


def _mock_rows(entry: dict, strategy: str, chunk_size: int, chunk_overlap: int,
               top_k: int, corpus: list[dict], index: int = 0) -> dict:
    started = time.perf_counter()
    q_tokens = tokenize(entry["question"])
    scored = []
    for item in corpus:
        chunk_tokens = tokenize(item["text"])
        score = len(q_tokens & chunk_tokens) / len(q_tokens) if q_tokens else 0.0
        scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_k]

    if (not entry["should_answer"] or not top
            or top[0][0] < MOCK_ANSWER_THRESHOLD):
        answer = REFUSAL_ANSWER
    else:
        answer = _extractive_answer(entry["question"], top[0][1]["text"])

    should_answer = bool(entry["should_answer"])
    return {
        "index": index,
        "strategy": strategy,
        "question": entry["question"],
        "should_answer": should_answer,
        "expected_answer": entry["expected_answer"],
        "answer": answer,
        "hit": keyword_hit(answer, entry["expected_answer"]) if should_answer else None,
        "word_overlap": word_overlap(answer, entry["expected_answer"]) if should_answer else None,
        "refused": is_refusal(answer),
        "sources": [item["source_doc"] for _, item in top],
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def _real_rows(dataset: list[dict], top_k: int) -> list[dict]:
    from config import Settings
    import services

    cfg = Settings().model_copy(update={"TOP_K": top_k})
    collection = services.build_collection(cfg)
    embedder = services.build_embedder(cfg)
    llm = services.build_llm(cfg)

    rows = []
    for index, entry in enumerate(dataset, 1):
        started = time.perf_counter()
        result = services.run_chat(entry["question"], collection, embedder, llm, cfg)
        latency = round((time.perf_counter() - started) * 1000, 2)
        answer = result["answer"]
        should_answer = bool(entry["should_answer"])
        rows.append({
            "index": index,
            "strategy": cfg.CHUNK_STRATEGY,
            "question": entry["question"],
            "should_answer": should_answer,
            "expected_answer": entry["expected_answer"],
            "answer": answer,
            "hit": keyword_hit(answer, entry["expected_answer"]) if should_answer else None,
            "word_overlap": word_overlap(answer, entry["expected_answer"]) if should_answer else None,
            "refused": is_refusal(answer),
            "sources": result["sources"],
            "latency_ms": latency,
        })
    return rows


def _cell(value) -> str:
    text = str(value).replace("|", "\\|").replace("\n", " ").strip()
    return text or "-"


def build_markdown(reports: dict, dataset_size: int, mode: str,
                   generated_at: str) -> str:
    """把各策略的逐题结果汇总成 Markdown 报告。"""
    lines = [
        "# RAG 离线评估报告",
        "",
        f"- 生成时间：{generated_at}",
        f"- 评估模式：{mode}",
        f"- 评估集规模：{dataset_size} 条",
        "",
        "## 汇总对比",
        "",
        "| 策略 | 命中率 | 词重叠率 | 拒答准确率 | 平均耗时(ms) |",
        "|---|---|---|---|---|",
    ]
    for strategy, rows in reports.items():
        s = summarize(rows)
        lines.append(f"| {strategy} | {s['hit_rate']:.2%} | {s['word_overlap']:.2%} | "
                     f"{s['refusal_accuracy']:.2%} | {s['avg_latency_ms']} |")

    for strategy, rows in reports.items():
        s = summarize(rows)
        lines += [
            "",
            f"## 明细：{strategy}",
            "",
            f"可回答 {s['answerable']} 条，无答案 {s['unanswerable']} 条。",
            "",
            "| # | 问题 | 应回答 | 命中 | 词重叠 | 拒答 | 耗时(ms) | 回答预览 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            hit = "-" if row["hit"] is None else ("是" if row["hit"] else "否")
            overlap = "-" if row["word_overlap"] is None else f"{row['word_overlap']:.2%}"
            lines.append(
                f"| {row['index']} | {_cell(row['question'])} | "
                f"{'是' if row['should_answer'] else '否'} | {hit} | {overlap} | "
                f"{'是' if row['refused'] else '否'} | {row['latency_ms']} | "
                f"{_cell(row['answer'][:60])} |")

    lines += [
        "",
        "> mock 模式使用本地语料与抽取式回答，用于验证评估链路和配置对比；",
        "> 真实效果请在有知识库和 API Key 的环境执行 `python evals/run_eval.py --real`。",
        "",
    ]
    return "\n".join(lines)


def _print_summary(reports: dict) -> None:
    print(f"{'策略':<12}{'命中率':<10}{'词重叠率':<10}{'拒答准确率':<12}平均耗时ms")
    for strategy, rows in reports.items():
        s = summarize(rows)
        print(f"{strategy:<12}{s['hit_rate']:<10.2%}{s['word_overlap']:<10.2%}"
              f"{s['refusal_accuracy']:<12.2%}{s['avg_latency_ms']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 离线评估与报告生成")
    parser.add_argument("--dataset", default=str(Path(__file__).with_name("dataset.jsonl")))
    parser.add_argument("--strategy", choices=["fixed", "recursive", "both"], default="both")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--chunk-overlap", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--mock", action="store_true",
                        help="使用 mock 模式（默认，与 --real 互斥）")
    parser.add_argument("--real", action="store_true",
                        help="调用真实知识库与模型（默认使用 mock 离线跑）")
    parser.add_argument("--limit", type=int,
                        help="只评估前 N 条（CI smoke 测试用）")
    parser.add_argument("--output", default=str(Path(__file__).with_name("report.md")),
                        help="Markdown 报告输出路径")
    args = parser.parse_args()
    if args.mock and args.real:
        parser.error("--mock 与 --real 不能同时使用")

    dataset = load_dataset(Path(args.dataset))
    if args.limit:
        dataset = dataset[:args.limit]
    generated_at = time.strftime("%Y-%m-%d %H:%M:%S")

    if args.real:
        rows = _real_rows(dataset, args.top_k)
        reports = {rows[0]["strategy"] if rows else "real": rows}
        mode = "真实服务（检索 + 评估 + 生成）"
    else:
        strategies = (["fixed", "recursive"] if args.strategy == "both"
                      else [args.strategy])
        reports = {}
        for strategy in strategies:
            corpus = _build_corpus(dataset, strategy,
                                   args.chunk_size, args.chunk_overlap)
            reports[strategy] = [
                _mock_rows(entry, strategy, args.chunk_size, args.chunk_overlap,
                           args.top_k, corpus, index)
                for index, entry in enumerate(dataset, 1)
            ]
        mode = f"mock（chunk_size={args.chunk_size}, overlap={args.chunk_overlap}）"

    print(f"评估集: {len(dataset)} 条 | 模式: {mode}")
    _print_summary(reports)

    report = build_markdown(reports, len(dataset), mode, generated_at)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"\n报告已生成: {output}")


if __name__ == "__main__":
    main()
