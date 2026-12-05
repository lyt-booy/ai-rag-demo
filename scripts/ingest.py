"""重新入库脚本：清空旧集合后，按指定分块策略重新切分并写入。

用法：
  # 默认清空旧集合并用 .env 配置重新入库（递归分块 + 50 重叠）
  python scripts/ingest.py docs/a.pdf docs/b.pdf

  # 切换策略与参数重建
  python scripts/ingest.py --strategy fixed --chunk-size 300 --chunk-overlap 0 docs/a.pdf

  # 保留已有数据追加入库
  python scripts/ingest.py --append docs/c.pdf

  # 不写库，只对比同一篇文档在 fixed / recursive 下的切分效果
  python scripts/ingest.py --compare docs/a.pdf
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import services  # noqa: E402
from config import Settings  # noqa: E402

SENTENCE_ENDINGS = ("。", "！", "？", "；", "\n", "!", "?", ";", ".")


def chunk_stats(chunks: list[str]) -> dict:
    """统计块数量、长度以及"在句子中间被截断"的边界数。"""
    lengths = [len(c) for c in chunks]
    broken = sum(1 for c in chunks[:-1]
                 if not c.rstrip().endswith(SENTENCE_ENDINGS))
    return {
        "count": len(chunks),
        "avg_len": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
        "max_len": max(lengths, default=0),
        "broken_boundaries": broken,
    }


def first_broken_boundary(chunks: list[str], context: int = 16) -> str:
    """返回第一个句中截断位置的前后文，便于直观对比。"""
    for prev, cur in zip(chunks, chunks[1:]):
        if not prev.rstrip().endswith(SENTENCE_ENDINGS):
            return f"...{prev[-context:]} ‖ {cur[:context]}..."
    return "无（所有边界都落在句子结尾）"


def compare_strategies(text: str, chunk_size: int, chunk_overlap: int) -> dict:
    """同一段文本分别用 fixed / recursive 切分，返回块与统计。"""
    result = {}
    for strategy in ("fixed", "recursive"):
        chunks = services.split_chunks(text, chunk_size, strategy=strategy,
                                       chunk_overlap=chunk_overlap)
        result[strategy] = {
            "chunks": chunks,
            "stats": chunk_stats(chunks),
            "sample": first_broken_boundary(chunks),
        }
    return result


def print_comparison(name: str, text: str,
                     chunk_size: int, chunk_overlap: int) -> None:
    print(f"\n== {name} 分块对比（chunk_size={chunk_size}, "
          f"chunk_overlap={chunk_overlap}）==")
    comparison = compare_strategies(text, chunk_size, chunk_overlap)
    for strategy, info in comparison.items():
        stats = info["stats"]
        print(f"{strategy:<10} 块数={stats['count']:<4} "
              f"平均长度={stats['avg_len']:<7} 最大长度={stats['max_len']:<5} "
              f"句中截断边界={stats['broken_boundaries']}")
        print(f"{'':<10} 首个断句示例: {info['sample']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="按分块策略重新入库 PDF")
    parser.add_argument("pdf", nargs="+", help="一个或多个 PDF 路径")
    parser.add_argument("--strategy", choices=["fixed", "recursive"])
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--append", action="store_true",
                        help="保留已有集合（默认先清空旧集合再重建）")
    parser.add_argument("--compare", action="store_true",
                        help="只打印 fixed / recursive 切分对比，不写库")
    args = parser.parse_args()

    overrides = {}
    if args.strategy:
        overrides["CHUNK_STRATEGY"] = args.strategy
    if args.chunk_size:
        overrides["CHUNK_SIZE"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["CHUNK_OVERLAP"] = args.chunk_overlap
    cfg = Settings().model_copy(update=overrides)

    if args.compare:
        for pdf in args.pdf:
            path = Path(pdf)
            text, pages = services.extract_pdf_text(path.read_bytes())
            print(f"文档: {path.name}，页数: {pages}")
            print_comparison(path.name, text, cfg.CHUNK_SIZE, cfg.CHUNK_OVERLAP)
        return

    # 延迟导入：--compare 只做切分对比，不依赖向量库运行环境
    import chromadb

    client = chromadb.PersistentClient(path=cfg.CHROMA_PATH)
    if not args.append:
        try:
            client.delete_collection(cfg.COLLECTION_NAME)
            print(f"已清空旧集合: {cfg.COLLECTION_NAME}")
        except Exception:
            print(f"集合不存在，直接创建: {cfg.COLLECTION_NAME}")
    collection = client.get_or_create_collection(cfg.COLLECTION_NAME)
    embedder = services.build_embedder(cfg)

    print(f"分块策略={cfg.CHUNK_STRATEGY} 块大小={cfg.CHUNK_SIZE} "
          f"重叠={cfg.CHUNK_OVERLAP}")
    for pdf in args.pdf:
        path = Path(pdf)
        stats = services.ingest_pdf(path.read_bytes(), path.name,
                                    collection, embedder, cfg)
        print(f"入库完成: {path.name} 页数={stats['pages']} 块数={stats['chunks']}")
    print(f"集合当前条数: {collection.count()}")


if __name__ == "__main__":
    main()
