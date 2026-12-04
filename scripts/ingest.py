"""重新入库脚本：按指定分块策略重建知识库。

用法：
  # 用 .env 默认配置增量入库
  python scripts/ingest.py docs/a.pdf docs/b.pdf

  # 切换递归分块并清空旧集合后重新入库
  python scripts/ingest.py --strategy recursive --chunk-overlap 50 --reset docs/a.pdf
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chromadb  # noqa: E402

import services  # noqa: E402
from config import Settings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="按分块策略重新入库 PDF")
    parser.add_argument("pdf", nargs="+", help="一个或多个 PDF 路径")
    parser.add_argument("--strategy", choices=["fixed", "recursive"])
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--reset", action="store_true", help="先删除现有集合同步重建")
    args = parser.parse_args()

    overrides = {}
    if args.strategy:
        overrides["CHUNK_STRATEGY"] = args.strategy
    if args.chunk_size:
        overrides["CHUNK_SIZE"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["CHUNK_OVERLAP"] = args.chunk_overlap
    cfg = Settings().model_copy(update=overrides)

    client = chromadb.PersistentClient(path=cfg.CHROMA_PATH)
    if args.reset:
        try:
            client.delete_collection(cfg.COLLECTION_NAME)
            print(f"已删除旧集合: {cfg.COLLECTION_NAME}")
        except Exception:
            print(f"集合不存在，跳过删除: {cfg.COLLECTION_NAME}")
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
