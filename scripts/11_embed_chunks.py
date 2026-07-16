from __future__ import annotations

import os

# 必须先限制物理 GPU 2。
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# 强制使用本地模型。
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from pathlib import Path

from legal_rag.embeddings.config import (
    EmbeddingSettings,
)
from legal_rag.embeddings.exporter import (
    run_embedding_export,
)
from legal_rag.embeddings.factory import (
    build_embedding_model,
)
from legal_rag.embeddings.service import (
    LegalEmbeddingService,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("使用 LangChain 和 BGE-M3 批量生成法律 Chunk 向量")
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model-manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--checkpoint-every-batches",
        type=int,
        default=25,
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help=("删除已有最终目录和断点，从头重新生成"),
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    settings = EmbeddingSettings()
    settings.validate_model_directory()

    batch_size = args.batch_size if args.batch_size is not None else settings.batch_size

    print("\n===== 全量 Embedding 配置 =====")
    print(f"Chunk：{args.chunks.resolve()}")
    print(f"输出：{args.output_dir.resolve()}")
    print(f"模型：{settings.model_path}")
    print(f"设备：{settings.device}")
    print(f"物理 GPU：{settings.physical_gpu_id}")
    print(f"批量大小：{batch_size}")
    print(f"断点提交间隔：{args.checkpoint_every_batches} batches")

    embeddings = build_embedding_model(settings)

    service = LegalEmbeddingService(embeddings)

    try:
        result = run_embedding_export(
            service=service,
            source_path=args.chunks,
            output_dir=(args.output_dir),
            model_manifest_path=(args.model_manifest),
            model_path=(settings.model_path),
            normalize_embeddings=(settings.normalize_embeddings),
            batch_size=batch_size,
            checkpoint_every_batches=(args.checkpoint_every_batches),
            progress_every=(args.progress_every),
            reset=args.reset,
        )

    except KeyboardInterrupt:
        raise SystemExit(130) from None

    print("\n===== 全量 Embedding 结果 =====")

    for key, value in result.as_dict().items():
        print(f"{key}: {value}")

    print("\nPASS：全量 Chunk 向量化完成。")


if __name__ == "__main__":
    main()
