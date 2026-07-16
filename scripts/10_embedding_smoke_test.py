from __future__ import annotations

import os

# 必须在 torch、transformers、
# sentence_transformers 和 LangChain 之前。
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# 强制使用已经固化到本地的模型。
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import math
import time
from importlib.metadata import (
    PackageNotFoundError,
    version,
)
from pathlib import Path
from typing import Any

import torch

from legal_rag.embeddings.config import (
    EmbeddingSettings,
)
from legal_rag.embeddings.factory import (
    build_embedding_model,
)
from legal_rag.embeddings.service import (
    LegalEmbeddingService,
)


def read_package_version(
    package_name: str,
) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "not-installed"


def load_sample_texts(
    chunk_path: Path,
    sample_size: int,
) -> list[str]:
    """从真实 Chunk 文件中均匀抽取文本。

    采用两遍扫描：
    第一遍统计总数；
    第二遍按固定间隔采样。

    这样不会只取文件最前面的同一类法律文档。
    """

    if sample_size <= 0:
        raise ValueError("sample_size 必须大于 0")

    total_records = 0

    with chunk_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            if line.strip():
                total_records += 1

    if total_records < sample_size:
        raise RuntimeError(f"Chunk 数量不足：总数 {total_records}，要求 {sample_size}")

    if sample_size == 1:
        target_indexes = {0}
    else:
        target_indexes = {
            round(index * (total_records - 1) / (sample_size - 1)) for index in range(sample_size)
        }

    texts: list[str] = []
    record_index = 0

    with chunk_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            if not line.strip():
                continue

            if record_index not in target_indexes:
                record_index += 1
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Chunk 文件第 {line_number} 行不是有效 JSON") from exc

            if not isinstance(row, dict):
                raise TypeError(f"Chunk 文件第 {line_number} 行不是 JSON 对象")

            retrieval_text = str(
                row.get(
                    "retrieval_text",
                    "",
                )
            ).strip()

            if not retrieval_text:
                raise RuntimeError(f"Chunk 文件第 {line_number} 行缺少 retrieval_text")

            texts.append(retrieval_text)

            record_index += 1

    if len(texts) != sample_size:
        raise RuntimeError(f"抽样结果数量异常：期望 {sample_size}，实际 {len(texts)}")

    return texts


def vector_norm(
    vector: list[float],
) -> float:
    return math.sqrt(sum(value * value for value in vector))


def validate_vectors(
    vectors: list[list[float]],
    expected_count: int,
) -> dict[str, Any]:
    if len(vectors) != expected_count:
        raise RuntimeError(f"向量数量不匹配：期望 {expected_count}，实际 {len(vectors)}")

    dimensions = {len(vector) for vector in vectors}

    non_finite_count = sum(1 for vector in vectors for value in vector if not math.isfinite(value))

    norms = [vector_norm(vector) for vector in vectors]

    return {
        "vector_count": len(vectors),
        "dimensions": sorted(dimensions),
        "dimension_count": len(dimensions),
        "non_finite_value_count": (non_finite_count),
        "minimum_norm": min(norms),
        "maximum_norm": max(norms),
        "average_norm": (sum(norms) / len(norms)),
        "all_norms_near_one": all(0.98 <= norm <= 1.02 for norm in norms),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("使用 LangChain 在 GPU 2 上运行本地 BGE-M3 冒烟测试")
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/processed/current_core_chunks.jsonl"),
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/reports/bge_m3_smoke_test.json"),
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    chunk_path = args.chunks.expanduser().resolve()

    report_path = args.report.expanduser().resolve()

    if not chunk_path.is_file():
        raise FileNotFoundError(f"Chunk 文件不存在：{chunk_path}")

    embedding_settings = EmbeddingSettings()

    embedding_settings.validate_model_directory()

    if embedding_settings.device == "cuda:0" and not torch.cuda.is_available():
        raise RuntimeError("配置要求使用 cuda:0，但当前 PyTorch CUDA 不可用")

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"当前进程可见 GPU 数量必须为 1，实际为 {torch.cuda.device_count()}")

    sample_texts = load_sample_texts(
        chunk_path,
        args.sample_size,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model_load_started = time.perf_counter()

    embeddings = build_embedding_model(embedding_settings)

    service = LegalEmbeddingService(embeddings)

    model_load_seconds = time.perf_counter() - model_load_started

    semantic_test_started = time.perf_counter()

    smoke_result = service.run_smoke_test()

    torch.cuda.synchronize()

    semantic_test_seconds = time.perf_counter() - semantic_test_started

    batch_started = time.perf_counter()

    vectors = service.embed_documents(sample_texts)

    torch.cuda.synchronize()

    batch_seconds = time.perf_counter() - batch_started

    vector_validation = validate_vectors(
        vectors,
        args.sample_size,
    )

    detected_dimensions = vector_validation["dimensions"]

    throughput = len(sample_texts) / batch_seconds if batch_seconds > 0 else 0.0

    peak_allocated_gib = torch.cuda.max_memory_allocated() / 1024**3

    peak_reserved_gib = torch.cuda.max_memory_reserved() / 1024**3

    gpu_properties = torch.cuda.get_device_properties(0)

    report: dict[str, Any] = {
        "model_path": str(embedding_settings.model_path),
        "device": (embedding_settings.device),
        "physical_gpu_id": (embedding_settings.physical_gpu_id),
        "cuda_visible_devices": (os.environ.get("CUDA_VISIBLE_DEVICES")),
        "logical_gpu_name": (torch.cuda.get_device_name(0)),
        "logical_gpu_total_memory_gib": (
            round(
                gpu_properties.total_memory / 1024**3,
                3,
            )
        ),
        "batch_size_setting": (embedding_settings.batch_size),
        "normalize_embeddings": (embedding_settings.normalize_embeddings),
        "local_files_only": (embedding_settings.local_files_only),
        "chunk_path": str(chunk_path),
        "sample_size": (args.sample_size),
        "model_load_seconds": round(
            model_load_seconds,
            3,
        ),
        "semantic_test_seconds": round(
            semantic_test_seconds,
            3,
        ),
        "batch_encode_seconds": round(
            batch_seconds,
            3,
        ),
        "throughput_texts_per_second": (
            round(
                throughput,
                3,
            )
        ),
        "peak_cuda_memory_allocated_gib": (
            round(
                peak_allocated_gib,
                3,
            )
        ),
        "peak_cuda_memory_reserved_gib": (
            round(
                peak_reserved_gib,
                3,
            )
        ),
        "detected_dimension": (service.dimension),
        "detected_dimensions": (detected_dimensions),
        "vector_validation": (vector_validation),
        "semantic_smoke_result": (smoke_result.as_dict()),
        "versions": {
            "torch": (read_package_version("torch")),
            "langchain-core": (read_package_version("langchain-core")),
            "langchain-huggingface": (read_package_version("langchain-huggingface")),
            "sentence-transformers": (read_package_version("sentence-transformers")),
            "transformers": (read_package_version("transformers")),
        },
    }

    passed = all(
        [
            report["physical_gpu_id"] == 2,
            report["cuda_visible_devices"] == "2",
            report["device"] == "cuda:0",
            torch.cuda.device_count() == 1,
            len(vectors) == args.sample_size,
            vector_validation["dimension_count"] == 1,
            vector_validation["non_finite_value_count"] == 0,
            vector_validation["all_norms_near_one"] is True,
            service.dimension in detected_dimensions,
            smoke_result.semantic_order_correct is True,
            smoke_result.positive_similarity > smoke_result.negative_similarity,
            0.98 <= smoke_result.query_norm <= 1.02,
            0.98 <= smoke_result.positive_document_norm <= 1.02,
            0.98 <= smoke_result.negative_document_norm <= 1.02,
            peak_allocated_gib < 24,
        ]
    )

    report["passed"] = passed

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== BGE-M3 LangChain Embedding 冒烟测试 =====")

    print(f"模型目录：{embedding_settings.model_path}")
    print(f"设备：{embedding_settings.device}")
    print(f"物理 GPU：{embedding_settings.physical_gpu_id}")
    print(f"逻辑 GPU：{torch.cuda.get_device_name(0)}")
    print(f"样本数量：{args.sample_size}")
    print(f"检测到的向量维度：{service.dimension}")
    print(f"模型加载耗时：{model_load_seconds:.3f} 秒")
    print(f"语义测试耗时：{semantic_test_seconds:.3f} 秒")
    print(f"批量编码耗时：{batch_seconds:.3f} 秒")
    print(f"吞吐量：{throughput:.3f} texts/s")
    print(
        "向量范数范围："
        f"{vector_validation['minimum_norm']:.6f}"
        " ~ "
        f"{vector_validation['maximum_norm']:.6f}"
    )
    print(f"正样本相似度：{smoke_result.positive_similarity:.6f}")
    print(f"负样本相似度：{smoke_result.negative_similarity:.6f}")
    print(f"语义顺序正确：{smoke_result.semantic_order_correct}")
    print(f"峰值已分配显存：{peak_allocated_gib:.3f} GiB")
    print(f"峰值保留显存：{peak_reserved_gib:.3f} GiB")
    print(f"报告文件：{report_path}")

    if not passed:
        raise SystemExit("\nFAIL：BGE-M3 Embedding 冒烟测试失败。")

    print("\nPASS：BGE-M3 已通过 LangChain 本地 Embedding 测试。")


if __name__ == "__main__":
    main()
