from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from elasticsearch import Elasticsearch
from elasticsearch.helpers import streaming_bulk


class ElasticsearchBulkIndexError(RuntimeError):
    """Elasticsearch 批量写入或装配失败。"""


@dataclass(
    frozen=True,
    slots=True,
)
class PartitionIndexingInput:
    """单个数据分区的写入输入。"""

    partition_name: str
    chunks_path: Path
    rows_path: Path
    vectors_path: Path
    expected_count: int


@dataclass(
    frozen=True,
    slots=True,
)
class PartitionBatchResult:
    """单批写入结果。"""

    partition_name: str
    start_row: int
    end_row: int
    success_count: int


def sha256_text(
    value: str,
) -> str:
    """计算文本 SHA-256。"""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_json_line(
    line: str,
    *,
    path: Path,
    line_number: int,
) -> dict[str, Any]:
    """读取单行 JSON 对象。"""

    try:
        payload = json.loads(line)

    except json.JSONDecodeError as exc:
        raise ElasticsearchBulkIndexError(f"{path} 第 {line_number} 行不是有效 JSON") from exc

    if not isinstance(payload, dict):
        raise ElasticsearchBulkIndexError(f"{path} 第 {line_number} 行不是 JSON 对象")

    return cast(
        dict[str, Any],
        payload,
    )


def _first_non_empty_string(
    payload: dict[str, Any],
    *keys: str,
) -> str | None:
    for key in keys:
        value = payload.get(key)

        if value is None:
            continue

        normalized = str(value).strip()

        if normalized:
            return normalized

    return None


def _optional_int(
    payload: dict[str, Any],
    *keys: str,
) -> int | None:
    value = _first_non_empty_string(
        payload,
        *keys,
    )

    if value is None:
        return None

    try:
        return int(value)

    except ValueError:
        return None


def _optional_bool(
    payload: dict[str, Any],
    *keys: str,
) -> bool | None:
    value = payload.get(keys[0]) if keys else None

    for key in keys:
        if key in payload:
            value = payload[key]
            break

    if isinstance(value, bool):
        return value

    if value is None:
        return None

    normalized = str(value).strip().lower()

    if normalized in {
        "true",
        "1",
        "yes",
        "y",
    }:
        return True

    if normalized in {
        "false",
        "0",
        "no",
        "n",
    }:
        return False

    return None


def _put_if_not_none(
    target: dict[str, Any],
    key: str,
    value: Any,
) -> None:
    if value is None:
        return

    if isinstance(value, str) and not value.strip():
        return

    target[key] = value


def _metadata_value(
    value: Any,
) -> Any:
    if value is None:
        return None

    if isinstance(
        value,
        str | int | float | bool,
    ):
        return value

    if isinstance(value, list):
        return [_metadata_value(item) for item in value if _metadata_value(item) is not None]

    if isinstance(value, dict):
        return {
            str(key): _metadata_value(item)
            for key, item in value.items()
            if _metadata_value(item) is not None
        }

    return str(value)


def _build_metadata(
    chunk: dict[str, Any],
    row: dict[str, Any],
) -> dict[str, Any]:
    """保留非核心但有审计价值的元数据。"""

    metadata: dict[str, Any] = {}

    reserved = {
        "chunk_id",
        "document_id",
        "source_record_id",
        "row_index",
        "chunk_index",
        "dataset_partition",
        "jurisdiction_level",
        "region_name",
        "law_type",
        "type",
        "status",
        "raw_status",
        "document_form",
        "chunk_type",
        "parser_route",
        "version_group_id",
        "is_latest",
        "title",
        "canonical_title",
        "office",
        "chapter_title",
        "section_title",
        "article_heading",
        "article_number",
        "article_order",
        "publish_date",
        "publish",
        "effective_date_candidate",
        "expiry",
        "indexed_at_utc",
        "expiry_field_interpretation",
        "content",
        "retrieval_text",
        "embedding",
        "content_hash",
        "retrieval_text_hash",
        "source_url",
        "url",
    }

    for source_name, source in {
        "chunk": chunk,
        "row": row,
    }.items():
        for key, value in source.items():
            if key in reserved:
                continue

            cleaned = _metadata_value(value)

            if cleaned is not None:
                metadata[f"{source_name}_{key}"] = cleaned

    return metadata


def validate_partition_inputs(
    partition: PartitionIndexingInput,
) -> None:
    """检查分区输入文件存在。"""

    for path in [
        partition.chunks_path,
        partition.rows_path,
        partition.vectors_path,
    ]:
        if not path.is_file():
            raise ElasticsearchBulkIndexError(f"输入文件不存在：{path}")


def load_vectors(
    vectors_path: Path,
    *,
    expected_count: int,
    expected_dimension: int,
) -> Any:
    """以 mmap 方式读取向量矩阵。"""

    vectors = np.load(
        vectors_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    if vectors.ndim != 2:
        raise ElasticsearchBulkIndexError(f"{vectors_path} 不是二维矩阵")

    if vectors.shape[0] != expected_count:
        raise ElasticsearchBulkIndexError(f"{vectors_path} 行数不等于预期值 {expected_count}")

    if vectors.shape[1] != expected_dimension:
        raise ElasticsearchBulkIndexError(f"{vectors_path} 维度不等于索引维度 {expected_dimension}")

    if str(vectors.dtype) != "float32":
        raise ElasticsearchBulkIndexError(f"{vectors_path} dtype 不是 float32")

    return vectors


def build_elasticsearch_document(
    *,
    chunk: dict[str, Any],
    row: dict[str, Any],
    vector: Any,
    expected_partition: str,
    expected_dimension: int,
    indexed_at_utc: str,
) -> dict[str, Any]:
    """把 Chunk、行映射和向量组装成 ES 文档。"""

    chunk_id = _first_non_empty_string(
        chunk,
        "chunk_id",
    )

    row_chunk_id = _first_non_empty_string(
        row,
        "chunk_id",
    )

    if not chunk_id or not row_chunk_id:
        raise ElasticsearchBulkIndexError("chunk_id 不能为空")

    if chunk_id != row_chunk_id:
        raise ElasticsearchBulkIndexError(f"chunk_id 不一致：{chunk_id} != {row_chunk_id}")

    document_id = _first_non_empty_string(
        chunk,
        "document_id",
    )

    row_document_id = _first_non_empty_string(
        row,
        "document_id",
    )

    if not document_id or not row_document_id:
        raise ElasticsearchBulkIndexError("document_id 不能为空")

    if document_id != row_document_id:
        raise ElasticsearchBulkIndexError(f"document_id 不一致：{document_id} != {row_document_id}")

    dataset_partition = (
        _first_non_empty_string(
            chunk,
            "dataset_partition",
            "partition",
        )
        or expected_partition
    )

    if dataset_partition != expected_partition:
        raise ElasticsearchBulkIndexError(
            f"dataset_partition 不一致：{dataset_partition} != {expected_partition}"
        )

    retrieval_text = _first_non_empty_string(
        chunk,
        "retrieval_text",
    )

    if not retrieval_text:
        raise ElasticsearchBulkIndexError(f"{chunk_id} retrieval_text 为空")

    retrieval_hash = sha256_text(retrieval_text)

    row_retrieval_hash = _first_non_empty_string(
        row,
        "retrieval_text_hash",
        "retrieval_hash",
    )

    if row_retrieval_hash and row_retrieval_hash != retrieval_hash:
        raise ElasticsearchBulkIndexError(f"{chunk_id} retrieval_text_hash 与 rows.jsonl 不一致")

    content_hash = _first_non_empty_string(
        chunk,
        "content_hash",
    )

    row_content_hash = _first_non_empty_string(
        row,
        "content_hash",
    )

    if content_hash and row_content_hash and content_hash != row_content_hash:
        raise ElasticsearchBulkIndexError(f"{chunk_id} content_hash 与 rows.jsonl 不一致")

    row_index = _optional_int(
        row,
        "row_index",
    )

    if row_index is None:
        raise ElasticsearchBulkIndexError(f"{chunk_id} row_index 为空")

    vector_array = np.asarray(
        vector,
        dtype=np.float32,
    )

    if vector_array.ndim != 1:
        raise ElasticsearchBulkIndexError(f"{chunk_id} 向量不是一维数组")

    if vector_array.shape[0] != expected_dimension:
        raise ElasticsearchBulkIndexError(f"{chunk_id} 向量维度不一致")

    if not np.isfinite(vector_array).all():
        raise ElasticsearchBulkIndexError(f"{chunk_id} 向量存在非有限值")

    document: dict[str, Any] = {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "row_index": row_index,
        "dataset_partition": dataset_partition,
        "retrieval_text": retrieval_text,
        "embedding": vector_array.tolist(),
        "retrieval_text_hash": (retrieval_hash),
        "indexed_at_utc": indexed_at_utc,
    }

    _put_if_not_none(
        document,
        "source_record_id",
        _first_non_empty_string(
            chunk,
            "source_record_id",
            "record_id",
            "id",
        ),
    )

    _put_if_not_none(
        document,
        "chunk_index",
        _optional_int(
            chunk,
            "chunk_index",
            "index",
        ),
    )

    _put_if_not_none(
        document,
        "jurisdiction_level",
        _first_non_empty_string(
            chunk,
            "jurisdiction_level",
        ),
    )

    _put_if_not_none(
        document,
        "region_name",
        _first_non_empty_string(
            chunk,
            "region_name",
        ),
    )

    _put_if_not_none(
        document,
        "law_type",
        _first_non_empty_string(
            chunk,
            "law_type",
            "type",
        ),
    )

    _put_if_not_none(
        document,
        "status",
        _first_non_empty_string(
            chunk,
            "status",
        ),
    )

    _put_if_not_none(
        document,
        "raw_status",
        _first_non_empty_string(
            chunk,
            "raw_status",
            "status_raw",
        ),
    )

    _put_if_not_none(
        document,
        "document_form",
        _first_non_empty_string(
            chunk,
            "document_form",
        ),
    )

    _put_if_not_none(
        document,
        "chunk_type",
        _first_non_empty_string(
            chunk,
            "chunk_type",
        ),
    )

    _put_if_not_none(
        document,
        "parser_route",
        _first_non_empty_string(
            chunk,
            "parser_route",
        ),
    )

    _put_if_not_none(
        document,
        "version_group_id",
        _first_non_empty_string(
            chunk,
            "version_group_id",
        ),
    )

    _put_if_not_none(
        document,
        "is_latest",
        _optional_bool(
            chunk,
            "is_latest",
        ),
    )

    for field_name in [
        "title",
        "canonical_title",
        "office",
        "chapter_title",
        "section_title",
        "article_heading",
        "article_number",
        "expiry_field_interpretation",
    ]:
        _put_if_not_none(
            document,
            field_name,
            _first_non_empty_string(
                chunk,
                field_name,
            ),
        )

    _put_if_not_none(
        document,
        "article_order",
        _optional_int(
            chunk,
            "article_order",
        ),
    )

    _put_if_not_none(
        document,
        "publish_date",
        _first_non_empty_string(
            chunk,
            "publish_date",
            "publish",
        ),
    )

    _put_if_not_none(
        document,
        "effective_date_candidate",
        _first_non_empty_string(
            chunk,
            "effective_date_candidate",
            "effective_date",
            "expiry",
        ),
    )

    _put_if_not_none(
        document,
        "content",
        _first_non_empty_string(
            chunk,
            "content",
            "text",
        ),
    )

    _put_if_not_none(
        document,
        "content_hash",
        content_hash,
    )

    _put_if_not_none(
        document,
        "source_url",
        _first_non_empty_string(
            chunk,
            "source_url",
            "url",
        ),
    )

    metadata = _build_metadata(
        chunk,
        row,
    )

    if metadata:
        document["metadata"] = metadata

    return document


def iter_partition_documents(
    *,
    partition: PartitionIndexingInput,
    expected_dimension: int,
    indexed_at_utc: str,
    start_row: int = 0,
    max_documents: int | None = None,
) -> Iterator[dict[str, Any]]:
    """按行生成可写入 Elasticsearch 的文档。"""

    validate_partition_inputs(partition)

    vectors = load_vectors(
        partition.vectors_path,
        expected_count=(partition.expected_count),
        expected_dimension=(expected_dimension),
    )

    emitted = 0

    with (
        partition.chunks_path.open(
            "r",
            encoding="utf-8",
        ) as chunks_file,
        partition.rows_path.open(
            "r",
            encoding="utf-8",
        ) as rows_file,
    ):
        for zero_based_index, (
            chunk_line,
            row_line,
        ) in enumerate(
            zip(
                chunks_file,
                rows_file,
                strict=True,
            )
        ):
            line_number = zero_based_index + 1

            if zero_based_index < start_row:
                continue

            if max_documents is not None and emitted >= max_documents:
                break

            if not chunk_line.strip():
                raise ElasticsearchBulkIndexError(
                    f"{partition.chunks_path} 第 {line_number} 行为空"
                )

            if not row_line.strip():
                raise ElasticsearchBulkIndexError(f"{partition.rows_path} 第 {line_number} 行为空")

            chunk = load_json_line(
                chunk_line,
                path=partition.chunks_path,
                line_number=line_number,
            )

            row = load_json_line(
                row_line,
                path=partition.rows_path,
                line_number=line_number,
            )

            row_index = _optional_int(
                row,
                "row_index",
            )

            if row_index != zero_based_index:
                raise ElasticsearchBulkIndexError(
                    f"{partition.partition_name} 第 {line_number} 行 row_index 不连续"
                )

            yield build_elasticsearch_document(
                chunk=chunk,
                row=row,
                vector=vectors[zero_based_index],
                expected_partition=(partition.partition_name),
                expected_dimension=(expected_dimension),
                indexed_at_utc=(indexed_at_utc),
            )

            emitted += 1


def build_bulk_actions(
    *,
    documents: list[dict[str, Any]],
    index_name: str,
) -> list[dict[str, Any]]:
    """构造 Elasticsearch helpers bulk action。"""

    actions: list[dict[str, Any]] = []

    for document in documents:
        chunk_id = str(document["chunk_id"])

        actions.append(
            {
                "_op_type": "index",
                "_index": index_name,
                "_id": chunk_id,
                "_source": document,
            }
        )

    return actions


def send_bulk_batch(
    *,
    client: Elasticsearch,
    index_name: str,
    documents: list[dict[str, Any]],
    request_timeout_seconds: float,
    max_retries: int,
) -> int:
    """写入单个 bulk batch。"""

    if not documents:
        return 0

    actions = build_bulk_actions(
        documents=documents,
        index_name=index_name,
    )

    success_count = 0
    errors: list[Any] = []

    for ok, item in streaming_bulk(
        client,
        actions,
        chunk_size=len(actions),
        max_retries=max_retries,
        initial_backoff=2,
        max_backoff=30,
        request_timeout=(request_timeout_seconds),
        raise_on_error=False,
        raise_on_exception=False,
    ):
        if ok:
            success_count += 1

        else:
            errors.append(item)

    if errors:
        preview = json.dumps(
            errors[:3],
            ensure_ascii=False,
        )

        raise ElasticsearchBulkIndexError(f"bulk 写入失败，前 3 个错误：{preview}")

    if success_count != len(documents):
        raise ElasticsearchBulkIndexError("bulk 成功数量与输入数量不一致")

    return success_count
