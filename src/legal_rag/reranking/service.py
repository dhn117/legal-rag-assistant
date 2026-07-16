from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document

from legal_rag.reranking.config import (
    RerankerSettings,
)


class RerankerModelArtifactError(RuntimeError):
    """reranker 本地模型文件不完整。"""


class RerankerRuntimeError(RuntimeError):
    """reranker 推理失败。"""


@dataclass(frozen=True, slots=True)
class RerankerArtifactReport:
    """本地 reranker 模型文件检查结果。"""

    model_source: str
    model_path: Path
    config_exists: bool
    weight_files: tuple[str, ...]
    tokenizer_files: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_source": self.model_source,
            "model_path": str(self.model_path),
            "config_exists": self.config_exists,
            "weight_files": list(self.weight_files),
            "tokenizer_files": list(self.tokenizer_files),
            "passed": self.passed,
        }


def _find_weight_files(
    model_path: Path,
) -> tuple[str, ...]:
    names: set[str] = set()

    for name in [
        "model.safetensors",
        "pytorch_model.bin",
    ]:
        if (model_path / name).is_file():
            names.add(name)

    for pattern in [
        "model-*.safetensors",
        "pytorch_model-*.bin",
        "*.safetensors",
        "*.bin",
    ]:
        for path in model_path.glob(pattern):
            if path.is_file():
                names.add(path.name)

    return tuple(sorted(names))


def _find_tokenizer_files(
    model_path: Path,
) -> tuple[str, ...]:
    candidates = [
        "tokenizer.json",
        "tokenizer_config.json",
        "sentencepiece.bpe.model",
        "spiece.model",
        "vocab.txt",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    ]

    return tuple(name for name in candidates if (model_path / name).is_file())


def validate_reranker_model_artifacts(
    settings: RerankerSettings,
) -> RerankerArtifactReport:
    """检查 ModelScope 下载后的本地模型目录。"""

    model_path = settings.model_path

    if not model_path.is_dir():
        raise RerankerModelArtifactError(f"reranker 模型目录不存在：{model_path}")

    config_exists = (model_path / "config.json").is_file()

    weight_files = _find_weight_files(model_path)

    tokenizer_files = _find_tokenizer_files(model_path)

    passed = config_exists and bool(weight_files) and bool(tokenizer_files)

    report = RerankerArtifactReport(
        model_source=settings.model_source,
        model_path=model_path,
        config_exists=config_exists,
        weight_files=weight_files,
        tokenizer_files=tokenizer_files,
        passed=passed,
    )

    if not passed:
        raise RerankerModelArtifactError(f"reranker 模型文件不完整：{report.to_dict()}")

    return report


def configure_reranker_runtime(
    settings: RerankerSettings,
) -> None:
    """设置 reranker 使用的物理 GPU。"""

    os.environ["CUDA_VISIBLE_DEVICES"] = settings.physical_gpu_id


def _scores_to_list(
    raw_scores: Any,
) -> list[float]:
    scores = np.asarray(
        raw_scores,
        dtype=np.float64,
    ).reshape(-1)

    return [float(score) for score in scores.tolist()]


@dataclass(slots=True)
class LegalTransformersReranker:
    """基于 Transformers 的法律 Cross-Encoder reranker。"""

    model: Any
    tokenizer: Any
    settings: RerankerSettings
    torch_module: Any | None = None

    def predict_scores(
        self,
        *,
        query: str,
        documents: Sequence[Document],
    ) -> list[float]:
        """对 query-document pair 输出相关性分数。"""

        if not documents:
            return []

        pairs = [
            (
                query,
                document.page_content,
            )
            for document in documents
        ]

        if hasattr(
            self.model,
            "predict",
        ):
            raw_scores = self.model.predict(
                pairs,
                batch_size=self.settings.batch_size,
                show_progress_bar=False,
            )

            return _scores_to_list(raw_scores)

        if self.tokenizer is None:
            raise RerankerRuntimeError("transformers reranker 缺少 tokenizer")

        if self.torch_module is None:
            raise RerankerRuntimeError("transformers reranker 缺少 torch 模块")

        torch_module = self.torch_module

        all_scores: list[float] = []

        for start in range(
            0,
            len(pairs),
            self.settings.batch_size,
        ):
            batch_pairs = pairs[start : start + self.settings.batch_size]

            query_texts = [item[0] for item in batch_pairs]

            passage_texts = [item[1] for item in batch_pairs]

            encoded = self.tokenizer(
                query_texts,
                passage_texts,
                padding=True,
                truncation=True,
                max_length=self.settings.max_length,
                return_tensors="pt",
            )

            encoded_on_device = {
                key: value.to(self.settings.device) for key, value in encoded.items()
            }

            with torch_module.no_grad():
                output = self.model(**encoded_on_device)

            logits = output.logits

            if logits.ndim == 1:
                batch_scores_tensor = logits

            else:
                flattened = logits.reshape(
                    logits.shape[0],
                    -1,
                )

                batch_scores_tensor = flattened[:, -1]

            batch_scores = batch_scores_tensor.detach().float().cpu().numpy()

            all_scores.extend(_scores_to_list(batch_scores))

        return all_scores

    def rerank(
        self,
        *,
        query: str,
        documents: Sequence[Document],
        top_k: int | None = None,
    ) -> list[Document]:
        """对候选 Document 重新排序。"""

        if not documents:
            return []

        resolved_top_k = top_k if top_k is not None else self.settings.final_top_k

        if resolved_top_k <= 0:
            raise RerankerRuntimeError("top_k 必须大于 0")

        scores = self.predict_scores(
            query=query,
            documents=documents,
        )

        if len(scores) != len(documents):
            raise RerankerRuntimeError("reranker 返回分数数量与输入文档数量不一致")

        records: list[dict[str, Any]] = []

        for original_rank, (
            document,
            score,
        ) in enumerate(
            zip(
                documents,
                scores,
                strict=True,
            ),
            start=1,
        ):
            records.append(
                {
                    "document": document,
                    "score": score,
                    "original_rank": original_rank,
                }
            )

        records.sort(
            key=lambda item: float(item["score"]),
            reverse=True,
        )

        reranked: list[Document] = []

        for rerank_rank, item in enumerate(
            records[:resolved_top_k],
            start=1,
        ):
            document = item["document"]

            if not isinstance(
                document,
                Document,
            ):
                raise RerankerRuntimeError("reranker 输入不是 Document")

            metadata = dict(document.metadata)

            metadata.update(
                {
                    "rerank_score": float(item["score"]),
                    "rerank_rank": rerank_rank,
                    "rerank_original_rank": int(item["original_rank"]),
                }
            )

            reranked.append(
                Document(
                    page_content=(document.page_content),
                    metadata=metadata,
                )
            )

        return reranked


def build_transformers_reranker(
    settings: RerankerSettings | None = None,
) -> LegalTransformersReranker:
    """从本地 ModelScope 模型目录加载 reranker。"""

    resolved = settings if settings is not None else RerankerSettings()

    validate_reranker_model_artifacts(resolved)

    configure_reranker_runtime(resolved)

    torch_module = importlib.import_module("torch")

    transformers_module = importlib.import_module("transformers")

    tokenizer_class = transformers_module.AutoTokenizer

    model_class = transformers_module.AutoModelForSequenceClassification

    tokenizer = tokenizer_class.from_pretrained(
        str(resolved.model_path),
        local_files_only=resolved.local_files_only,
    )

    model = model_class.from_pretrained(
        str(resolved.model_path),
        local_files_only=resolved.local_files_only,
    )

    model.to(resolved.device)
    model.eval()

    return LegalTransformersReranker(
        model=model,
        tokenizer=tokenizer,
        settings=resolved,
        torch_module=torch_module,
    )


def build_default_reranker(
    settings: RerankerSettings | None = None,
) -> LegalTransformersReranker:
    return build_transformers_reranker(settings)


LegalCrossEncoderReranker = LegalTransformersReranker
