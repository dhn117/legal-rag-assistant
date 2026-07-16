from __future__ import annotations

import os

# 必须位于 torch、transformers 等库导入之前。
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import json
import subprocess
from pathlib import Path
from typing import Any

import torch

from legal_rag.core.config import get_settings
from legal_rag.embeddings.config import EmbeddingSettings


def read_physical_gpu_info(
    physical_gpu_id: int,
) -> str:
    """读取指定物理 GPU 的基础信息。"""

    command = [
        "nvidia-smi",
        "-i",
        str(physical_gpu_id),
        "--query-gpu=index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader",
    ]

    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return "nvidia-smi 命令不存在"
    except subprocess.CalledProcessError as exc:
        return f"nvidia-smi 查询失败：{exc.stderr.strip()}"

    return result.stdout.strip()


def build_report() -> dict[str, Any]:
    embedding_settings = EmbeddingSettings()

    cuda_available = torch.cuda.is_available()

    visible_device_count = torch.cuda.device_count()

    report: dict[str, Any] = {
        "requested_physical_gpu_id": (embedding_settings.physical_gpu_id),
        "configured_device": (embedding_settings.device),
        "cuda_device_order": (os.environ.get("CUDA_DEVICE_ORDER")),
        "cuda_visible_devices": (os.environ.get("CUDA_VISIBLE_DEVICES")),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": (torch.version.cuda),
        "cuda_available": (cuda_available),
        "visible_device_count": (visible_device_count),
        "physical_gpu_info": (read_physical_gpu_info(embedding_settings.physical_gpu_id)),
    }

    if cuda_available and visible_device_count > 0:
        properties = torch.cuda.get_device_properties(0)

        report.update(
            {
                "logical_device_index": (torch.cuda.current_device()),
                "logical_device_name": (torch.cuda.get_device_name(0)),
                "logical_device_total_memory_gib": (
                    round(
                        properties.total_memory / 1024**3,
                        3,
                    )
                ),
                "logical_device_capability": (list(torch.cuda.get_device_capability(0))),
            }
        )

        test_tensor = torch.tensor(
            [1.0, 2.0, 3.0],
            dtype=torch.float32,
            device="cuda:0",
        )

        tensor_sum = float(test_tensor.sum().item())

        report.update(
            {
                "tensor_device": str(test_tensor.device),
                "tensor_sum": tensor_sum,
            }
        )

        del test_tensor

        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    passed = all(
        [
            report["requested_physical_gpu_id"] == 2,
            report["configured_device"] == "cuda:0",
            report["cuda_visible_devices"] == "2",
            report["cuda_available"] is True,
            report["visible_device_count"] == 1,
            report.get("logical_device_index") == 0,
            report.get("tensor_device") == "cuda:0",
            report.get("tensor_sum") == 6.0,
        ]
    )

    report["passed"] = passed

    return report


def main() -> None:
    project_settings = get_settings()

    report = build_report()

    report_path: Path = project_settings.report_dir / "gpu_preflight_report.json"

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

    print("\n===== GPU 2 隔离检查 =====")

    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"\n报告文件：{report_path}")

    if not report["passed"]:
        raise SystemExit("\nFAIL：GPU 2 隔离检查失败。")

    print("\nPASS：物理 GPU 2 已映射为逻辑 cuda:0。")


if __name__ == "__main__":
    main()
