from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, cast

from legal_rag.core.config import PROJECT_ROOT
from legal_rag.search.client import (
    build_elasticsearch_client,
)
from legal_rag.search.config import (
    ElasticsearchSettings,
)


def response_body(
    response: Any,
) -> dict[str, Any]:
    """提取 Elasticsearch API 的 JSON 响应体。"""

    payload = getattr(
        response,
        "body",
        response,
    )

    if not isinstance(payload, dict):
        raise TypeError("Elasticsearch 响应体不是 JSON 对象")

    return cast(
        dict[str, Any],
        payload,
    )


def collect_plugin_names(
    nodes_response: dict[str, Any],
) -> list[str]:
    """收集所有节点安装的插件名称。"""

    nodes = nodes_response.get(
        "nodes",
        {},
    )

    if not isinstance(nodes, dict):
        return []

    names: set[str] = set()

    for node_payload in nodes.values():
        if not isinstance(
            node_payload,
            dict,
        ):
            continue

        plugins = node_payload.get(
            "plugins",
            [],
        )

        if not isinstance(plugins, list):
            continue

        for plugin in plugins:
            if not isinstance(
                plugin,
                dict,
            ):
                continue

            name = str(
                plugin.get(
                    "name",
                    "",
                )
            ).strip()

            if name:
                names.add(name)

    return sorted(names)


def collect_tokens(
    analyze_response: dict[str, Any],
) -> list[str]:
    """提取 Analyze API 返回的词元。"""

    token_rows = analyze_response.get(
        "tokens",
        [],
    )

    if not isinstance(token_rows, list):
        return []

    tokens: list[str] = []

    for token_row in token_rows:
        if not isinstance(
            token_row,
            dict,
        ):
            continue

        token = str(
            token_row.get(
                "token",
                "",
            )
        ).strip()

        if token:
            tokens.append(token)

    return tokens


def parse_major_version(
    version_number: str,
) -> int:
    """从 9.4.3 等版本号中解析主版本。"""

    try:
        return int(
            version_number.split(
                ".",
                maxsplit=1,
            )[0]
        )

    except (
        ValueError,
        IndexError,
    ):
        return -1


def main() -> None:
    settings = ElasticsearchSettings()

    client = build_elasticsearch_client(settings)

    try:
        ping_result = client.ping()

        info = response_body(client.info())

        health = response_body(
            client.cluster.health(
                wait_for_status="yellow",
                timeout="10s",
            )
        )

        node_plugins = response_body(
            client.nodes.info(
                metric="plugins",
            )
        )

        analyze = response_body(
            client.indices.analyze(
                analyzer="smartcn",
                text=("中华人民共和国劳动合同法规定试用期不得随意延长"),
            )
        )

    finally:
        client.close()

    version_payload = info.get(
        "version",
        {},
    )

    if not isinstance(
        version_payload,
        dict,
    ):
        version_payload = {}

    version_number = str(
        version_payload.get(
            "number",
            "",
        )
    )

    major_version = parse_major_version(version_number)

    cluster_name = str(
        info.get(
            "cluster_name",
            "",
        )
    )

    node_name = str(
        info.get(
            "name",
            "",
        )
    )

    health_status = str(
        health.get(
            "status",
            "",
        )
    )

    health_timed_out = bool(
        health.get(
            "timed_out",
            True,
        )
    )

    number_of_nodes = int(
        health.get(
            "number_of_nodes",
            0,
        )
    )

    number_of_data_nodes = int(
        health.get(
            "number_of_data_nodes",
            0,
        )
    )

    plugin_names = collect_plugin_names(node_plugins)

    smartcn_tokens = collect_tokens(analyze)

    smartcn_installed = "analysis-smartcn" in plugin_names

    passed = all(
        [
            ping_result is True,
            cluster_name == settings.cluster_name,
            major_version == settings.expected_major_version,
            health_status
            in {
                "green",
                "yellow",
            },
            health_timed_out is False,
            number_of_nodes == 1,
            number_of_data_nodes == 1,
            smartcn_installed,
            len(smartcn_tokens) >= 2,
        ]
    )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": (datetime.now(UTC).isoformat()),
        "url": settings.url,
        "ping": ping_result,
        "node_name": node_name,
        "cluster_name": cluster_name,
        "expected_cluster_name": (settings.cluster_name),
        "version_number": version_number,
        "major_version": major_version,
        "expected_major_version": (settings.expected_major_version),
        "health_status": health_status,
        "health_timed_out": (health_timed_out),
        "number_of_nodes": number_of_nodes,
        "number_of_data_nodes": (number_of_data_nodes),
        "plugin_names": plugin_names,
        "smartcn_installed": (smartcn_installed),
        "smartcn_tokens": (smartcn_tokens),
        "smartcn_token_count": len(smartcn_tokens),
        "passed": passed,
    }

    report_path = PROJECT_ROOT / "data" / "reports" / "elasticsearch_preflight_report.json"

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

    print("\n===== Elasticsearch Python 客户端检查 =====")

    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"\n报告文件：{report_path}")

    if not passed:
        raise SystemExit("\nFAIL：Elasticsearch Python 客户端检查失败。")

    print("\nPASS：Elasticsearch、官方 Python 客户端和 SmartCN 均验证通过。")


if __name__ == "__main__":
    main()
