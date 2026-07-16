from legal_rag.query import (
    QueryProcessingSettings,
    normalize_query,
    rewrite_query_for_retrieval,
    route_query,
)


def test_normalize_query() -> None:
    result = normalize_query(
        "  劳动合同   试用期　最长多久  ",
        max_chars=100,
    )

    assert result == "劳动合同 试用期 最长多久"


def test_rewrite_probation_query() -> None:
    result = rewrite_query_for_retrieval("试用期最长多久")

    assert "劳动合同" in result
    assert "试用期最长" in result
    assert "不得超过" in result


def test_route_current_core_query() -> None:
    route = route_query(
        query="劳动合同试用期最长多久",
        settings=QueryProcessingSettings(),
    )

    assert route.in_scope is True
    assert route.supported is True
    assert route.route_type == "current_core"
    assert route.dataset_partitions == ("current_core",)
    assert route.statuses == ("effective",)
    assert "劳动" in route.matched_legal_keywords


def test_route_off_topic_query() -> None:
    route = route_query(
        query="今天北京天气怎么样",
        settings=QueryProcessingSettings(),
    )

    assert route.in_scope is False
    assert route.supported is False
    assert route.route_type == "off_topic"


def test_route_history_query() -> None:
    route = route_query(
        query="劳动合同法修改前试用期怎么规定",
        settings=QueryProcessingSettings(),
    )

    assert route.in_scope is True
    assert route.supported is False
    assert route.route_type == "unsupported_history"
    assert route.dataset_partitions == ("history",)


def test_route_local_query() -> None:
    route = route_query(
        query="北京劳动合同试用期有什么地方规定",
        settings=QueryProcessingSettings(),
    )

    assert route.in_scope is True
    assert route.supported is False
    assert route.route_type == "unsupported_local"
    assert route.dataset_partitions == ("local_current",)
    assert "北京" in route.matched_regions


def test_route_supplemental_query() -> None:
    route = route_query(
        query="劳动合同法修改决定有哪些内容",
        settings=QueryProcessingSettings(),
    )

    assert route.in_scope is True
    assert route.supported is True
    assert route.route_type == "current_supplemental"
    assert route.dataset_partitions == ("current_supplemental",)
