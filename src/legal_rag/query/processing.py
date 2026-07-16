from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal

from legal_rag.query.config import QueryProcessingSettings

RouteType = Literal[
    "current_core",
    "current_supplemental",
    "unsupported_history",
    "unsupported_local",
    "off_topic",
]


LEGAL_KEYWORDS = (
    "法律",
    "法规",
    "法条",
    "合同",
    "劳动",
    "用工",
    "工资",
    "报酬",
    "试用期",
    "赔偿",
    "补偿",
    "解除",
    "辞退",
    "社保",
    "仲裁",
    "诉讼",
    "责任",
    "权利",
    "义务",
    "规定",
    "用人单位",
    "劳动者",
    "非全日制",
    "第",
    "条",
)

HISTORY_KEYWORDS = (
    "旧法",
    "旧版",
    "历史版本",
    "废止",
    "失效",
    "已经废止",
    "修订前",
    "修改前",
    "当时",
    "以前规定",
    "原规定",
)

SUPPLEMENTAL_KEYWORDS = (
    "修改决定",
    "修正案",
    "法律解释",
    "司法解释",
    "答复",
    "批复",
    "决定",
)

REGION_KEYWORDS = (
    "北京",
    "上海",
    "天津",
    "重庆",
    "河北",
    "山西",
    "辽宁",
    "吉林",
    "黑龙江",
    "江苏",
    "浙江",
    "安徽",
    "福建",
    "江西",
    "山东",
    "河南",
    "湖北",
    "湖南",
    "广东",
    "海南",
    "四川",
    "贵州",
    "云南",
    "陕西",
    "甘肃",
    "青海",
    "台湾",
    "内蒙古",
    "广西",
    "西藏",
    "宁夏",
    "新疆",
    "深圳",
    "广州",
    "杭州",
    "南京",
    "成都",
    "武汉",
)


@dataclass(frozen=True, slots=True)
class QueryRoute:
    """查询路由结果。"""

    original_query: str
    normalized_query: str
    rewritten_query: str
    route_type: RouteType
    in_scope: bool
    supported: bool
    dataset_partitions: tuple[str, ...]
    statuses: tuple[str, ...]
    matched_legal_keywords: tuple[str, ...]
    matched_history_keywords: tuple[str, ...]
    matched_supplemental_keywords: tuple[str, ...]
    matched_regions: tuple[str, ...]
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_query": self.original_query,
            "normalized_query": self.normalized_query,
            "rewritten_query": self.rewritten_query,
            "route_type": self.route_type,
            "in_scope": self.in_scope,
            "supported": self.supported,
            "dataset_partitions": list(self.dataset_partitions),
            "statuses": list(self.statuses),
            "matched_legal_keywords": list(self.matched_legal_keywords),
            "matched_history_keywords": list(self.matched_history_keywords),
            "matched_supplemental_keywords": list(self.matched_supplemental_keywords),
            "matched_regions": list(self.matched_regions),
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
        }


def normalize_query(
    query: str,
    *,
    max_chars: int,
) -> str:
    normalized = unicodedata.normalize("NFKC", query)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    if len(normalized) > max_chars:
        normalized = normalized[:max_chars].strip()

    return normalized


def find_keywords(
    query: str,
    keywords: tuple[str, ...],
) -> tuple[str, ...]:
    return tuple(keyword for keyword in keywords if keyword in query)


def has_article_expression(query: str) -> bool:
    return bool(
        re.search(
            r"第[一二三四五六七八九十百千万零〇0-9]+条",
            query,
        )
    )


def unique_terms(
    terms: list[str],
) -> tuple[str, ...]:
    result: list[str] = []

    for term in terms:
        normalized = term.strip()
        if normalized and normalized not in result:
            result.append(normalized)

    return tuple(result)


def rewrite_query_for_retrieval(
    query: str,
) -> str:
    terms = [query]

    if "试用期" in query and "劳动合同" not in query:
        terms.append("劳动合同")

    if "试用期" in query and any(word in query for word in ("多久", "多长", "最长")):
        terms.extend(["试用期最长", "不得超过", "期限"])

    if "非全日制" in query and "试用期" in query:
        terms.extend(["非全日制用工", "不得约定试用期"])

    if "违法约定试用期" in query or ("违法" in query and "试用期" in query):
        terms.extend(["法律责任", "责令改正", "赔偿金"])

    if "不满三个月" in query and "试用期" in query:
        terms.extend(["劳动合同期限不满三个月", "不得约定试用期"])

    if "辞退" in query:
        terms.extend(["解除劳动合同", "经济补偿", "赔偿"])

    return " ".join(unique_terms(terms))


def route_query(
    *,
    query: str,
    settings: QueryProcessingSettings | None = None,
) -> QueryRoute:
    if settings is None:
        settings = QueryProcessingSettings()

    normalized_query = normalize_query(
        query,
        max_chars=settings.max_query_chars,
    )

    legal_matches = find_keywords(
        normalized_query,
        LEGAL_KEYWORDS,
    )

    history_matches = find_keywords(
        normalized_query,
        HISTORY_KEYWORDS,
    )

    supplemental_matches = find_keywords(
        normalized_query,
        SUPPLEMENTAL_KEYWORDS,
    )

    region_matches = find_keywords(
        normalized_query,
        REGION_KEYWORDS,
    )

    in_scope = bool(legal_matches) or has_article_expression(normalized_query)

    if settings.enable_rewrite:
        rewritten_query = rewrite_query_for_retrieval(normalized_query)
    else:
        rewritten_query = normalized_query

    if not normalized_query:
        return QueryRoute(
            original_query=query,
            normalized_query=normalized_query,
            rewritten_query=rewritten_query,
            route_type="off_topic",
            in_scope=False,
            supported=False,
            dataset_partitions=(),
            statuses=(),
            matched_legal_keywords=(),
            matched_history_keywords=(),
            matched_supplemental_keywords=(),
            matched_regions=(),
            reasons=("问题为空",),
            warnings=(),
        )

    if not in_scope:
        return QueryRoute(
            original_query=query,
            normalized_query=normalized_query,
            rewritten_query=rewritten_query,
            route_type="off_topic",
            in_scope=False,
            supported=False,
            dataset_partitions=(),
            statuses=(),
            matched_legal_keywords=legal_matches,
            matched_history_keywords=history_matches,
            matched_supplemental_keywords=supplemental_matches,
            matched_regions=region_matches,
            reasons=("未命中法律领域关键词",),
            warnings=(),
        )

    if history_matches:
        return QueryRoute(
            original_query=query,
            normalized_query=normalized_query,
            rewritten_query=rewritten_query,
            route_type="unsupported_history",
            in_scope=True,
            supported=False,
            dataset_partitions=("history",),
            statuses=("repealed", "amended"),
            matched_legal_keywords=legal_matches,
            matched_history_keywords=history_matches,
            matched_supplemental_keywords=supplemental_matches,
            matched_regions=region_matches,
            reasons=("识别为历史法规或旧版本查询",),
            warnings=("history 分区尚未进入默认在线索引",),
        )

    if region_matches:
        return QueryRoute(
            original_query=query,
            normalized_query=normalized_query,
            rewritten_query=rewritten_query,
            route_type="unsupported_local",
            in_scope=True,
            supported=False,
            dataset_partitions=("local_current",),
            statuses=(settings.default_status,),
            matched_legal_keywords=legal_matches,
            matched_history_keywords=history_matches,
            matched_supplemental_keywords=supplemental_matches,
            matched_regions=region_matches,
            reasons=("识别为地方性法规或地区适用问题",),
            warnings=("local_current 分区尚未进入默认在线索引",),
        )

    if supplemental_matches:
        return QueryRoute(
            original_query=query,
            normalized_query=normalized_query,
            rewritten_query=rewritten_query,
            route_type="current_supplemental",
            in_scope=True,
            supported=True,
            dataset_partitions=("current_supplemental",),
            statuses=(settings.default_status,),
            matched_legal_keywords=legal_matches,
            matched_history_keywords=history_matches,
            matched_supplemental_keywords=supplemental_matches,
            matched_regions=region_matches,
            reasons=("识别为现行补充性法律文件查询",),
            warnings=(),
        )

    return QueryRoute(
        original_query=query,
        normalized_query=normalized_query,
        rewritten_query=rewritten_query,
        route_type="current_core",
        in_scope=True,
        supported=True,
        dataset_partitions=(settings.default_partition,),
        statuses=(settings.default_status,),
        matched_legal_keywords=legal_matches,
        matched_history_keywords=history_matches,
        matched_supplemental_keywords=supplemental_matches,
        matched_regions=region_matches,
        reasons=("识别为现行中央核心法律法规查询",),
        warnings=(),
    )
