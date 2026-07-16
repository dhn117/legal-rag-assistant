from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

CORE_DOCUMENT_TYPES = frozenset(
    {
        "宪法",
        "法律",
        "行政法规",
        "司法解释",
        "法律解释",
        "监察法规",
    }
)

PRIMARY_DOCUMENT_FORMS = frozenset(
    {
        "consolidated_text",
        "interpretation",
    }
)

VERSION_ANNOTATION_HINTS = (
    "年",
    "修正",
    "修订",
    "修改",
    "文本",
    "版",
    "施行",
    "试行",
    "暂行",
)

PROVINCE_NAMES = (
    "北京市",
    "天津市",
    "上海市",
    "重庆市",
    "河北省",
    "山西省",
    "辽宁省",
    "吉林省",
    "黑龙江省",
    "江苏省",
    "浙江省",
    "安徽省",
    "福建省",
    "江西省",
    "山东省",
    "河南省",
    "湖北省",
    "湖南省",
    "广东省",
    "海南省",
    "四川省",
    "贵州省",
    "云南省",
    "陕西省",
    "甘肃省",
    "青海省",
    "台湾省",
    "内蒙古自治区",
    "广西壮族自治区",
    "西藏自治区",
    "宁夏回族自治区",
    "新疆维吾尔自治区",
    "香港特别行政区",
    "澳门特别行政区",
)

PROVINCE_ALIASES = {
    "北京": "北京市",
    "天津": "天津市",
    "上海": "上海市",
    "重庆": "重庆市",
    "河北": "河北省",
    "山西": "山西省",
    "辽宁": "辽宁省",
    "吉林": "吉林省",
    "黑龙江": "黑龙江省",
    "江苏": "江苏省",
    "浙江": "浙江省",
    "安徽": "安徽省",
    "福建": "福建省",
    "江西": "江西省",
    "山东": "山东省",
    "河南": "河南省",
    "湖北": "湖北省",
    "湖南": "湖南省",
    "广东": "广东省",
    "海南": "海南省",
    "四川": "四川省",
    "贵州": "贵州省",
    "云南": "云南省",
    "陕西": "陕西省",
    "甘肃": "甘肃省",
    "青海": "青海省",
    "台湾": "台湾省",
    "内蒙古": "内蒙古自治区",
    "广西": "广西壮族自治区",
    "西藏": "西藏自治区",
    "宁夏": "宁夏回族自治区",
    "新疆": "新疆维吾尔自治区",
    "香港": "香港特别行政区",
    "澳门": "澳门特别行政区",
}

TRAILING_ANNOTATION_PATTERN = re.compile(r"\s*[（(]([^（）()]{1,60})[）)]\s*$")

BOOK_TITLE_PATTERN = re.compile(r"《([^》]{2,120})》")

REGION_AUTHORITY_PATTERN = re.compile(
    r"(?P<region>"
    r"[\u4e00-\u9fff]{2,30}?"
    r"(?:特别行政区|自治区|自治州|自治县|自治旗|"
    r"地区|省|市|盟|县|旗|区)"
    r")"
    r"(?="
    r"人民代表大会|人大常委会|人民政府|人民法院|"
    r"人民检察院|监察委员会|司法局|委员会|"
    r"人民代表大会常务委员会"
    r")"
)


@dataclass(frozen=True)
class RegionInfo:
    region_name: str
    province_name: str | None
    region_level: str


def normalize_spaces(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def canonicalize_title(title: str) -> str:
    """删除标题末尾仅用于表示版本的括号说明。"""

    canonical = normalize_spaces(title)

    while True:
        match = TRAILING_ANNOTATION_PATTERN.search(canonical)

        if match is None:
            break

        annotation = match.group(1)

        if not any(hint in annotation for hint in VERSION_ANNOTATION_HINTS):
            break

        canonical = canonical[: match.start()].strip()

    return canonical


def extract_target_law_title(
    title: str,
) -> str | None:
    """从修改决定或修正案标题中提取目标法律名称。"""

    book_title_match = BOOK_TITLE_PATTERN.search(title)

    if book_title_match is not None:
        return normalize_spaces(book_title_match.group(1))

    if "修正案" in title:
        target = title.split(
            "修正案",
            maxsplit=1,
        )[0].strip()

        return target or None

    return None


def extract_province_name(
    text: str,
) -> str | None:
    for province_name in sorted(
        PROVINCE_NAMES,
        key=len,
        reverse=True,
    ):
        if province_name in text:
            return province_name

    for alias, province_name in sorted(
        PROVINCE_ALIASES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if alias in text:
            return province_name

    return None


def infer_region_level(
    region_name: str,
) -> str:
    if region_name in PROVINCE_NAMES:
        return "province"

    if region_name.endswith(("自治州", "地区", "盟")):
        return "prefecture"

    if region_name.endswith("市"):
        return "city"

    if region_name.endswith(("自治县", "县", "自治旗", "旗")):
        return "county"

    if region_name.endswith("区"):
        return "district"

    return "local_unknown"


def detect_region_info(
    jurisdiction_level: str,
    authority: str,
    title: str,
) -> RegionInfo:
    if jurisdiction_level == "national":
        return RegionInfo(
            region_name="全国",
            province_name=None,
            region_level="national",
        )

    search_texts = (
        authority,
        title,
    )

    for text in search_texts:
        match = REGION_AUTHORITY_PATTERN.search(text)

        if match is None:
            continue

        region_name = normalize_spaces(match.group("region"))

        return RegionInfo(
            region_name=region_name,
            province_name=extract_province_name(region_name)
            or extract_province_name(authority)
            or extract_province_name(title),
            region_level=infer_region_level(region_name),
        )

    province_name = extract_province_name(authority) or extract_province_name(title)

    if province_name is not None:
        return RegionInfo(
            region_name=province_name,
            province_name=province_name,
            region_level="province",
        )

    return RegionInfo(
        region_name="地方地区未识别",
        province_name=None,
        region_level="local_unknown",
    )


def build_version_group_id(
    canonical_title: str,
    document_type: str,
    jurisdiction_level: str,
    region_name: str,
) -> str:
    scope = "national" if jurisdiction_level == "national" else region_name

    raw_key = "|".join(
        [
            canonical_title,
            document_type,
            jurisdiction_level,
            scope,
        ]
    )

    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    return f"vgrp_{digest[:24]}"


def classify_partition(
    *,
    status: str,
    jurisdiction_level: str,
    document_type: str,
    document_form: str,
    is_latest_effective_in_group: bool,
) -> str:
    """为文档选择唯一数据分区。"""

    if status in {
        "unknown",
        "not_yet_effective",
    }:
        return "quarantine"

    if status in {
        "amended",
        "repealed",
    }:
        return "history"

    is_primary_form = document_form in PRIMARY_DOCUMENT_FORMS

    # 同一法律版本组中旧的完整文本进入历史库。
    if status == "effective" and is_primary_form and not is_latest_effective_in_group:
        return "history"

    if jurisdiction_level == "local":
        return "local_current"

    if (
        jurisdiction_level == "national"
        and document_type in CORE_DOCUMENT_TYPES
        and is_primary_form
        and is_latest_effective_in_group
    ):
        return "current_core"

    if jurisdiction_level == "national" and status == "effective":
        return "current_supplemental"

    return "quarantine"
