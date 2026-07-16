from legal_rag.ingestion.classifier import (
    canonicalize_title,
    classify_partition,
    detect_region_info,
    extract_target_law_title,
)


def test_canonicalize_version_title() -> None:
    assert canonicalize_title("中华人民共和国宪法（2018年修正文本）") == "中华人民共和国宪法"

    assert canonicalize_title("中华人民共和国宪法（1982年）") == "中华人民共和国宪法"


def test_extract_target_law() -> None:
    assert extract_target_law_title("中华人民共和国宪法修正案（2018年）") == "中华人民共和国宪法"

    assert (
        extract_target_law_title("关于修改《中华人民共和国立法法》的决定") == "中华人民共和国立法法"
    )


def test_detect_national_region() -> None:
    region = detect_region_info(
        jurisdiction_level="national",
        authority=("全国人民代表大会常务委员会"),
        title="中华人民共和国测试法",
    )

    assert region.region_name == "全国"
    assert region.region_level == "national"


def test_detect_local_region() -> None:
    region = detect_region_info(
        jurisdiction_level="local",
        authority=("广东省深圳市人民代表大会常务委员会"),
        title="深圳经济特区测试条例",
    )

    assert "深圳市" in region.region_name
    assert region.province_name == "广东省"
    assert region.region_level == "city"


def test_current_core_partition() -> None:
    partition = classify_partition(
        status="effective",
        jurisdiction_level="national",
        document_type="法律",
        document_form="consolidated_text",
        is_latest_effective_in_group=True,
    )

    assert partition == "current_core"


def test_old_effective_version_is_history() -> None:
    partition = classify_partition(
        status="effective",
        jurisdiction_level="national",
        document_type="法律",
        document_form="consolidated_text",
        is_latest_effective_in_group=False,
    )

    assert partition == "history"


def test_amendment_is_supplemental() -> None:
    partition = classify_partition(
        status="effective",
        jurisdiction_level="national",
        document_type="宪法",
        document_form="amendment",
        is_latest_effective_in_group=False,
    )

    assert partition == "current_supplemental"


def test_unknown_is_quarantine() -> None:
    partition = classify_partition(
        status="unknown",
        jurisdiction_level="local",
        document_type="地方性法规",
        document_form="consolidated_text",
        is_latest_effective_in_group=False,
    )

    assert partition == "quarantine"
