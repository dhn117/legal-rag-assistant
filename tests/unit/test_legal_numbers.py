from legal_rag.chunking.numbers import (
    chinese_number_to_int,
)


def test_chinese_number_conversion() -> None:
    assert chinese_number_to_int("一") == 1
    assert chinese_number_to_int("十") == 10
    assert chinese_number_to_int("十一") == 11
    assert chinese_number_to_int("二十") == 20
    assert chinese_number_to_int("一百零二") == 102
    assert chinese_number_to_int("一千零一") == 1001
    assert chinese_number_to_int("123") == 123


def test_invalid_chinese_number() -> None:
    assert chinese_number_to_int("") is None
    assert chinese_number_to_int("测试") is None
