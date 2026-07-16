from __future__ import annotations

CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

SMALL_UNITS = {
    "十": 10,
    "百": 100,
    "千": 1000,
}


def chinese_number_to_int(value: str) -> int | None:
    """将中文数字或阿拉伯数字转换成整数。

    支持示例：
    一       -> 1
    十       -> 10
    十一     -> 11
    二十     -> 20
    一百零二 -> 102
    一千零一 -> 1001
    123      -> 123
    """

    text = value.strip()

    if not text:
        return None

    if text.isdigit():
        return int(text)

    total = 0
    section = 0
    number = 0

    for char in text:
        if char in CHINESE_DIGITS:
            number = CHINESE_DIGITS[char]
            continue

        if char in SMALL_UNITS:
            unit = SMALL_UNITS[char]

            if number == 0:
                number = 1

            section += number * unit
            number = 0
            continue

        if char == "万":
            section += number
            total += section * 10000
            section = 0
            number = 0
            continue

        return None

    return total + section + number
