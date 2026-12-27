"""한국어 문장에서 유형별로 정보를 찾아 표기를 통일한다."""

import re


# 이메일 아이디에는 점, 밑줄, +, -를 허용한다. 영문 도메인 뒤의 한글은 제외한다.
EMAIL_PATTERN = re.compile(
    r"(?P<private>[a-zA-Z0-9_+-]+(?:\.[a-zA-Z0-9_+-]+)*)@(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}"
)
# 국내 전화번호의 두 구분자는 같은 하이픈 또는 공백이어야 한다.
# (?:...)는 번호가 없는 그룹이므로 \1은 첫 캡처 그룹 ([- ])의 구분자를 가리킨다.
# private은 마스킹할 숫자 3~4자리이고, 양끝의 부정형 탐색은 인접한 숫자를 제외한다.
PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:02|0[1-9]\d)([- ])(?P<private>\d{3,4})\1\d{4}(?!\d)"
)


def extract_emails(text: str) -> list[str]:
    return [match.group() for match in EMAIL_PATTERN.finditer(text)]


def extract_phones(text: str) -> list[str]:
    return [match.group().replace(" ", "-") for match in PHONE_PATTERN.finditer(text)]


def extract_dates(text: str) -> list[str]:
    # 네 자리 연도 뒤에 한글 연월일 또는 같은 구분자(-, /)로 연결된 월·일을 찾는다.
    # 월과 일은 한두 자리까지 허용하고 달력상의 유효성은 검사하지 않는다.
    pattern = r"(?<!\d)\d{4}(?:년 *\d{1,2}월 *\d{1,2}일|([-/])\d{1,2}\1\d{1,2}(?!\d))"
    dates = []
    for match in re.finditer(pattern, text):
        # 찾은 날짜에서 구분자를 제외하고 연·월·일에 해당하는 숫자 세 묶음만 읽는다.
        year, month, day = re.findall(r"\d+", match.group())
        dates.append(f"{year}-{month.zfill(2)}-{day.zfill(2)}")
    return dates


def _normalize_amount(raw: str) -> int:
    """통화 환산 없이 원화와 달러의 정수 금액을 구한다."""
    value = raw.removeprefix("$").removesuffix("원").replace(",", "").replace(" ", "")
    total = 0
    if "억" in value:
        hundred_millions, value = value.split("억")
        total = int(hundred_millions) * 100_000_000
        if not value:
            return total

    if value.endswith("천만"):
        return total + int(value.removesuffix("천만")) * 10_000_000
    if value.endswith("만"):
        return total + int(value.removesuffix("만")) * 10_000
    return total + int(value)


def extract_amounts(text: str) -> list[int]:
    # 달러는 $ 뒤의 정수, 원화는 원으로 끝나는 정수를 찾고 천 단위 쉼표를 포함한다.
    # '1억 2천만원'처럼 억과 만 단위가 이어진 금액은 한 덩어리로 찾는다.
    pattern = (
        r"\$\d+(?:,\d{3})*"
        r"|(?<!\d)\d+(?:,\d{3})*(?:억(?: *\d+천?만)?|천?만)?원"
    )
    return [_normalize_amount(raw) for raw in re.findall(pattern, text)]


def extract_urls(text: str) -> list[str]:
    # HTTP(S) 도메인과 뒤따르는 영문·숫자 기반 경로, 검색 조건, # 위치를 포함한다.
    # 한글 조사와 괄호는 제외하고 주소 끝에 붙은 문장부호를 떼어 낸다.
    pattern = r"https?://(?:[a-z0-9-]+\.)+[a-z]{2,}(?:[/?#][a-z0-9._~:/?#%&=+-]*)?"
    return [url.rstrip(".?") for url in re.findall(pattern, text, re.IGNORECASE | re.ASCII)]
