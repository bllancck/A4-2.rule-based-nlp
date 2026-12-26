"""원문에서 개인정보가 있는 위치를 찾아 민감한 부분을 별표로 가린다."""

import re

from extraction import EMAIL_PATTERN, PHONE_PATTERN


# 주민등록번호 형태의 6자리와 7자리 사이에 하이픈 또는 공백을 허용하고 뒤 7자리를 가린다.
RESIDENT_ID_PATTERN = re.compile(r"(?<!\d)\d{6}[- ]?(?P<private>\d{7})(?!\d)")

# 네 자리씩 네 묶음인 카드번호에서 가운데 두 묶음을 가린다. 구분자는 없거나 동일해야 한다.
CARD_PATTERN = re.compile(
    r"(?<!\d)\d{4}([- ]?)(?P<private>\d{4}\1\d{4})\1\d{4}(?!\d)"
)

# 시·군·구·읍·면 뒤의 도로명(로·길) 또는 지번(동·리)과 번호, 숫자형 동·층·호를 찾는다.
# '잠시', '다시' 등을 피하려고 시 이름은 세 글자 이상으로 제한하고 금액·시간·날짜는 제외한다.
ADDRESS_PATTERN = re.compile(
    r"(?:[가-힣]{2,}시|[가-힣]+[군구읍면]) +"
    r"(?P<private>[가-힣0-9]+[로길동리] +\d+(?:-\d+)?(?!\d|[,-]\d|[원초분시년월일])"
    r"(?:,? +\d+[동층호])*)"
)


def mask_personal_info(text: str) -> str:
    """원문의 길이와 구분자를 유지하며 각 패턴의 private 부분만 가린다."""
    masked = list(text)
    patterns = (PHONE_PATTERN, EMAIL_PATTERN, RESIDENT_ID_PATTERN, CARD_PATTERN, ADDRESS_PATTERN)
    for pattern in patterns:
        for match in pattern.finditer(text):
            start, end = match.span("private")
            for i in range(start, end):
                if pattern is EMAIL_PATTERN or text[i] not in " -,":
                    masked[i] = "*"
    return "".join(masked)
