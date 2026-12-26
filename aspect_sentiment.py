"""한 문장에서 대상과 그 대상에 대한 평가를 찾아 각각 채점한다."""

import re

from sentiment import analyze_sentiment


def analyze_aspects(text: str, lexicon: dict[str, int]) -> list[tuple[str, float, str]]:
    """원문 순서대로 (대상, 점수, 판정)을 반환한다."""
    results = []
    # '맛있는데', '비싸지만', '좋고' 뒤의 공백이나 문장부호에서 평가를 나눈다.
    clauses = re.split(r"(?<=데)\s+|(?<=지만)\s+|(?<=고)\s+|[,.!?\n]+", text)
    for clause in clauses:
        # '음식은 맛있는데'에서 조사 앞의 '음식'과 뒤의 평가 표현을 분리한다.
        match = re.fullmatch(r"([가-힣]+)[은는이가]\s+(.+)", clause.strip())
        if not match:
            continue

        aspect, expression = match.groups()
        # '비싼데 → 비싼', '맛있는데 → 맛있는'으로 사전에서 찾을 수 있게 한다.
        score, label = analyze_sentiment(expression.removesuffix("데"), lexicon)
        results.append((aspect, score, label))
    return results
