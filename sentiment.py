"""KNU 감성사전과 영화 리뷰용 단어의 점수를 합산해 문장의 감성을 판단한다."""

import re
from collections import defaultdict
from pathlib import Path


DATA_DIR = Path(__file__).parent / "data"


def _read_scores(path: Path) -> dict[str, int]:
    scores = defaultdict(list)
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            # 원본에는 여러 단어로 된 표현이 있어 마지막 공백이나 탭에서만 나눈다.
            word, score = line.rsplit(maxsplit=1)
            scores[word.strip()].append(int(score))

    # 같은 점수의 중복은 한 번만 남기고, 점수가 서로 다른 표현은 제외한다.
    return {word: values[0] for word, values in scores.items() if len(set(values)) == 1}


def load_lexicon() -> dict[str, int]:
    """긍정 또는 부정 점수가 있는 한국어 단어를 반환한다."""
    knu = _read_scores(DATA_DIR / "SentiWord_Dict.txt")
    movie = _read_scores(DATA_DIR / "movie_words.txt")
    if knu.keys() & movie.keys():
        raise ValueError("영화 리뷰용 단어가 KNU 감성사전과 중복됩니다.")

    # 한글 음절로만 이루어진 한 단어를 고르고, 어구와 이모티콘은 제외한다.
    lexicon = {
        word: score
        for word, score in knu.items()
        if re.fullmatch(r"[가-힣]+", word) and score != 0
    }
    lexicon.update(movie)
    return lexicon


def _word_score(token: str, lexicon: dict[str, int]) -> int:
    """원문을 먼저 조회하고, 없으면 자주 쓰는 어미와 조사를 바꿔 한 번만 채점한다."""
    if token in lexicon:
        return lexicon[token]

    # '좋았지만 → 좋다', '지루했다 → 지루하다'처럼 어미와 과거형을 함께 처리한다.
    for ending in ("습니다", "아요", "어요", "지만", "는데", "지", "고", "은", "는", "다", "요"):
        if token.endswith(ending):
            stem = token.removesuffix(ending)
            if stem.endswith(("았", "었")):
                stem = stem[:-1]
            elif stem.endswith(("했", "해")):
                stem = stem[:-1] + "하"
            word = stem + "다"
            if word in lexicon:
                return lexicon[word]
            break

    # 명사 뒤에 붙은 표현을 떼어 '명작이다', '명작을'에서도 '명작'을 찾는다.
    for ending in ("입니다", "이다", "은", "는", "이", "가", "을", "를", "도", "다"):
        if token.endswith(ending):
            word = token.removesuffix(ending)
            if word in lexicon:
                return lexicon[word]
    return 0


def _score_with_rules(tokens: list[str], lexicon: dict[str, int]) -> float:
    """부정과 강조를 해당 단어에만 적용한 뒤 점수를 더한다."""
    total = 0
    multiplier = 1
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if token in ("안", "못"):
            multiplier *= -1
            continue
        if token in ("매우", "정말", "아주", "너무"):
            multiplier *= 1.5
            continue

        score = _word_score(token, lexicon) * multiplier
        multiplier = 1
        if score and token.endswith("지"):
            if tokens[i:i + 3] == ["않은", "것은", "아니다"]:
                # 두 부정이 상쇄된다. '아니다'의 사전 점수도 따로 더하지 않는다.
                i += 3
            elif i < len(tokens) and tokens[i].startswith("않"):
                score = -score
                i += 1
        total += score
    return total


def analyze_sentiment(
    text: str, lexicon: dict[str, int], *, use_rules: bool = True
) -> tuple[float, str]:
    """감성 점수와 판정을 반환한다. use_rules=False이면 사전 점수만 합산한다."""
    # 공백과 탭으로 이어진 한글 단어를 묶어 문장부호나 줄바꿈 너머로 규칙이 이어지지 않게 한다.
    phrases = re.findall(r"[가-힣]+(?:[ \t]+[가-힣]+)*", text)
    score = 0
    for phrase in phrases:
        tokens = phrase.split()
        if use_rules:
            score += _score_with_rules(tokens, lexicon)
        else:
            score += sum(_word_score(token, lexicon) for token in tokens)
    label = "긍정" if score > 0 else "부정"
    return score, label
