"""같은 NSMC 테스트 리뷰에서 감성 규칙 적용 전후의 성능을 비교한다."""

import csv
from pathlib import Path

from sentiment import analyze_sentiment, load_lexicon


def load_reviews(filename="nsmc_test.tsv"):
    path = Path(__file__).parent / "data" / filename
    with path.open(encoding="utf-8", newline="") as file:
        # 리뷰 안의 따옴표는 원문 그대로 읽고 탭만 열 구분자로 사용한다.
        return list(csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE))


def evaluate_sentiment(reviews, lexicon, *, use_rules):
    """정확도, 긍정 기준 F1, 오분류 목록을 반환한다."""
    if not reviews:
        raise ValueError("평가할 리뷰가 없습니다.")

    labels = {"1": "긍정", "0": "부정"}
    true_positive = 0
    errors = []

    for review in reviews:
        text = review["document"]
        expected = labels[review["label"]]
        score, predicted = analyze_sentiment(text, lexicon, use_rules=use_rules)
        if predicted != expected:
            errors.append((review["id"], text, expected, predicted, score))
        elif predicted == "긍정":
            true_positive += 1

    accuracy = (len(reviews) - len(errors)) / len(reviews)
    # 이진 분류에서 오분류 수는 거짓 긍정(FP)과 거짓 부정(FN)의 합이다.
    denominator = 2 * true_positive + len(errors)
    f1 = 2 * true_positive / denominator if denominator else 0.0
    return accuracy, f1, errors


if __name__ == "__main__":
    reviews = load_reviews()
    lexicon = load_lexicon()
    before = evaluate_sentiment(reviews, lexicon, use_rules=False)
    after = evaluate_sentiment(reviews, lexicon, use_rules=True)

    print(f"감성 분석 평가 ({len(reviews)}건, 긍정 기준 F1)")
    for mode, (accuracy, f1, errors) in [("사전만", before), ("규칙 적용", after)]:
        print(f"{mode}  정확도 {accuracy:.2%}  F1 {f1:.2%}  오분류 {len(errors)}건")

    before_ids = {error[0] for error in before[2]}
    after_ids = {error[0] for error in after[2]}
    print(f"오답 → 정답 {len(before_ids - after_ids)}건 / 정답 → 오답 {len(after_ids - before_ids)}건")

    print("\n규칙 적용 후 오분류 예시 (앞 10건)")
    for review_id, text, expected, predicted, score in after[2][:10]:
        print(f"[{review_id}] {text}")
        print(f"  정답 {expected} / 예측 {predicted} / 점수 {score}")
