"""동일한 NSMC 평가 리뷰에서 학습량별 TF-IDF 분류와 규칙 기반 분석을 비교한다."""

from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from sentiment import load_lexicon
from sentiment_evaluation import evaluate_sentiment, load_reviews


def check_split(train, test):
    """ID가 다르더라도 공백과 대소문자만 다른 리뷰가 평가에 섞이지 않게 한다."""
    test_ids = {row["id"] for row in test}
    test_texts = {"".join(row["document"].split()).lower() for row in test}
    for row in train:
        text = "".join(row["document"].split()).lower()
        if row["id"] in test_ids or text in test_texts:
            raise ValueError(f"평가 데이터와 겹치는 학습 리뷰입니다. ID {row['id']}")


def evaluate_tfidf(train, test):
    # 조사나 어미가 달라도 공통 부분을 찾도록 연속된 글자 2~4개를 사용한다.
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 4)),
        LogisticRegression(solver="liblinear", random_state=42),
    )
    # 글자 조합 목록과 IDF 가중치도 현재 학습 묶음에서만 계산한다.
    model.fit([row["document"] for row in train], [row["label"] for row in train])
    predictions = model.predict([row["document"] for row in test])
    expected = [row["label"] for row in test]
    return accuracy_score(expected, predictions), f1_score(expected, predictions, pos_label="1")


if __name__ == "__main__":
    train = load_reviews("nsmc_train.tsv")
    test = load_reviews()
    check_split(train, test)
    rule_accuracy, rule_f1, _ = evaluate_sentiment(test, load_lexicon(), use_rules=True)

    print(f"감성 분석 비교 (공통 평가 리뷰 {len(test):,}건, 긍정 기준 F1)")
    print(f"규칙 기반 (고정)  정확도 {rule_accuracy:.2%}  F1 {rule_f1:.2%}")
    print("TF-IDF 학습 리뷰 수\t정확도\tF1")
    for size in (10, 50, 100, 500, 1000):
        # 파일에 부정과 긍정을 번갈아 배치해 작은 묶음이 큰 묶음에 포함된다.
        sample = train[:size]
        counts = Counter(row["label"] for row in sample)
        if counts != {"0": size // 2, "1": size // 2}:
            raise ValueError(f"학습 리뷰 {size}건의 긍정·부정 구성을 확인하세요.")
        accuracy, f1 = evaluate_tfidf(sample, test)
        print(f"{size:>18,}\t{accuracy:.2%}\t{f1:.2%}")
