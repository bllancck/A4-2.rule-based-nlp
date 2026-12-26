"""전체 리뷰 수를 늘려 가며 5겹 교차 검증으로 규칙 기반과 TF-IDF를 비교한다."""

from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from sentiment import analyze_sentiment, load_lexicon
from sentiment_evaluation import load_reviews


FOLDS = 5


def check_split(train, test):
    """ID가 다르더라도 공백과 대소문자만 다른 리뷰가 평가에 섞이지 않게 한다."""
    test_ids = {row["id"] for row in test}
    test_texts = {"".join(row["document"].split()).lower() for row in test}
    for row in train:
        text = "".join(row["document"].split()).lower()
        if row["id"] in test_ids or text in test_texts:
            raise ValueError(f"평가 데이터와 겹치는 학습 리뷰입니다. ID {row['id']}")


def predict_tfidf(train, test):
    # 조사나 어미가 달라도 공통 부분을 찾도록 연속된 글자 2~4개를 사용한다.
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 4)),
        LogisticRegression(solver="liblinear", random_state=42),
    )
    # 글자 조합 목록과 IDF 가중치도 현재 학습 묶음에서만 계산한다.
    model.fit([row["document"] for row in train], [row["label"] for row in train])
    return model.predict([row["document"] for row in test])


def compare_reviews(reviews, lexicon):
    """각 리뷰가 평가용일 때 얻은 예측만 모아 두 방식의 점수를 계산한다."""
    labels = [row["label"] for row in reviews]
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=42)
    expected = []
    rule_predictions = []
    tfidf_predictions = []

    for train_indices, test_indices in folds.split(reviews, labels):
        train = [reviews[i] for i in train_indices]
        test = [reviews[i] for i in test_indices]
        check_split(train, test)

        # 두 방식 모두 이번 회차에 학습에서 빼 둔 리뷰만 판정한다.
        tfidf_predictions.extend(predict_tfidf(train, test))
        for row in test:
            expected.append(row["label"])
            _, label = analyze_sentiment(row["document"], lexicon, use_rules=True)
            rule_predictions.append("1" if label == "긍정" else "0")

    test_size = len(reviews) // FOLDS
    for method, train_size, predictions in [
        ("규칙 기반", 0, rule_predictions),
        ("TF-IDF", len(reviews) - test_size, tfidf_predictions),
    ]:
        accuracy = accuracy_score(expected, predictions)
        f1 = f1_score(expected, predictions, pos_label="1")
        yield method, train_size, test_size, len(predictions), accuracy, f1


if __name__ == "__main__":
    reviews = load_reviews("nsmc_train.tsv")
    lexicon = load_lexicon()

    print(f"감성 분석 비교 ({FOLDS}겹 교차 검증, 회차마다 두 방식이 같은 리뷰 평가)")
    print("전체(건)  회당 학습  회당 평가  최종 채점  정확도  긍정 F1  방식")
    for size in (10, 50, 100, 500, 1000):
        # 파일에 부정과 긍정을 번갈아 배치해 작은 묶음이 큰 묶음에 포함된다.
        sample = reviews[:size]
        counts = Counter(row["label"] for row in sample)
        if counts != {"0": size // 2, "1": size // 2}:
            raise ValueError(f"전체 리뷰 {size}건의 긍정·부정 구성을 확인하세요.")
        for method, train_size, test_size, total, accuracy, f1 in compare_reviews(sample, lexicon):
            print(
                f"{size:>8,}  {train_size:>9,}  {test_size:>9,}  {total:>9,}  "
                f"{accuracy:>6.2%}  {f1:>7.2%}  {method}"
            )
