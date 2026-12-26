"""문장별로 정규화된 추출 결과와 정답을 비교한다."""

import json
from collections import Counter
from pathlib import Path

import extraction


EXTRACTORS = {
    "email": extraction.extract_emails,
    "phone": extraction.extract_phones,
    "date": extraction.extract_dates,
    "amount": extraction.extract_amounts,
    "url": extraction.extract_urls,
}


def evaluate_extraction(cases):
    results = {}
    failures = []
    for kind, extract in EXTRACTORS.items():
        correct = predicted = expected = 0
        for case in cases:
            answers = [
                answer["normalized"]
                for answer in case["answers"]
                if answer["type"] == kind
            ]
            values = extract(case["text"])
            # 같은 값이 반복되면 정답과 추출 결과에 공통으로 있는 횟수만 인정한다.
            matches = (Counter(answers) & Counter(values)).total()
            correct += matches
            predicted += len(values)
            expected += len(answers)
            if matches != len(answers) or matches != len(values):
                failures.append((kind, case["text"], answers, values))

        results[kind] = {
            "correct": correct,
            "predicted": predicted,
            "expected": expected,
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / expected if expected else 0.0,
        }
    return results, failures


if __name__ == "__main__":
    path = Path(__file__).parent / "data" / "extraction_cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    results, failures = evaluate_extraction(cases)

    print(f"정보 추출 평가 ({len(cases)}문장)")
    print("유형\t일치\t추출\t정답\t정밀도\t재현율")
    for kind, row in results.items():
        print(
            f"{kind}\t{row['correct']}\t{row['predicted']}\t{row['expected']}\t"
            f"{row['precision']:.2%}\t{row['recall']:.2%}"
        )

    print(f"\n실패 사례 ({len(failures)}건)")
    for kind, text, answers, values in failures:
        print(f"[{kind}] {text}")
        print(f"  정답 {answers} / 추출 {values}")
