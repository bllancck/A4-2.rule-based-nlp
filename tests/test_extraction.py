"""추출, 마스킹, 정답 대조가 공유하는 규칙을 검증한다."""

import json
import unittest
from pathlib import Path

from evaluation import EXTRACTORS, evaluate_extraction
from extraction import extract_amounts, extract_dates, extract_emails, extract_phones, extract_urls
from masking import mask_personal_info


class ExtractionTests(unittest.TestCase):
    def test_empty_text(self):
        for kind, extract in EXTRACTORS.items():
            with self.subTest(kind=kind):
                self.assertEqual(extract(""), [])

    def test_email_preserves_case_and_tags(self):
        self.assertEqual(extract_emails("메일은 Min.ji+tag@example.org입니다."), ["Min.ji+tag@example.org"])

    def test_phone_normalization_and_order(self):
        self.assertEqual(
            extract_phones("02-123-4567 또는 010 1234 5678"),
            ["02-123-4567", "010-1234-5678"],
        )

    def test_phone_boundaries(self):
        for text in ("010-1234 5678", "010-12-5678", "9010-1234-5678", "010-1234-56789"):
            with self.subTest(text=text):
                self.assertEqual(extract_phones(text), [])
                self.assertEqual(mask_personal_info(text), text)

    def test_date_separators(self):
        for text in ("2024년 3월 5일", "2024/3/5", "2024-03-05"):
            with self.subTest(text=text):
                self.assertEqual(extract_dates(text), ["2024-03-05"])
        self.assertEqual(extract_dates("2024-03/05"), [])

    def test_amount_units(self):
        self.assertEqual(
            extract_amounts("1만원, 10,000원, 1억원, 1억 2천만원, $100"),
            [10000, 10000, 100000000, 120000000, 100],
        )

    def test_url_trailing_punctuation(self):
        self.assertEqual(extract_urls("참고 https://example.org/a?q=1."), ["https://example.org/a?q=1"])

    def test_mask_preserves_original_separators(self):
        source = "a-b@example.org / 010 1234 5678 / 1234-5678-9012-3456"
        self.assertEqual(mask_personal_info(source), "***@example.org / 010 **** 5678 / 1234-****-****-3456")

    def test_mask_address_and_id(self):
        self.assertEqual(
            mask_personal_info("가상시 가상로 12-3, 101동 201호 / 000000-1234567"),
            "가상시 *** **-*, **** **** / 000000-*******",
        )


class EvaluationTests(unittest.TestCase):
    def test_duplicate_predictions_count_once_per_answer(self):
        case = {"text": "1만원 10,000원", "answers": [{"type": "amount", "normalized": 10000}]}
        results, failures = evaluate_extraction([case])
        self.assertEqual(results["amount"]["precision"], 0.5)
        self.assertEqual(results["amount"]["recall"], 1)
        self.assertEqual(len(failures), 1)

    def test_regression_on_labeled_examples(self):
        # 이미 맞힌 예문은 개별 검증한다. 알려진 실패의 수정은 허용한다.
        path = Path(__file__).resolve().parents[1] / "data" / "extraction_cases.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        known_failures = {
            ("email", "담당자 이메일은 o'neil@example.org입니다."),
            ("phone", "01012345678로 배송 알림을 보내 주세요."),
            ("phone", "포장지에 적힌 부품 번호는 02-345-6789입니다."),
            ("date", "계약 만료일이 2026.03.31로 표시됩니다."),
            ("amount", "반품 배송비로 1만 5000원을 냈습니다."),
            ("url", "행사 안내는 <https://example.org/공지>를 참고하세요."),
        }
        self.assertGreaterEqual(len(cases), 60)
        _, failures = evaluate_extraction(cases)
        unexpected = [f for f in failures if f[:2] not in known_failures]
        self.assertEqual(unexpected, [])
