"""외부 사전을 내려받지 않고 점수 계산과 사전 병합을 검증한다."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from aspect_sentiment import analyze_aspects
from sentiment import analyze_sentiment, load_lexicon


class SentimentTests(unittest.TestCase):
    words = {"좋다": 2, "나쁘다": -2, "지루하다": -1, "아니다": -2, "명작": 2, "웃다": 1}

    def test_negation_and_double_negation(self):
        for text, score in (
            ("안 좋다", -2),
            ("못 웃다", -1),
            ("좋지", 2),
            ("나쁘지 않다", 2),
            ("좋지 않은 것은 아니다", 2),
            ("나쁘지 않은 것은 아니다", -2),
        ):
            with self.subTest(text=text):
                self.assertEqual(analyze_sentiment(text, self.words)[0], score)

    def test_intensifiers_and_scope(self):
        for text, score in (
            ("정말 너무 좋다", 4.5),
            ("아주 지루하다", -1.5),
            ("매우 좋지 않다", -3),
            ("안 좋다 나쁘다", -4),
            ("안. 좋다", 2),
            ("너무\n좋다", 2),
        ):
            with self.subTest(text=text):
                self.assertEqual(analyze_sentiment(text, self.words)[0], score)

    def test_rules_can_be_disabled(self):
        text = "정말 좋지 않았다"
        self.assertEqual(analyze_sentiment(text, self.words, use_rules=False), (2, "긍정"))
        self.assertEqual(analyze_sentiment(text, self.words), (-3, "부정"))

    def test_zero_score_is_negative(self):
        for text in ("", "미등록", "좋다 나쁘다"):
            with self.subTest(text=text):
                self.assertEqual(analyze_sentiment(text, self.words), (0, "부정"))

    def test_inflections_and_particles(self):
        self.assertEqual(analyze_sentiment("명작을 봤다", self.words), (2, "긍정"))
        self.assertEqual(analyze_sentiment("좋았지만 지루했다", self.words), (1, "긍정"))

    def test_mixed_sentiment_by_aspect(self):
        text = "음식은 맛있는데 가격이 비싸요"
        words = {"맛있다": 2, "비싸다": -2}
        self.assertEqual(analyze_sentiment(text, words), (0, "부정"))
        self.assertEqual(analyze_aspects(text, words), [("음식", 2, "긍정"), ("가격", -2, "부정")])
        self.assertEqual(analyze_aspects("맛있는데 비싸요", words), [])


class LexiconTests(unittest.TestCase):
    def load_sample(self, knu, movie):
        with TemporaryDirectory() as folder, patch("sentiment.DATA_DIR", Path(folder)):
            Path(folder, "SentiWord_Dict.txt").write_text(knu, encoding="utf-8")
            Path(folder, "movie_words.txt").write_text(movie, encoding="utf-8")
            return load_lexicon()

    def test_filter_and_merge(self):
        knu = "좋다 2\n좋다 2\n중립 0\n긴 표현 1\n모호 1\n모호 -1\n"
        self.assertEqual(self.load_sample(knu, "명작\t2\n"), {"좋다": 2, "명작": 2})

    def test_duplicate_across_dictionaries(self):
        with self.assertRaisesRegex(ValueError, "중복"):
            self.load_sample("명작 1\n", "명작\t2\n")

    def test_movie_words_have_unique_entries_and_valid_scores(self):
        path = Path(__file__).resolve().parents[1] / "data" / "movie_words.txt"
        seen = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            word, score = line.split()
            self.assertRegex(word, r"^[가-힣]+$")
            self.assertNotIn(word, seen)
            self.assertIn(int(score), {-2, -1, 1, 2})
            seen.add(word)
        self.assertIn("명작", seen)
