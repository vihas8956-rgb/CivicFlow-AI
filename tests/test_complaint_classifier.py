import unittest

from complaint_classifier import classify_with_fallback, predict_category


class ComplaintClassifierTests(unittest.TestCase):
    def test_model_classifies_examples_from_each_category(self):
        examples = [
            ("Garbage and Sanitation", "trash has been dumped beside the park"),
            ("Garbage and Sanitation", "कूड़ेदान भरा हुआ है और कचरा सड़क पर पड़ा है"),
            ("Roads and Potholes", "a deep pothole is on the main road"),
            ("Streetlights and Electricity", "street lamp is not working"),
            ("Water Leakage", "water is leaking from the broken supply pipe"),
            ("Drainage and Flooding", "the blocked drain is flooding our lane"),
            ("Drainage and Flooding", "naali jam ho gayi hai aur paani bhar raha hai"),
            ("Other Public Issue", "the public park bench is broken"),
        ]

        for expected_category, description in examples:
            with self.subTest(category=expected_category):
                category, confidence = predict_category(description)
                self.assertEqual(category, expected_category)

    def test_model_returns_a_valid_probability(self):
        _, confidence = predict_category("a blocked drain is overflowing")

        self.assertGreaterEqual(confidence, 0)
        self.assertLessEqual(confidence, 1)

    def test_low_confidence_text_uses_keyword_fallback(self):
        category, _, source = classify_with_fallback(
            "hello good morning",
            lambda _: "Other Public Issue",
        )

        self.assertEqual(category, "Other Public Issue")
        self.assertEqual(source, "keyword fallback")


if __name__ == "__main__":
    unittest.main()
