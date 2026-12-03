import unittest

from src.evaluate import evaluate


class EntityMetricsTests(unittest.TestCase):
    def test_exact_spans_and_vocabulary_coverage(self):
        # "new" is the only OOV word, including when it is inside a longer span.
        row = {"tokens": ["KNOWN", "new", "known", "known", "new", "known"],
               "gold_spans": [[0, 2, "Disease"], [2, 3, "Chemical"], [4, 5, "Disease"]],
               "weak_spans": [[[0, 2, "Disease"], [4, 5, "Chemical"]]]}

        def predict(document):
            self.assertNotIn("gold_spans", document)
            # One exact OOV match, one wrong IV boundary, one wrong OOV type.
            return [(0, 2, "Disease"), (2, 4, "Chemical"), (4, 5, "Chemical")]

        scores = evaluate([row], predict, {"known": 1}, ["Disease", "Chemical"])
        for group, expected in (("all", (1, 2, 2)), ("iv_entity", (0, 1, 1)),
                                ("oov_entity", (1, 1, 1))):
            self.assertEqual(tuple(scores[group][key] for key in ("tp", "fp", "fn")), expected)
        self.assertEqual(scores["oov_tokens"], 2)
        self.assertEqual(scores["source_coverage"]["covered"]["tp"], 1)
        self.assertEqual(scores["source_coverage"]["uncovered"]["gold"], 2)
