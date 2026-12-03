import unittest

from src.dictionary_baseline import MentionDictionary


class DictionaryBaselineTests(unittest.TestCase):
    def test_longest_match_type_votes_and_rare_token_policy(self):
        train = [
            {"tokens": ["Pain", "relief", "PAIN", "rare"],
             "gold_spans": [[0, 2, "Chemical"], [2, 3, "Disease"], [3, 4, "Disease"]]},
            {"tokens": ["pain", "relief", "pain", "pain"],
             "gold_spans": [[0, 2, "Disease"], [2, 3, "Chemical"], [3, 4, "Disease"]]},
        ]
        row = {"tokens": ["PAIN", "relief", "pain", "rare", "unseen"]}
        full = MentionDictionary.fit(train)
        self.assertEqual(full.predict(row), [(0, 2, "Chemical"), (2, 3, "Disease"), (3, 4, "Disease")])
        filtered = full.restricted_to({"pain", "relief"})
        self.assertEqual(filtered.predict(row), [(0, 2, "Chemical"), (2, 3, "Disease")])
