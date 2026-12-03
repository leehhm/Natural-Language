import unittest

from src.error_analysis import analyze_errors


class ErrorAnalysisTests(unittest.TestCase):
    def test_limits_examples_without_truncating_corpus_counts(self):
        rows = [{"id": f"test:{i}", "tokens": ["x"], "gold_spans": [[0, 1, "Disease"]],
                 "weak_spans": [[]]} for i in range(13)]
        report = analyze_errors([], rows, lambda row: [], {}, ["source"], ["O", "B-Disease", "I-Disease"])
        self.assertEqual(len({case['document_id'] for case in report['cases']}), 10)
        self.assertEqual(report['exact_match']['fn'], 13)

    def test_document_offsets_source_evidence_and_sampling(self):
        tokens = [f"w{i}" for i in range(28)]
        labels = ["O", "B-Chemical", "I-Chemical", "B-Disease", "I-Disease"]
        gold = {"a": [[12, 15, "Disease"]], "b": [[15, 16, "Disease"]], "c": [[0, 1, "Chemical"]]}
        predictions = {"a": [[12, 13, "Disease"], [13, 15, "Chemical"]], "b": [[16, 17, "Disease"]],
                       "c": [[0, 1, "Chemical"]]}
        rows = [{"id": key, "tokens": tokens, "gold_spans": spans,
                 "weak_spans": [spans, predictions[key], []]} for key, spans in gold.items()]

        def predict(document):
            self.assertNotIn("gold_spans", document)
            return predictions[document['id']]

        def analyze(sequence):
            return analyze_errors([{"tokens": ["W12", "w12", "w14"]}], sequence, predict, {"w12": 1},
                                  ["gold-support", "other-rule", "empty-rule"], labels)

        report = analyze(rows)
        self.assertEqual(analyze(reversed(rows)), report)
        self.assertEqual(report['failed_documents'], 2)
        self.assertEqual(report['exact_match']['tp'], 1)
        self.assertEqual(report['exact_match']['fp'], 3)
        self.assertEqual(report['exact_match']['fn'], 2)
        self.assertEqual(report['error_components_by_kind'], {"boundary_and_type": 1, "missed": 1, "spurious": 1})
        self.assertEqual(len(report['cases']), 2)
        case = next(case for case in report['cases'] if case['document_id'] == 'a')
        self.assertEqual(case['first_tag_mismatch'], 13)
        self.assertEqual(case['error_types'], ['boundary', 'type'])
        self.assertEqual(case['context']['start'], 2)
        self.assertEqual(case['context']['gold_tags'][11], 'I-Disease')
        self.assertEqual(case['context']['predicted_tags'][11], 'B-Chemical')
        self.assertEqual(case['affected_tokens'][0]['train_frequency'], 2)
        self.assertFalse(case['affected_tokens'][0]['oov'])
        self.assertTrue(case['affected_tokens'][1]['oov'])
        self.assertEqual(case['gold_errors'][0]['exact_sources'], ['gold-support'])
        self.assertEqual(case['gold_errors'][0]['overlap_only_sources'], ['other-rule'])
        self.assertEqual(case['weak_spans_overlapping_focus_by_source']['empty-rule'], [])
