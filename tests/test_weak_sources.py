"""Exercise the original BC5CDR rules with synthetic lexical resources and tokens."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


UPSTREAM = Path(__file__).resolve().parents[2] / "CHMM-ALT"


class TinyToken:
    def __init__(self, text):
        self.text = text
        self.lemma_ = text.lower()
        self.pos_ = "NOUN"
        self.tag_ = "NN"
        self.dep_ = "dep"

    def __str__(self):
        return self.text


class TinyReader:
    def nlp(self, text):
        return [TinyToken(word) for word in text.split()]

    def get_tokenizer(self):
        return self.nlp


def identity_alignment(left, right):
    if left != right:
        raise AssertionError(f"synthetic tokenizers disagree: {left!r} vs {right!r}")
    return ([[i] for i in range(len(left))], [[i] for i in range(len(right))])


@unittest.skipUnless(UPSTREAM.is_dir(), "requires the CHMM-ALT checkout")
class WeakSourceTests(unittest.TestCase):
    def test_dictionary_and_linking_rules_on_independent_sentences(self):
        from src.weak_sources import _annotate

        sources = json.loads((UPSTREAM / 'data/BC5CDR/meta.json').read_text(encoding='utf-8'))['lf']
        self.assertEqual(len(sources), 30)
        with TemporaryDirectory() as work:
            root = Path(work)
            working_dir = root / 'BC5CDR'
            working_dir.mkdir()
            autoner = root / 'Dependency/AutoNER_dicts/BC5CDR'
            autoner.mkdir(parents=True)
            umls = root / 'Dependency/umls'
            umls.mkdir(parents=True)
            (autoner / 'dict_core.txt').write_text('Chemical Examplon\nDisease Widgetitis\n', encoding='utf-8')
            (autoner / 'dict_full.txt').write_text('Examplon blend\n', encoding='utf-8')
            for term_type in ('element_ion_or_isotope', 'organic_chemical', 'antibiotic',
                              'disease_or_syndrome', 'body_part'):
                (umls / f'umls_{term_type}.txt').write_text('syntheticlexeme\n', encoding='utf-8')
            previous = os.getcwd()
            try:
                os.chdir(working_dir)
                rows = _annotate(['Examplon blend today', 'Widgetitis'], sources, UPSTREAM, TinyReader(),
                                 str.split, identity_alignment, seed=42)
            finally:
                os.chdir(previous)
        self.assertEqual([row['tokens'] for row in rows], [['Examplon', 'blend', 'today'], ['Widgetitis']])
        self.assertEqual(len({row['id'] for row in rows}), 2)
        for row in rows:
            self.assertEqual(len(row['weak_spans']), 30)
        weak_first = dict(zip(sources, rows[0]['weak_spans']))
        weak_second = dict(zip(sources, rows[1]['weak_spans']))
        self.assertEqual(weak_first['tag-DictCore-Chemical'], [[0, 1, 'Chemical']])
        self.assertEqual(weak_first['link-ExtractedPhrase'], [[0, 2, 'Chemical']])
        self.assertEqual(weak_second['tag-DictCore-Disease'], [[0, 1, 'Disease']])
        self.assertEqual(weak_second['tag-DictCore-Chemical'], [])
