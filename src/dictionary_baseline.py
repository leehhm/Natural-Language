"""Auxiliary train-gold mention matcher on the same BC5CDR splits as A/B/C."""

from collections import Counter, defaultdict

from src.data_adapter import SPLITS, normalize, read_json, read_rows, write_json
from src.evaluate import evaluate
from src.selection import file_sha256


class MentionDictionary:
    """Use the archived DictionaryNER's left-to-right, longest-match policy."""

    def __init__(self, entries):
        self.entries = entries
        self.max_length = max(map(len, entries), default=0)

    @classmethod
    def fit(cls, train):
        counts = defaultdict(Counter)
        for row in train:
            tokens = tuple(map(normalize, row["tokens"]))
            for start, end, kind in row["gold_spans"]:
                counts[tokens[start:end]][kind] += 1
        entries = {term: min(types, key=lambda kind: (-types[kind], kind))
                   for term, types in counts.items()}
        return cls(entries)

    def restricted_to(self, vocab):
        return MentionDictionary({term: kind for term, kind in self.entries.items()
                                  if all(token in vocab for token in term)})

    def predict(self, row):
        tokens = tuple(map(normalize, row["tokens"]))
        spans = []
        start = 0
        while start < len(tokens):
            last = min(start + self.max_length, len(tokens))
            for end in range(last, start, -1):
                kind = self.entries.get(tokens[start:end])
                if kind is not None:
                    spans.append((start, end, kind))
                    start = end
                    break
            else:
                start += 1
        return spans


def run_baseline(root, processed, results):
    paths = {split: processed / f"{split}.jsonl" for split in SPLITS}
    paths.update(vocab=root / "vocab.json", data_stats=results / "data_stats.json")
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    vocab = read_json(paths["vocab"])
    kinds = read_json(paths["data_stats"])["entity_types"]
    full = MentionDictionary.fit(read_rows(paths["train"]))
    lexicons = {"training_vocabulary": full.restricted_to(vocab), "all_training_mentions": full}
    variants = {name: {"entries": len(lexicon.entries)} for name, lexicon in lexicons.items()}
    for split in ("valid", "test"):
        rows = list(read_rows(paths[split]))
        for name, lexicon in lexicons.items():
            variants[name][split] = {"documents": len(rows), **evaluate(rows, lexicon.predict, vocab, kinds)}

    report = {
        "primary_variant": "training_vocabulary",
        "training_supervision": "Chemical and Disease gold spans from the training split only",
        "matching": "Lowercase token tuples, greedy leftmost longest nonoverlapping match. "
                    "Ambiguous types use the most frequent training label, then alphabetical order.",
        "vocabulary_policy": {
            "training_vocabulary": "Every token in the entry occurs in vocab.json.",
            "all_training_mentions": "Every observed training mention is eligible, including rare tokens.",
        },
        "input_sha256": hashes,
        "variants": variants,
    }
    if hashes != {name: file_sha256(path) for name, path in paths.items()}:
        raise ValueError("baseline inputs changed during evaluation; rerun baseline")
    write_json(results / "dictionary_baseline.json", report)
    return report
