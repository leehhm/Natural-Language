"""Build a training-only vocabulary for reporting lexical OOV rates."""

from collections import Counter
from itertools import islice

from src.data_adapter import SPLITS, normalize, read_rows, write_json


UNK = "<UNK>"
REFERENCE_MIN_FREQ = 2


def build_vocabulary(processed_dir, results_dir, vocab_path):
    def rows(split):
        return read_rows(processed_dir / f"{split}.jsonl")

    counts = Counter(normalize(token) for row in rows("train") for token in row["tokens"])
    words = sorted((word for word, count in counts.items() if count >= REFERENCE_MIN_FREQ),
                   key=lambda word: (-counts[word], word))
    vocab = {word: index for index, word in enumerate([UNK, *words])}

    split_reports = {}
    for split in SPLITS:
        tokens = unseen = low_frequency = 0
        for row in rows(split):
            for token in row["tokens"]:
                frequency = counts[normalize(token)]
                tokens += 1
                unseen += frequency == 0
                low_frequency += 0 < frequency < REFERENCE_MIN_FREQ
        split_reports[split] = {
            "tokens": tokens,
            "unseen_tokens": unseen,
            "low_frequency_tokens": low_frequency,
            "oov_tokens": unseen + low_frequency,
            "oov_rate": (unseen + low_frequency) / tokens,
        }

    examples = []
    for row in islice(rows("train"), 3):
        normalized = [normalize(token) for token in row["tokens"]]
        examples.append({"id": row["id"], "tokens": row["tokens"],
                         "normalized_tokens": normalized, "ids": [vocab.get(word, 0) for word in normalized]})

    report = {"size": len(vocab), "min_freq": REFERENCE_MIN_FREQ, "normalization": "lowercase",
              "unk_id": 0, "splits": split_reports, "examples": examples}
    write_json(vocab_path, vocab)
    write_json(results_dir / "vocab_report.json", report)
    return report
