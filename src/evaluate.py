"""Score exact document-level entity spans and BIO tags."""

from collections import Counter
import hashlib

from src.data_adapter import normalize, spans_to_tags


def validation_inputs(checkpoint, split_path, vocab_path):
    """Identify the exact artifacts used to produce one validation report."""
    paths = {"checkpoint_sha256": checkpoint, "split_sha256": split_path, "vocab_sha256": vocab_path}
    return {field: hashlib.sha256(path.read_bytes()).hexdigest() for field, path in paths.items()}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def add_span_counts(counts, gold, predicted):
    true_positives = len(gold & predicted)
    counts["tp"] += true_positives
    counts["fp"] += len(predicted) - true_positives
    counts["fn"] += len(gold) - true_positives


def precision_recall_f1(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def oov_spans(spans, oov_flags):
    return {span for span in spans if any(oov_flags[span[0]:span[1]])}


def evaluate(rows, predict, vocab, entity_types):
    """Score predictions from a callable that receives each document without gold spans."""
    counts = {name: Counter() for name in ("all", *entity_types, "oov_entity", "iv_entity")}
    coverage = {"covered": Counter(), "uncovered": Counter()}
    tokens = correct = oov_tokens = oov_correct = 0

    for row in rows:
        model_input = {key: value for key, value in row.items() if key != "gold_spans"}
        predicted = {tuple(span) for span in predict(model_input)}
        gold = {tuple(span) for span in row["gold_spans"]}
        add_span_counts(counts["all"], gold, predicted)

        for kind in entity_types:
            add_span_counts(counts[kind], {span for span in gold if span[2] == kind},
                            {span for span in predicted if span[2] == kind})

        oov_flags = [normalize(token) not in vocab for token in row["tokens"]]
        gold_oov = oov_spans(gold, oov_flags)
        predicted_oov = oov_spans(predicted, oov_flags)
        add_span_counts(counts["oov_entity"], gold_oov, predicted_oov)
        add_span_counts(counts["iv_entity"], gold - gold_oov, predicted - predicted_oov)

        observed = {tuple(span) for source in row["weak_spans"] for span in source}
        covered = gold & observed
        for name, subset in (("covered", covered), ("uncovered", gold - covered)):
            coverage[name]["gold"] += len(subset)
            coverage[name]["tp"] += len(subset & predicted)

        length = len(row["tokens"])
        gold_tags = spans_to_tags(gold, length)
        predicted_tags = spans_to_tags(predicted, length)
        matches = [actual == expected for actual, expected in zip(predicted_tags, gold_tags)]
        tokens += length
        correct += sum(matches)
        oov_tokens += sum(oov_flags)
        oov_correct += sum(is_oov and match for is_oov, match in zip(oov_flags, matches))

    return {
        **{name: precision_recall_f1(group) for name, group in counts.items()},
        "tokens": tokens,
        "token_accuracy": ratio(correct, tokens),
        "oov_tokens": oov_tokens,
        "oov_token_accuracy": ratio(oov_correct, oov_tokens),
        "source_coverage": {
            name: {"gold": group["gold"], "tp": group["tp"], "recall": ratio(group["tp"], group["gold"])}
            for name, group in coverage.items()
        },
    }
