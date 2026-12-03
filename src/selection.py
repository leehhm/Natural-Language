"""Freeze the validation comparison and its inputs before evaluating on test."""

import csv
import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data_adapter import read_json, read_rows, write_json
from src.evaluate import precision_recall_f1


MODELS = ("A", "B", "C")
CRITERION = "highest validation exact-match entity micro-F1"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprints(root, processed, results):
    checkpoints = {"A": "A.npz", "B": "B.pt", "C": "C.pt"}
    return {
        "train_sha256": file_sha256(processed / "train.jsonl"),
        "valid_sha256": file_sha256(processed / "valid.jsonl"),
        "vocab_sha256": file_sha256(root / "vocab.json"),
        "data_stats_sha256": file_sha256(results / "data_stats.json"),
        "checkpoints": {m: file_sha256(root / "models" / name) for m, name in checkpoints.items()},
        "training_reports": {m: file_sha256(results / f"train_{m}.json") for m in MODELS},
        "validation_reports": {m: file_sha256(results / f"valid_metrics_{m}.json") for m in MODELS},
    }


def write_comparison(path, scores):
    """Write entity-level fractions (0–1) in consistent model and column order."""
    rows = []
    for model in MODELS:
        metrics = scores[model]
        overall = metrics["all"]
        oov = metrics["oov_entity"]
        rows.append({
            "model": model, "precision": overall["precision"], "recall": overall["recall"],
            "span_f1": overall["f1"], "chemical_f1": metrics["Chemical"]["f1"],
            "disease_f1": metrics["Disease"]["f1"], "oov_precision": oov["precision"],
            "oov_recall": oov["recall"], "oov_entity_f1": oov["f1"],
            "iv_entity_f1": metrics["iv_entity"]["f1"], "token_accuracy": metrics["token_accuracy"],
            "oov_token_accuracy": metrics["oov_token_accuracy"],
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def _verify_metrics(model, report, expected):
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"validation {model}: stale or missing {key}; run validate --model {model}")
    for group in ("all", "Chemical", "Disease", "oov_entity", "iv_entity"):
        metric = report.get(group, {})
        if any(type(metric.get(key)) is not int or metric[key] < 0 for key in ("tp", "fp", "fn")):
            raise ValueError(f"validation {model}: invalid {group} TP/FP/FN")
        calculated = precision_recall_f1(metric)
        for name in ("precision", "recall", "f1"):
            actual = metric.get(name)
            if not isinstance(actual, (float, int)) or not math.isclose(actual, calculated[name], abs_tol=1e-12):
                raise ValueError(f"validation {model}: invalid {group} {name}")


def _settings(training):
    return {"A": {"epochs": training["A"]["epochs"], "pseudocount": training["A"]["pseudocount"]},
            "B": training["B"]["settings"], "C": training["C"]["settings"]}


def select_models(root, processed, results):
    """Rank the three current validation runs and pin the artifacts used in the comparison."""
    from src.chmm import load_context_model
    from src.hmm import MultiSourceHMM

    fingerprints = _fingerprints(root, processed, results)
    training = {m: read_json(results / f"train_{m}.json") for m in MODELS}
    scores = {m: read_json(results / f"valid_metrics_{m}.json") for m in MODELS}
    valid_docs = valid_tokens = 0
    for row in read_rows(processed / "valid.jsonl"):
        valid_docs += 1
        valid_tokens += len(row["tokens"])
    if valid_docs == 0:
        raise ValueError("validation split is empty")

    stats = read_json(results / "data_stats.json")
    labels = sorted(stats["label_to_id"], key=stats["label_to_id"].__getitem__)
    for model, log in training.items():
        if log.get("model") != model or log.get("train_sha256") != fingerprints["train_sha256"]:
            raise ValueError(f"training report {model} does not match the current training data")
        if model in ("B", "C") and (log.get("labels") != labels or log.get("sources") != stats["sources"]):
            raise ValueError(f"training report {model} does not match current label or source order")
        _verify_metrics(model, scores[model], {
            "model": model, "split": "valid", "documents": valid_docs, "tokens": valid_tokens,
            "checkpoint_sha256": fingerprints["checkpoints"][model],
            "split_sha256": fingerprints["valid_sha256"], "vocab_sha256": fingerprints["vocab_sha256"],
        })
    for field in ("encoder", "settings"):
        if not training["B"].get(field) or training["B"][field] != training["C"].get(field):
            raise ValueError(f"B/C {field} differs; validation comparison requires the common B/C setup")

    model_dir = root / "models"
    MultiSourceHMM.load(model_dir / "A.npz", labels, stats["sources"], [fingerprints["train_sha256"]])
    for model in ("B", "C"):
        checkpoint = load_context_model(model_dir / f"{model}.pt", training[model], "cpu")
        if checkpoint.mode != model or checkpoint.labels != labels or checkpoint.sources != stats["sources"]:
            raise ValueError(f"checkpoint {model} does not match its training metadata")

    f1 = {m: scores[m]["all"]["f1"] for m in MODELS}
    selected = max(MODELS, key=f1.__getitem__)
    manifest = {
        "version": 1, "selected_model": selected, "criterion": CRITERION,
        "tie_break": list(MODELS), "validation_f1": f1, "encoder": training["B"]["encoder"],
        "settings": _settings(training),
        "fingerprints": fingerprints,
    }
    if fingerprints != _fingerprints(root, processed, results):
        raise ValueError("experiment files changed during selection; rerun select")
    write_comparison(results / "valid_comparison.csv", scores)
    write_json(results / "selection.json", manifest)
    return manifest


def load_selection(root, processed, results):
    """Check the frozen choice against the original runs without touching test data."""
    path = results / "selection.json"
    if not path.is_file():
        raise ValueError("validation selection is missing; run select before test")
    manifest = read_json(path)
    if (manifest.get("version") != 1 or manifest.get("criterion") != CRITERION
            or manifest.get("tie_break") != list(MODELS)):
        raise ValueError("invalid selection format; run select")
    if manifest.get("fingerprints") != _fingerprints(root, processed, results):
        raise ValueError("experiment files changed after selection; verify validation and run select")
    f1 = {m: read_json(results / f"valid_metrics_{m}.json")["all"]["f1"] for m in MODELS}
    training = {m: read_json(results / f"train_{m}.json") for m in MODELS}
    if (manifest.get("validation_f1") != f1 or manifest.get("selected_model") != max(MODELS, key=f1.__getitem__)
            or manifest.get("encoder") != training["B"]["encoder"] or manifest.get("settings") != _settings(training)):
        raise ValueError("selection differs from the frozen validation records; run select")
    return manifest
