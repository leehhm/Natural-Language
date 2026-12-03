"""Evaluate the frozen validation-selected experiment on the held-out documents."""

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.context_experiment import choose_device
from src.data_adapter import read_json, read_rows, write_json
from src.embeddings import build_embeddings, load_embeddings
from src.evaluate import evaluate
from src.selection import load_selection, write_comparison


def frozen_embeddings(rows, cache_dir, split, encoder, device, local_files_only):
    def same_encoder(identity):
        # CPU and CUDA builds can use the same frozen weights and tokenizer.
        return {k: v for k, v in identity.items() if k != "torch_version"} == {
            k: v for k, v in encoder.items() if k != "torch_version"}

    # Feature extraction needs only document identities and the original words.
    documents = [{"id": row["id"], "tokens": row["tokens"]} for row in rows]
    try:
        lookup, identity = load_embeddings(documents, cache_dir, split)
        if same_encoder(identity):
            for document in documents:
                lookup(document)  # Verify the vectors before using a previously built cache.
            return lookup, identity
    except (FileNotFoundError, KeyError, ValueError):
        pass

    print(f"Preparing {split} embeddings on {device} ...", file=sys.stderr, flush=True)
    lookup, identity = build_embeddings(documents, cache_dir, split, encoder["model"],
                                        encoder["checkpoint"], device, local_files_only=local_files_only)
    if not same_encoder(identity):
        raise ValueError(f"{split} embeddings do not match the frozen encoder and tokenization settings")
    return lookup, identity


def load_frozen_models(root, stats, selection, device, names):
    from src.chmm import load_context_model
    from src.hmm import MultiSourceHMM

    frozen = selection["fingerprints"]
    labels = sorted(stats["label_to_id"], key=stats["label_to_id"].get)
    sources = stats["sources"]
    encoder = selection["encoder"]
    models_dir = root / "models"
    models = {}
    for name in names:
        if name == "A":
            models[name] = MultiSourceHMM.load(models_dir / "A.npz", labels, sources, [frozen["train_sha256"]])
        else:
            metadata = {"model": name, "encoder": encoder, "train_sha256": frozen["train_sha256"],
                        "labels": labels, "sources": sources}
            models[name] = load_context_model(models_dir / f"{name}.pt", metadata, device)
    return models


def test_models(args, root, processed, results):
    selection = load_selection(root, processed, results)
    selection_hash = hashlib.sha256((results / "selection.json").read_bytes()).hexdigest()
    stats = read_json(results / "data_stats.json")
    device = choose_device(args.device)
    models = load_frozen_models(root, stats, selection, device, ("A", "B", "C"))

    test_path = processed / "test.jsonl"
    test_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    rows = list(read_rows(test_path))
    lookup, encoder = frozen_embeddings(rows, root / "data" / "embeddings", "test", selection["encoder"], device,
                                       args.local_files_only)
    vocab = read_json(root / "vocab.json")
    scores = {"A": evaluate(rows, models["A"].predict, vocab, stats["entity_types"])}
    for name in ("B", "C"):
        print(f"Evaluating model {name} on {len(rows)} test documents ...", file=sys.stderr, flush=True)
        scores[name] = evaluate(rows, lambda row: models[name].predict(row, lookup(row)), vocab, stats["entity_types"])

    if (load_selection(root, processed, results) != selection
            or hashlib.sha256(test_path.read_bytes()).hexdigest() != test_hash):
        raise ValueError("the experiment or test data changed during evaluation; rerun test")
    report = {"split": "test", "selected_model": selection["selected_model"], "documents": len(rows),
              "test_sha256": test_hash, "selection_sha256": selection_hash,
              "checkpoint_sha256": selection["fingerprints"]["checkpoints"], "encoder": encoder, "models": scores}

    # Stage both files so an interrupted evaluation does not publish partial metrics.
    with TemporaryDirectory(dir=results) as directory:
        staging = Path(directory)
        csv = results / "test_comparison.csv"
        metrics = results / "test_metrics.json"
        write_comparison(staging / csv.name, scores)
        write_json(staging / metrics.name, report)
        previous_csv = staging / "previous.csv"
        if csv.exists():
            previous_csv.write_bytes(csv.read_bytes())
        (staging / csv.name).replace(csv)
        try:
            (staging / metrics.name).replace(metrics)
        except OSError:
            if previous_csv.exists():
                previous_csv.replace(csv)
            else:
                csv.unlink(missing_ok=True)
            raise
    return report
