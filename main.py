"""Prepare BC5CDR, train NER models, select on validation F1 and evaluate the held-out split."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from src.context_experiment import SCIBERT, prepare_embeddings, run_context_model
from src.data_adapter import SPLITS, inspect_dataset, read_json, read_rows, write_json, write_rows
from src.vocabulary import build_vocabulary


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / "CHMM-ALT" / "data" / "BC5CDR"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def run_model_a(stage, epochs):
    from src.evaluate import evaluate, validation_inputs
    from src.hmm import MultiSourceHMM

    metadata = read_json(RESULTS / "data_stats.json")
    labels = sorted(metadata["label_to_id"], key=metadata["label_to_id"].__getitem__)
    sources = metadata["sources"]
    train_path = PROCESSED / "train.jsonl"
    checkpoint = ROOT / "models" / "A.npz"
    train_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    if stage == "train":
        train_rows = [{"tokens": row["tokens"], "weak_spans": row["weak_spans"]}
                      for row in read_rows(train_path)]
        model, history = MultiSourceHMM.fit(train_rows, labels, sources, epochs)
        model.save(checkpoint, [train_hash])
        report = {"model": "A", "epochs": epochs, "train_documents": len(train_rows),
                  "initialization": "weak-label span consensus", "pseudocount": 1,
                  "em_log_likelihood_before_each_update": history, "train_sha256": train_hash}
        write_json(RESULTS / "train_A.json", report)
        return report

    valid_path, vocab_path = PROCESSED / "valid.jsonl", ROOT / "vocab.json"
    inputs = validation_inputs(checkpoint, valid_path, vocab_path)
    model = MultiSourceHMM.load(checkpoint, labels, sources, [train_hash])
    rows = list(read_rows(valid_path))
    scores = evaluate(rows, model.predict, read_json(vocab_path), metadata["entity_types"])
    if inputs != validation_inputs(checkpoint, valid_path, vocab_path):
        raise ValueError("validation inputs changed during evaluation; rerun validate")
    report = {"model": "A", "split": "valid", "documents": len(rows), **inputs, **scores}
    write_json(RESULTS / "valid_metrics_A.json", report)
    return report


def select_from_validation(args):
    from src.selection import select_models

    # Reports written by earlier releases lack fingerprints. Re-score the saved
    # checkpoints so those identifiers actually describe the reported predictions.
    required = {"documents", "checkpoint_sha256", "split_sha256", "vocab_sha256"}
    for model in ("A", "B", "C"):
        report_path = RESULTS / f"valid_metrics_{model}.json"
        if report_path.is_file() and not required.issubset(read_json(report_path)):
            print(f"Updating validation report for {model} ...", file=sys.stderr, flush=True)
            if model == "A":
                run_model_a("validate", None)
            else:
                run_context_model(argparse.Namespace(stage="validate", model=model, device=args.device),
                                  ROOT, PROCESSED, RESULTS)
    return select_models(ROOT, PROCESSED, RESULTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA, help="BC5CDR input directory")
    parser.add_argument("--revision", help="record the known upstream Git revision of the input files")
    parser.add_argument("stage", choices=("inspect", "prepare", "vocab", "embeddings", "train", "validate", "select", "test",
                                          "analyze", "demo", "finish", "baseline"))
    parser.add_argument("--model", choices=("A", "B", "C"), default="A")
    parser.add_argument("--epochs", type=int, help="main training epochs (A: 10, B/C: 20)")
    parser.add_argument("--pretrain-epochs", type=int, default=5, help="B/C initialization epochs")
    parser.add_argument("--seed", type=int, default=42, help="B/C seed")
    parser.add_argument("--batch-size", type=int, default=8, help="B/C training batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="B/C Adam learning rate")
    parser.add_argument("--encoder", default=SCIBERT, help="BERT model ID or local checkpoint directory")
    parser.add_argument("--encoder-revision", help="encoder revision (default SciBERT revision is pinned)")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu", help="compute device (default: cpu)")
    parser.add_argument("--inputs", type=Path, help="demo sentence list (default: new_inputs.json)")
    parser.add_argument("--rules-python", help="Python executable for the original BC5CDR weak-label rules")
    parser.add_argument("--upstream-dir", type=Path, help="CHMM-ALT checkout used by the BC5CDR rules")
    parser.add_argument("--local-files-only", action="store_true", help="load the encoder from local files only")
    args = parser.parse_args()

    if args.stage in ("embeddings", "train", "validate", "select", "test", "analyze", "demo", "finish", "baseline"):
        try:
            if args.stage == "baseline":
                from src.dictionary_baseline import run_baseline
                result = run_baseline(ROOT, PROCESSED, RESULTS)
            elif args.stage in ("analyze", "demo", "finish"):
                from src.post_evaluation import run_analysis, run_demo
                result = {}
                if args.stage in ("analyze", "finish"):
                    result["analysis"] = run_analysis(args, ROOT, PROCESSED, RESULTS)
                    print(f"Step 10 saved to {result['analysis']['report']}", file=sys.stderr, flush=True)
                if args.stage in ("demo", "finish"):
                    result["demo"] = run_demo(args, ROOT, PROCESSED, RESULTS)
            elif args.stage == "select":
                result = select_from_validation(args)
            elif args.stage == "test":
                from src.final_evaluation import test_models
                result = test_models(args, ROOT, PROCESSED, RESULTS)
            elif args.stage == "embeddings":
                result = prepare_embeddings(args, ROOT, PROCESSED)
            elif args.model == "A":
                result = run_model_a(args.stage, 10 if args.epochs is None else args.epochs)
            else:
                result = run_context_model(args, ROOT, PROCESSED, RESULTS)
        except (ImportError, OSError, ValueError) as error:
            parser.error(str(error))
    elif args.stage == "vocab":
        if not (RESULTS / "data_stats.json").is_file() or not all(
                (PROCESSED / f"{split}.jsonl").is_file() for split in SPLITS):
            parser.error("prepared BC5CDR files are missing; run prepare first")
        vocab_report = build_vocabulary(PROCESSED, RESULTS, ROOT / "vocab.json")
        result = {key: vocab_report[key] for key in ("size", "min_freq", "splits")}
    else:
        try:
            datasets, report = inspect_dataset(args.data_dir, args.revision)
        except (FileNotFoundError, KeyError, ValueError) as error:
            parser.error(str(error))

        if args.stage == "prepare":
            for split, rows in datasets.items():
                write_rows(PROCESSED / f"{split}.jsonl", rows)
            write_json(RESULTS / "data_stats.json", report)
        result = report

    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
