"""SciBERT cache generation and the controlled B/C experiment."""

import hashlib
import sys

from src.data_adapter import read_json, read_rows, write_json


SCIBERT = "allenai/scibert_scivocab_uncased"
SCIBERT_REVISION = "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1"


def choose_device(name):
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this Python runtime; use a CUDA-enabled PyTorch environment on an NVIDIA GPU")
    return name


def prepare_embeddings(args, root, processed):
    from src.embeddings import build_embeddings

    device = choose_device(args.device)
    revision = args.encoder_revision
    if revision is None and args.encoder == SCIBERT:
        revision = SCIBERT_REVISION
    report = {}
    for split in ("train", "valid"):
        print(f"Preparing {split} embeddings on {device} ...", file=sys.stderr, flush=True)
        rows = list(read_rows(processed / f"{split}.jsonl"))
        _, identity = build_embeddings(rows, root / "data" / "embeddings", split, args.encoder,
                                       revision, device, local_files_only=args.local_files_only)
        report[split] = {"documents": len(rows), "tokens": sum(len(row["tokens"]) for row in rows),
                         "encoder": identity}
    if report["train"]["encoder"] != report["valid"]["encoder"]:
        raise ValueError("train and validation encoder identities differ; pin --encoder-revision")
    return report


def run_context_model(args, root, processed, results):
    import torch
    from src.chmm import fit_context_model, load_context_model, save_context_model
    from src.embeddings import load_embeddings
    from src.evaluate import evaluate, validation_inputs
    from src.hmm import MultiSourceHMM

    device = choose_device(args.device)
    split = "train" if args.stage == "train" else "valid"
    stats = read_json(results / "data_stats.json")
    labels = sorted(stats["label_to_id"], key=stats["label_to_id"].__getitem__)
    sources = stats["sources"]
    train_path = processed / "train.jsonl"
    train_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    checkpoint = root / "models" / f"{args.model}.pt"
    split_path, vocab_path = processed / f"{split}.jsonl", root / "vocab.json"
    if args.stage == "validate":
        inputs = validation_inputs(checkpoint, split_path, vocab_path)
    rows = list(read_rows(split_path))
    lookup, encoder = load_embeddings(rows, root / "data" / "embeddings", split)
    identity = {"model": args.model, "encoder": encoder, "train_sha256": train_hash,
                "labels": labels, "sources": sources}

    if args.stage == "train":
        weak_rows = [{k: row[k] for k in ("id", "tokens", "weak_spans")} for row in rows]
        initial, observations = MultiSourceHMM.initialize_from_consensus(weak_rows, labels, sources)
        del observations
        settings = {"epochs": 20 if args.epochs is None else args.epochs, "pretrain_epochs": args.pretrain_epochs,
                    "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed}
        model, history = fit_context_model(weak_rows, lookup, labels, sources, args.model, **settings,
                                           device=device, initial_hmm=initial)
        report = {**identity, "settings": settings, "device": device, "torch_version": str(torch.__version__),
                  "documents": len(rows), "initialization": "train weak-span consensus with unit pseudocounts",
                  "history": history}
        save_context_model(model, checkpoint, report)
        write_json(results / f"train_{args.model}.json", report)
        return report

    model = load_context_model(checkpoint, identity, device)
    metrics = evaluate(rows, lambda row: model.predict(row, lookup(row)), read_json(vocab_path), stats["entity_types"])
    if inputs != validation_inputs(checkpoint, split_path, vocab_path):
        raise ValueError("validation inputs changed during evaluation; rerun validate")
    report = {"model": args.model, "split": split, "documents": len(rows), **inputs, **metrics}
    write_json(results / f"valid_metrics_{args.model}.json", report)
    return report
