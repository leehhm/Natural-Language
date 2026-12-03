"""Steps 10 and 11 using the checkpoints frozen at validation selection."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.context_experiment import choose_device
from src.data_adapter import normalize, read_json, read_rows, spans_to_tags, validate_spans, weak_label_ids, write_json
from src.final_evaluation import frozen_embeddings, load_frozen_models
from src.selection import MODELS, file_sha256, load_selection


def _predict(model, name, row, lookup):
    if name == "A":
        return model.predict(row)
    return model.predict(row, lookup(row))


def _keep_reviews(path, report):
    if not path.is_file():
        return
    old = read_json(path)
    if (old.get("checkpoint_sha256"), old.get("test_sha256")) != (report["checkpoint_sha256"], report["test_sha256"]):
        return

    def case_key(case):
        return case["document_id"], case["focus_start"], case["focus_end"], tuple(case["context"]["predicted_tags"])

    reviews = {case_key(case): case["manual_review"] for case in old["cases"] if case.get("manual_review")}
    for case in report["cases"]:
        case["manual_review"] = reviews.get(case_key(case), "")


def _score_error_positions(cases, rows, models, lookup, label_to_id):
    """Compare the gold and selected-model paths' local log factors at the first tag error."""
    import torch
    import numpy as np
    from src.hmm import emission_evidence

    by_id = {row["id"]: row for row in rows}
    with torch.inference_mode():
        for case in cases:
            row = by_id[case["document_id"]]
            pos = case["first_tag_mismatch"]
            context = case["context"]
            offset = pos - context["start"]
            observed = np.asarray(weak_label_ids(row, label_to_id)[pos])
            vector = lookup(row)[pos]
            local = {}
            for name, model in models.items():
                if name == "A":
                    transition = model.log_transition
                    evidence = emission_evidence(observed, model.log_emission)
                else:
                    device = model.transition_head.weight.device
                    transitions, emissions = model(torch.tensor(vector, device=device).reshape(1, 1, -1),
                                                   torch.tensor(observed, device=device, dtype=torch.long).reshape(1, 1, -1))
                    transition, evidence = transitions[0, 0].cpu().numpy(), emissions[0, 0].cpu().numpy()
                local[name] = {}
                for key, tags in (("gold", context["gold_tags"]), ("selected_prediction", context["predicted_tags"])):
                    prev = tags[offset - 1] if pos else "O"
                    current = tags[offset]
                    local[name][key] = {"previous_tag": prev, "current_tag": current,
                                        "log_transition": float(transition[label_to_id[prev], label_to_id[current]]),
                                        "log_weak_observation_likelihood": float(evidence[label_to_id[current]])}
            case["local_log_factors_at_first_tag_mismatch"] = local


def run_analysis(args, root, processed, results):
    from src.error_analysis import analyze_errors
    from src.figures import generate_figures

    device = choose_device(args.device)
    selection = load_selection(root, processed, results)
    chosen = selection["selected_model"]
    test = read_json(results / "test_metrics.json")
    test_path = processed / "test.jsonl"
    if (test["split"] != "test" or test["selected_model"] != chosen
            or test["selection_sha256"] != file_sha256(results / "selection.json")
            or test["test_sha256"] != file_sha256(test_path)
            or test["checkpoint_sha256"] != selection["fingerprints"]["checkpoints"]):
        raise ValueError("test_metrics.json no longer matches the selected checkpoints and test data; rerun test")
    rows = list(read_rows(test_path))
    stats = read_json(results / "data_stats.json")
    labels = sorted(stats["label_to_id"], key=stats["label_to_id"].get)
    models = load_frozen_models(root, stats, selection, device, MODELS)
    lookup, encoder = frozen_embeddings(rows, root / "data" / "embeddings", "test", selection["encoder"], device,
                                       args.local_files_only)
    print(f"Analyzing test errors for {chosen} on {device} ...", file=sys.stderr, flush=True)
    report = analyze_errors(read_rows(processed / "train.jsonl"), rows,
                            lambda row: _predict(models[chosen], chosen, row, lookup),
                            read_json(root / "vocab.json"), stats["sources"], labels)
    report.update(model=chosen, checkpoint_sha256=test["checkpoint_sha256"][chosen], test_sha256=test["test_sha256"],
                  device=device, embedding_encoder=encoder, saved_test_exact_match=test["models"][chosen]["all"])
    report["matches_saved_test_counts"] = all(report["exact_match"][key] == report["saved_test_exact_match"][key]
                                             for key in ("tp", "fp", "fn"))
    _score_error_positions(report["cases"], rows, models, lookup, stats["label_to_id"])
    valid = {name: read_json(results / f"valid_metrics_{name}.json") for name in MODELS}
    output = results / "error_analysis.json"
    with TemporaryDirectory(dir=results) as directory:
        staging = Path(directory)
        figures = generate_figures(staging, rows, lookup, models, labels, stats["sources"],
                                   valid, test["models"], report["cases"])
        if test["test_sha256"] != file_sha256(test_path) or selection != load_selection(root, processed, results):
            raise ValueError("experiment inputs changed during analysis; rerun analyze")
        report["figures"] = figures
        _keep_reviews(output, report)
        write_json(staging / output.name, report)
        figure_dir = results / "figures"
        figure_dir.mkdir(exist_ok=True)
        for name in figures["files"]:
            (staging / name).replace(figure_dir / name)
        (staging / output.name).replace(output)
    return {"model": chosen, "device": device, "documents": len(rows), "cases": len(report["cases"]),
            "matches_saved_test_counts": report["matches_saved_test_counts"], "report": str(output),
            "figures": figures["files"]}


def run_demo(args, root, processed, results):
    from src.weak_sources import annotate_texts

    device = choose_device(args.device)
    selection = load_selection(root, processed, results)
    chosen = selection["selected_model"]
    input_path = args.inputs or root / "new_inputs.json"
    input_hash = file_sha256(input_path)
    texts = read_json(input_path)
    if not isinstance(texts, list) or not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError(f"{input_path}: expected a JSON array of nonempty strings")
    stats = read_json(results / "data_stats.json")
    sources = stats["sources"]
    vocab = read_json(root / "vocab.json")
    rows = annotate_texts(texts, sources, args.upstream_dir or root.parent / "CHMM-ALT", rules_python=args.rules_python)
    if len(rows) != len(texts):
        raise ValueError("weak label generator returned a different number of documents")
    for text, row in zip(texts, rows):
        if row["text"] != text or not row["tokens"] or len(row["weak_spans"]) != len(sources):
            raise ValueError("weak labels do not match the input texts or frozen sources")
        for source, spans in zip(sources, row["weak_spans"]):
            validate_spans(spans, len(row["tokens"]), stats["entity_types"], source)
    model = load_frozen_models(root, stats, selection, device, [chosen])[chosen]
    lookup = encoder = None
    if chosen != "A":
        lookup, encoder = frozen_embeddings(rows, root / "data" / "embeddings", "demo", selection["encoder"], device,
                                           args.local_files_only)
    predictions = []
    for row in rows:
        tokens = row["tokens"]
        spans = _predict(model, chosen, row, lookup)
        predictions.append({"id": row["id"], "text": row["text"], "tokens": tokens,
                            "weak_spans_by_source": dict(zip(sources, row["weak_spans"])),
                            "predicted_tags": spans_to_tags(spans, len(tokens)),
                            "entities": [{"start": a, "end_exclusive": b, "type": kind, "text": " ".join(tokens[a:b])}
                                         for a, b, kind in spans],
                            "oov_flags": [normalize(token) not in vocab for token in tokens]})
    output = results / "new_predictions.json"
    if input_hash != file_sha256(input_path) or selection != load_selection(root, processed, results):
        raise ValueError("experiment or input sentences changed during inference; rerun demo")
    report = {"model": chosen, "checkpoint_sha256": selection["fingerprints"]["checkpoints"][chosen],
              "device": device, "embedding_encoder": encoder, "sources": sources,
              "input_sha256": input_hash, "predictions": predictions}
    with TemporaryDirectory(dir=results) as directory:
        staged = Path(directory) / output.name
        write_json(staged, report)
        staged.replace(output)
    return {"model": chosen, "device": device, "inputs": len(rows), "predictions": str(output)}
