"""Offline CLI integration with a small local BERT and synthetic span annotations."""

import contextlib
import csv
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from src.data_adapter import read_json, write_json, write_rows


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "transformers")),
                     "requires PyTorch and Transformers")
class ContextCLITests(unittest.TestCase):
    def test_local_training_selection_and_final_evaluation(self):
        import torch
        from transformers import BertConfig, BertModel, BertTokenizerFast

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

        with tempfile.TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            root = Path(directory)
            encoder = root / "tiny-bert"
            encoder.mkdir()
            words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "aspirin", "treats", "fever", "pain"]
            (encoder / "vocab.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
            config = BertConfig(vocab_size=len(words), hidden_size=8, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=12, max_position_embeddings=16)
            torch.manual_seed(11)
            BertModel(config).save_pretrained(encoder)
            tokenizer = BertTokenizerFast.from_pretrained(str(encoder), local_files_only=True)
            tokenizer.save_pretrained(encoder)

            processed = root / "data" / "processed"
            results = root / "results"
            labels = ["O", "B-Chemical", "I-Chemical", "B-Disease", "I-Disease"]
            write_json(results / "data_stats.json", {
                "sources": ["rule-one", "rule-two"], "entity_types": ["Chemical", "Disease"],
                "label_to_id": {label: i for i, label in enumerate(labels)},
            })
            write_json(root / "vocab.json", {"<UNK>": 0, "aspirin": 1, "treats": 2, "fever": 3})
            for split in ("train", "valid"):
                rows = [
                    {"id": f"{split}:0", "tokens": ["aspirin", "treats", "fever"],
                     "gold_spans": [[0, 1, "Chemical"], [2, 3, "Disease"]],
                     "weak_spans": [[[0, 1, "Chemical"]], [[2, 3, "Disease"]]]},
                    {"id": f"{split}:1", "tokens": ["pain"], "gold_spans": [[0, 1, "Disease"]],
                     "weak_spans": [[], [[0, 1, "Disease"]]]},
                ]
                write_rows(processed / f"{split}.jsonl", rows)

            def invoke(*arguments):
                with patch.object(sys, "argv", ["main.py", *arguments]), contextlib.redirect_stdout(io.StringIO()):
                    main.main()

            with patch.multiple(main, ROOT=root, PROCESSED=processed, RESULTS=results), \
                    patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
                invoke("embeddings", "--encoder", str(encoder), "--local-files-only", "--device", "cpu")
                validation_f1 = {}
                for model in ("A", "B", "C"):
                    with self.subTest(model=model):
                        invoke("train", "--model", model, "--epochs", "1", "--batch-size", "2", "--device", "cpu")
                        filename = "A.npz" if model == "A" else f"{model}.pt"
                        self.assertTrue((root / "models" / filename).is_file())
                        self.assertTrue((results / f"train_{model}.json").is_file())
                        invoke("validate", "--model", model, "--device", "cpu")
                        report = read_json(results / f"valid_metrics_{model}.json")
                        self.assertEqual((report["model"], report["split"], report["tokens"]), (model, "valid", 4))
                        self.assertEqual(report["all"]["fn"] + report["all"]["tp"], 3)
                        self.assertTrue(0.0 <= report["all"]["f1"] <= 1.0)
                        validation_f1[model] = report["all"]["f1"]

                # Selection must work before any test documents are available.
                self.assertFalse((processed / "test.jsonl").exists())
                invoke("select")
                selected = max(validation_f1, key=validation_f1.get)
                self.assertEqual(read_json(results / "selection.json")["selected_model"], selected)
                with (results / "valid_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
                    self.assertEqual([row["model"] for row in csv.DictReader(stream)], ["A", "B", "C"])

                write_rows(processed / "test.jsonl", [
                    {"id": "test:0", "tokens": ["aspirin", "treats", "pain"],
                     "gold_spans": [[0, 1, "Disease"], [1, 2, "Chemical"]],
                     "weak_spans": [[[0, 1, "Chemical"]], [[2, 3, "Disease"]]]}
                ])
                invoke("test", "--device", "cpu", "--local-files-only")
                output = results / "test_metrics.json"
                final_report = read_json(output)
                self.assertEqual(final_report["selected_model"], selected)
                for model in ("A", "B", "C"):
                    metrics = final_report["models"][model]
                    self.assertEqual(metrics["tokens"], 3)
                    self.assertEqual(metrics["all"]["tp"] + metrics["all"]["fn"], 2)
                with (results / "test_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
                    self.assertEqual([row["model"] for row in csv.DictReader(stream)], ["A", "B", "C"])

                # Synthetic observations exercise the inference/export boundary. The
                # real tagger and external dictionaries are separate integration inputs.
                texts = ["aspirin treats pain", "fever", "pain", "aspirin", "aspirin treats fever"]
                demo_path = root / "new_inputs.json"
                write_json(demo_path, texts)
                annotated = [{"id": f"new:{i}", "text": text, "tokens": text.split(), "weak_spans": [[], []]}
                             for i, text in enumerate(texts)]
                with patch("src.weak_sources.annotate_texts", return_value=annotated) as tagger:
                    invoke("finish", "--device", "cpu", "--local-files-only")
                    self.assertEqual(tagger.call_args.args[0], texts)
                analysis = read_json(results / "error_analysis.json")
                self.assertEqual(analysis["model"], selected)
                self.assertTrue(analysis["matches_saved_test_counts"])
                self.assertEqual(set(analysis["cases"][0]["local_log_factors_at_first_tag_mismatch"]), {"A", "B", "C"})
                for name in analysis["figures"]["files"]:
                    self.assertTrue((results / "figures" / name).is_file())
                demo = read_json(results / "new_predictions.json")
                self.assertEqual(demo["model"], selected)
                self.assertEqual([r["text"] for r in demo["predictions"]], texts)
                for record in demo["predictions"]:
                    self.assertEqual(len(record["predicted_tags"]), len(record["oov_flags"]))
                    self.assertEqual(len(record["weak_spans_by_source"]), 2)

                # The tiny fixture can select A on a tie. Exercise B's separate
                # demo embedding cache with its actual fitted weights as well.
                manifest = read_json(results / "selection.json")
                with patch("src.post_evaluation.load_selection", return_value={**manifest, "selected_model": "B"}), \
                        patch("src.weak_sources.annotate_texts", return_value=annotated):
                    invoke("demo", "--device", "cpu", "--local-files-only")
                contextual_demo = read_json(results / "new_predictions.json")
                self.assertTrue((root / "data/embeddings/demo.sqlite3").is_file())
                self.assertEqual(contextual_demo["embedding_encoder"], manifest["encoder"])
                self.assertEqual([len(r["predicted_tags"]) for r in contextual_demo["predictions"]],
                                 [len(r["tokens"]) for r in annotated])

                # Zip-based checkpoints can still be decoded with trailing bytes.
                # Reject changed bytes even if the model would produce the same output.
                with (root / "models" / "B.pt").open("ab") as checkpoint:
                    checkpoint.write(b"changed after selection")
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    invoke("test", "--device", "cpu", "--local-files-only")
                self.assertEqual(read_json(output), final_report)
