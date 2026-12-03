import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from src.embeddings import CACHE_VERSION, build_embeddings, load_embeddings, token_digest, word_chunks


class AlignmentTests(unittest.TestCase):
    def test_alignment_across_chunks_and_normalized_empty_word(self):
        class Tokenized(dict):
            def word_ids(self):
                return [0, 0, 1, 3, 3, 3, 3]

        class Tokenizer:
            cls_token_id, sep_token_id, unk_token_id = 101, 102, 100

            def __call__(self, tokens, **kwargs):
                return Tokenized(input_ids=[5, 6, 7, 8, 9, 10, 11])

        chunks = list(word_chunks(["aspirin", "a", "\x00", "oversized"], Tokenizer(), 5))
        self.assertEqual(chunks, [([101, 5, 6, 7, 102], [1, 3]),
                                  ([101, 100, 100, 102], [1, 2])])

    def test_cache_rejects_misalignment_and_damaged_vectors(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            document = {"id": "train:0", "tokens": ["a", "b"]}
            matrix = np.array([[0, 1], [2, 3]], dtype="<f4")
            data = matrix.tobytes()
            database = cache / "train.sqlite3"
            db = sqlite3.connect(database)
            try:
                db.execute("CREATE TABLE metadata (manifest TEXT)")
                db.execute("CREATE TABLE documents (id TEXT, words INTEGER, tokens_sha256 TEXT, "
                           "vectors_sha256 TEXT, vectors BLOB)")
                identity = {"cache_version": CACHE_VERSION, "hidden_size": 2}
                db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(identity),))
                db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?)", (
                    document["id"], 2, token_digest(document["tokens"]), hashlib.sha256(data).hexdigest(), data))
                db.commit()
                lookup, key = load_embeddings([document], cache, "train")
                self.assertEqual(key, identity)
                np.testing.assert_array_equal(lookup(document), matrix)
                changed = {"id": "train:0", "tokens": ["b", "a"]}
                with self.assertRaises(ValueError):
                    load_embeddings([changed], cache, "train")
                with self.assertRaises(ValueError):
                    lookup(changed)
                db.execute("UPDATE documents SET vectors_sha256 = 'broken'")
                db.commit()
                with self.assertRaisesRegex(ValueError, "damaged"):
                    lookup(document)
            finally:
                db.close()


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch", "transformers")),
                     "tiny BERT integration requires torch and transformers")
class LocalEncoderTests(unittest.TestCase):
    def test_offline_checkpoint_and_split_reuse(self):
        import torch
        from transformers import AutoTokenizer, BertConfig, BertModel

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "encoder"
            cache = Path(temporary) / "cache"
            checkpoint.mkdir()
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alpha", "bio", "##logy", "."]
            (checkpoint / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
            config = BertConfig(vocab_size=len(vocab), hidden_size=8, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=16, max_position_embeddings=6)
            encoder = BertModel(config).eval()
            encoder.save_pretrained(checkpoint)
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True, local_files_only=True)
            doc = {"id": "train:0", "tokens": ["alpha", "biology", ".", "alpha", "biology"]}
            lookup, identity = build_embeddings([doc], cache, "train", checkpoint, None, "cpu",
                                                local_files_only=True)
            with torch.inference_mode():
                parts = []
                for words, first in [(doc["tokens"][:3], [1, 2, 4]), (doc["tokens"][3:], [1, 2])]:
                    encoded = tokenizer(words, is_split_into_words=True, return_tensors="pt")
                    parts.append(encoder(**encoded).last_hidden_state[0, first].numpy())
                np.testing.assert_allclose(lookup(doc), np.concatenate(parts), atol=1e-5)
            built_at = (cache / "train.sqlite3").stat().st_mtime_ns
            _, reused = build_embeddings([doc], cache, "train", checkpoint, None, "cpu",
                                         local_files_only=True)
            self.assertEqual(identity, reused)
            self.assertEqual(built_at, (cache / "train.sqlite3").stat().st_mtime_ns)
            valid = {**doc, "id": "valid:0"}
            _, same = build_embeddings([valid], cache, "valid", checkpoint, None, "cpu",
                                       local_files_only=True)
            self.assertEqual(identity, same)
