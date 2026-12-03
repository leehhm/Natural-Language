"""Frozen BERT word embeddings for pretokenized BC5CDR documents."""

import hashlib
import json
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
import sqlite3
import sys
import tempfile

import numpy as np


CACHE_VERSION = 1


def token_digest(tokens):
    data = json.dumps(tokens, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _document_index(rows):
    index = {}
    for row in rows:
        doc_id, tokens = row["id"], row["tokens"]
        if doc_id in index or not tokens:
            raise ValueError(f"duplicate document ID or empty document: {doc_id}")
        index[doc_id] = (len(tokens), token_digest(tokens))
    if not index:
        raise ValueError("cannot cache an empty split")
    return index


def _database(cache_dir, split):
    if split not in ("train", "valid", "test", "demo"):
        raise ValueError(f"unknown split: {split}")
    return Path(cache_dir) / f"{split}.sqlite3"


def load_embeddings(rows, cache_dir, split):
    """Validate the split and return (embedding_for(document), encoder_identity)."""
    database = _database(cache_dir, split)
    if not database.is_file():
        raise FileNotFoundError(f"{database} is missing; run the embeddings stage for {split}")
    uri = database.resolve().as_uri() + "?mode=ro"
    index = _document_index(rows)
    try:
        with closing(sqlite3.connect(uri, uri=True)) as db:
            metadata = db.execute("SELECT manifest FROM metadata").fetchone()
            if metadata is None:
                raise ValueError(f"{split} embedding cache has an empty manifest")
            manifest, = metadata
            saved = {doc_id: (size, digest) for doc_id, size, digest in
                     db.execute("SELECT id, words, tokens_sha256 FROM documents")}
    except sqlite3.DatabaseError as error:
        raise ValueError(f"cannot read {split} embedding cache: {error}") from error
    identity = json.loads(manifest)
    if identity["cache_version"] != CACHE_VERSION or saved != index:
        raise ValueError(f"{split} embeddings do not match the current token sequences or cache version")

    def embedding_for(document):
        doc_id = document["id"]
        tokens = document["tokens"]
        expected = (len(tokens), token_digest(tokens))
        if index.get(doc_id) != expected:
            raise ValueError(f"token sequence differs from cached document {doc_id}")
        # Keep each read bound to a single committed cache, even if another process rebuilds it.
        with closing(sqlite3.connect(uri, uri=True)) as db:
            record = db.execute(
                "SELECT vectors, vectors_sha256 FROM documents, metadata "
                "WHERE id=? AND tokens_sha256=? AND manifest=?",
                (doc_id, expected[1], manifest),
            ).fetchone()
        if record is None:
            raise ValueError(f"embedding cache changed for {doc_id}")
        data, digest = record
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"damaged embedding data for {doc_id}")
        return np.frombuffer(data, dtype="<f4").reshape(expected[0], identity["hidden_size"])

    return embedding_for, identity


def word_chunks(tokens, tokenizer, max_positions):
    """Yield BERT input IDs and the first subword index of each original word."""
    if max_positions < 3 or None in (tokenizer.unk_token_id, tokenizer.cls_token_id, tokenizer.sep_token_id):
        raise ValueError("expected a BERT tokenizer with UNK, CLS, SEP and room for one input token")
    capacity = max_positions - 2
    encoded = tokenizer(tokens, is_split_into_words=True, add_special_tokens=False,
                        truncation=False, return_attention_mask=False, verbose=False)
    words = [[] for _ in tokens]
    word_ids = encoded.word_ids()
    if len(word_ids) != len(encoded["input_ids"]) or any(
            word_id is None or not 0 <= word_id < len(tokens) for word_id in word_ids):
        raise ValueError("tokenizer did not return a word index for every subword")
    for word_id, piece_id in zip(word_ids, encoded["input_ids"]):
        words[word_id].append(piece_id)

    ids = [tokenizer.cls_token_id]
    first = []
    for pieces in words:
        # A word normalized to empty or too long for a whole window gets one UNK.
        if not pieces or len(pieces) > capacity:
            pieces = [tokenizer.unk_token_id]
        if len(ids) - 1 + len(pieces) > capacity:
            yield ids + [tokenizer.sep_token_id], first
            ids, first = [tokenizer.cls_token_id], []
        first.append(len(ids))
        ids.extend(pieces)
    if first:
        yield ids + [tokenizer.sep_token_id], first


def _local_checkpoint_digest(folder):
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in
                   {".json", ".txt", ".safetensors", ".bin", ".model"})
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            file_hash = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                file_hash.update(block)
        digest.update(file_hash.digest())
    return digest.hexdigest()


def build_embeddings(rows, cache_dir, split, model_name_or_path, revision, device, *, local_files_only=False):
    """Encode a split or reuse its verified cache. Returns the load_embeddings pair."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    rows = list(rows)
    index = _document_index(rows)
    database = _database(cache_dir, split)
    location = str(model_name_or_path)
    folder = Path(location)
    settings = {"local_files_only": local_files_only}
    if folder.is_dir():
        location = str(folder.resolve())
        checkpoint = _local_checkpoint_digest(folder)
        config = AutoConfig.from_pretrained(location, **settings)
    else:
        config = AutoConfig.from_pretrained(location, revision=revision, **settings)
        checkpoint = getattr(config, "_commit_hash", None)
        if not checkpoint:
            raise ValueError("the remote BERT checkpoint needs a resolved immutable revision")
        settings["revision"] = checkpoint
    if config.model_type != "bert":
        raise ValueError(f"expected a BERT/SciBERT checkpoint, got {config.model_type}")
    tokenizer = AutoTokenizer.from_pretrained(location, use_fast=True, **settings)
    if not tokenizer.is_fast:
        raise ValueError("word alignment requires a fast BERT tokenizer")
    max_positions = min(config.max_position_embeddings, tokenizer.model_max_length)
    identity = {
        "cache_version": CACHE_VERSION, "model": location, "checkpoint": checkpoint,
        "hidden_size": config.hidden_size, "max_positions": max_positions, "dtype": "float32",
        "pooling": "first_subword", "layer": "last", "chunking": "nonoverlapping_whole_words",
        "empty_or_oversized_word": "unk", "torch_version": str(torch.__version__),
        "transformers_version": version("transformers"), "tokenizers_version": version("tokenizers"),
    }
    if database.exists():
        try:
            lookup, saved_identity = load_embeddings(rows, cache_dir, split)
            if saved_identity == identity:
                for row in rows:
                    lookup(row)  # Validate all vector checksums before reporting cache reuse.
                return lookup, saved_identity
        except (sqlite3.DatabaseError, KeyError, ValueError):
            pass  # Rebuild into a new file; retain the previous cache until the new one is complete.

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(location, config=config, **settings).to(device)
    model.requires_grad_(False)
    model.eval()
    database.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=database.parent) as workdir:
        temporary = Path(workdir) / "embeddings.sqlite3"
        with closing(sqlite3.connect(temporary)) as db, torch.inference_mode():
            db.execute("CREATE TABLE metadata (manifest TEXT NOT NULL)")
            db.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, words INTEGER, tokens_sha256 TEXT, "
                       "vectors_sha256 TEXT, vectors BLOB NOT NULL)")
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(identity, sort_keys=True),))
            for number, row in enumerate(rows, 1):
                chunks = []
                for ids, first in word_chunks(row["tokens"], tokenizer, max_positions):
                    input_ids = torch.tensor([ids], device=device)
                    hidden = model(input_ids=input_ids).last_hidden_state[0, first]
                    chunks.append(hidden.float().cpu().numpy())
                vectors = np.concatenate(chunks).astype("<f4", copy=False)
                words, digest = index[row["id"]]
                if vectors.shape != (words, config.hidden_size) or not np.isfinite(vectors).all():
                    raise ValueError(f"invalid encoder output for {row['id']}")
                data = vectors.tobytes()
                db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                           (row["id"], words, digest, hashlib.sha256(data).hexdigest(), data))
                if number % 50 == 0 or number == len(rows):
                    print(f"{split} embeddings: {number}/{len(rows)} documents", file=sys.stderr, flush=True)
            db.commit()
        temporary.replace(database)
    return load_embeddings(rows, cache_dir, split)
