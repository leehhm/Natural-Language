"""Read the span-based BC5CDR release and preserve document offsets."""

import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
from uuid import uuid4


SPLITS = ("train", "valid", "test")
SCHEMA_VERSION = 1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def normalize(token):
    return token.lower()


def validate_spans(spans, length, entity_types, location):
    if not isinstance(spans, list):
        raise ValueError(f"{location}: expected a list of spans")
    for span in spans:
        if not isinstance(span, list) or len(span) != 3:
            raise ValueError(f"{location}: invalid span {span!r}")
        start, end, entity_type = span
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= length or entity_type not in entity_types):
            raise ValueError(f"{location}: invalid span {span!r}")

    ordered = sorted(spans)
    for previous, current in zip(ordered, ordered[1:]):
        if current[0] < previous[1]:
            raise ValueError(f"{location}: overlapping spans {previous!r} and {current!r}")
    return ordered


def spans_to_tags(spans, length):
    tags = ["O"] * length
    for start, end, entity_type in spans:
        tags[start] = f"B-{entity_type}"
        tags[start + 1:end] = [f"I-{entity_type}"] * (end - start - 1)
    return tags


def weak_label_ids(document, label_to_id):
    """Expand one document's source spans to token-major BIO IDs [T, K]."""
    length = len(document["tokens"])
    source_tags = [spans_to_tags(spans, length) for spans in document["weak_spans"]]
    return [[label_to_id[tag] for tag in tags] for tags in zip(*source_tags)]


def load_split(records, split, entity_types, sources):
    if not isinstance(records, dict) or not records:
        raise ValueError(f"{split}: expected nonempty document object")
    documents = []
    for raw_id, record in records.items():
        document_id = f"{split}:{raw_id}"
        tokens = record["data"]["text"]
        if not isinstance(tokens, list) or not tokens or any(
                not isinstance(token, str) or not token.strip() for token in tokens):
            raise ValueError(f"{document_id}: empty or invalid tokens")
        gold_spans = validate_spans(record["label"], len(tokens), entity_types, document_id + " gold")
        observations = record["weak_labels"]
        if not isinstance(observations, list) or len(observations) != len(sources):
            raise ValueError(f"{document_id}: expected {len(sources)} weak sources")
        weak_spans = [
            validate_spans(spans, len(tokens), entity_types, f"{document_id} {source}")
            for source, spans in zip(sources, observations)
        ]
        documents.append({"id": document_id, "tokens": tokens,
                          "gold_spans": gold_spans, "weak_spans": weak_spans})
    return documents


def summarize_split(documents, sources, labels, seen, split):
    tag_counts = Counter(dict.fromkeys(labels, 0))
    entity_counts = Counter()
    source_counts = [0] * len(sources)
    duplicate_within = duplicate_cross = token_count = 0
    for document in documents:
        tokens = document["tokens"]
        key = tuple(map(normalize, tokens))
        previous_splits = seen.setdefault(key, set())
        duplicate_within += split in previous_splits
        duplicate_cross += bool(previous_splits - {split})
        previous_splits.add(split)
        token_count += len(tokens)
        tag_counts.update(spans_to_tags(document["gold_spans"], len(tokens)))
        entity_counts.update(kind for _, _, kind in document["gold_spans"])
        for index, spans in enumerate(document["weak_spans"]):
            source_counts[index] += sum(end - start for start, end, _ in spans)

    return {
        "documents": len(documents),
        "tokens": token_count,
        "max_document_tokens": max(len(doc["tokens"]) for doc in documents),
        "gold_tag_counts": dict(tag_counts),
        "gold_entity_counts": dict(entity_counts),
        "duplicate_within_split": duplicate_within,
        "duplicate_cross_split": duplicate_cross,
        "weak_source_observation_rates": {
            source: count / token_count for source, count in zip(sources, source_counts)
        },
    }


def inspect_dataset(data_dir, revision=None):
    # The file digests identify the data. Keep the published source location portable.
    default_data = Path(__file__).resolve().parents[2] / "CHMM-ALT" / "data" / "BC5CDR"
    source_location = "../CHMM-ALT/data/BC5CDR" if data_dir.resolve() == default_data else data_dir.resolve().name
    filenames = ("meta.json", *(f"{split}.json" for split in SPLITS))
    raw = {name: (data_dir / name).read_bytes() for name in filenames}
    meta = json.loads(raw["meta.json"])
    sources = meta["lf"]
    entity_types = meta["entity_types"]
    if (not isinstance(sources, list) or not sources or len(sources) != meta["num_lf"]
            or any(not isinstance(source, str) or not source for source in sources)
            or len(sources) != len(set(sources))):
        raise ValueError("meta.json: invalid weak source names or count")
    if entity_types != ["Chemical", "Disease"]:
        raise ValueError(f"meta.json: unexpected BC5CDR entity types {entity_types!r}")
    labels = ["O", *(f"{prefix}-{kind}" for kind in entity_types for prefix in ("B", "I"))]
    if len(labels) != meta["num_labels"]:
        raise ValueError("meta.json: inconsistent BIO label count")

    datasets = {}
    stats = {}
    seen = {}
    for split in SPLITS:
        rows = load_split(json.loads(raw[f"{split}.json"]), split, entity_types, sources)
        datasets[split] = rows
        stats[split] = summarize_split(rows, sources, labels, seen, split)

    report = {
        "schema_version": SCHEMA_VERSION,
        "python_version": platform.python_version(),
        "input_directory": source_location,
        "upstream_revision": revision,
        "upstream_repository": "https://github.com/Yinghao-Li/CHMM-ALT",
        "input_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in raw.items()},
        "source_policy": "all sources in meta.json lf order; no gold-based source selection",
        "source_count": len(sources),
        "sources": sources,
        "entity_types": entity_types,
        "label_to_id": {label: index for index, label in enumerate(labels)},
        "duplicate_policy": "report exact lowercase token sequence matches; keep official splits",
        "splits": stats,
    }
    return datasets, report
