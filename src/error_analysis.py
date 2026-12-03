"""Document-level exact-span errors and reproducible examples from failed documents."""

import hashlib
from collections import Counter, defaultdict, deque

from src.data_adapter import normalize, spans_to_tags
from src.evaluate import add_span_counts, precision_recall_f1


def _errors(gold, predicted):
    # Connect intersecting spans so a split or a merge appears once. Adjacent
    # [start, end) spans have no shared token and belong to separate groups.
    items = sorted([(span, "gold") for span in gold - predicted]
                   + [(span, "predicted") for span in predicted - gold])
    groups = []
    for span, side in items:
        start, end, _ = span
        if not groups or start >= groups[-1]["end"]:
            groups.append({"start": start, "end": end, "gold": [], "predicted": []})
        group = groups[-1]
        group[side].append(span)
        group["end"] = max(group["end"], end)
    return groups


def _error_kind(group):
    gold, predicted = group["gold"], group["predicted"]
    if not gold:
        return "spurious"
    if not predicted:
        return "missed"
    boundary = {s[:2] for s in gold} != {s[:2] for s in predicted}
    type_error = any(g[2] != p[2] for g in gold for p in predicted
                     if g[0] < p[1] and p[0] < g[1])
    if boundary and type_error:
        return "boundary_and_type"
    return "boundary" if boundary else "type"


def _rank(document_id, group):
    key = f"{document_id}/{group['start']}/{group['end']}".encode("utf-8")
    return hashlib.sha256(key).digest()


def _span_evidence(spans, tokens, weak):
    evidence = []
    for start, end, kind in spans:
        exact, overlap = [], []
        for source, candidates in weak.items():
            if (start, end, kind) in candidates:
                exact.append(source)
            elif any(a < end and start < b for a, b, _ in candidates):
                overlap.append(source)
        evidence.append({"start": start, "end": end, "type": kind, "text": " ".join(tokens[start:end]),
                         "exact_sources": exact, "overlap_only_sources": overlap})
    return evidence


def _describe_case(row, predictions, group, kind, train_counts, vocab, sources):
    tokens = row["tokens"]
    start, end = group["start"], group["end"]
    left = max(0, start - 10)
    right = min(len(tokens), end + 10)
    gold_tags = spans_to_tags(row["gold_spans"], len(tokens))
    predicted_tags = spans_to_tags(predictions, len(tokens))
    weak = {source: [tuple(span) for span in spans if span[0] < end and start < span[1]]
            for source, spans in zip(sources, row["weak_spans"])}
    gold = _span_evidence(group["gold"], tokens, weak)
    predicted = _span_evidence(group["predicted"], tokens, weak)
    hypotheses = []
    if any(not s["exact_sources"] for s in gold):
        hypotheses.append("정답 범위와 유형에 정확히 일치하는 정보원 출력이 부족해 해당 경로의 방출 근거가 약했을 수 있습니다.")
    if any(s["exact_sources"] for s in predicted):
        hypotheses.append("일부 정보원의 범위와 유형이 잘못된 예측과 일치해 그 경로를 지지했을 수 있습니다.")
    if not hypotheses:
        hypotheses.append("정보원별 방출 점수와 주변 태그의 전이 점수를 결합하면서 정답 경로의 점수가 밀렸을 수 있습니다.")
    mismatch = next(i for i in range(start, end) if gold_tags[i] != predicted_tags[i])
    return {
        "document_id": row["id"], "focus_start": start, "focus_end": end, "first_tag_mismatch": mismatch,
        "error_types": kind.split("_and_"), "gold_errors": gold, "predicted_errors": predicted,
        "context": {"start": left, "end": right, "tokens": tokens[left:right],
                    "gold_tags": gold_tags[left:right], "predicted_tags": predicted_tags[left:right]},
        "affected_tokens": [{"index": i, "token": tokens[i], "oov": normalize(tokens[i]) not in vocab,
                             "train_frequency": train_counts[normalize(tokens[i])]}
                            for i in range(start, end)],
        "weak_spans_overlapping_focus_by_source": weak,
        "possible_causes": hypotheses, "manual_review": "",
    }


def analyze_errors(train_rows, test_rows, predict, vocab, sources, labels, *, limit=10):
    """Score every document; sample at most one local error per failed document."""
    if limit < 1:
        raise ValueError("error case limit must be positive")
    train_counts = Counter(normalize(token) for row in train_rows for token in row["tokens"])
    documents = 0
    counts = Counter()
    failed = {}
    candidates = defaultdict(list)
    for row in test_rows:
        documents += 1
        model_input = {k: row[k] for k in ("id", "tokens", "weak_spans")}
        predicted = {tuple(span) for span in predict(model_input)}
        gold = {tuple(span) for span in row["gold_spans"]}
        add_span_counts(counts, gold, predicted)
        if gold == predicted:
            continue
        doc_id = row["id"]
        failed[doc_id] = (row, predicted)
        for group in _errors(gold, predicted):
            candidates[_error_kind(group)].append((_rank(doc_id, group), doc_id, group))

    # Cycle through error kinds, starting with the rarest. Sort by a stable
    # content-independent hash within each kind, then avoid repeated documents.
    frequencies = {kind: len(values) for kind, values in candidates.items()}
    queues = [(kind, deque(sorted(candidates[kind], key=lambda value: value[0])))
              for kind in sorted(candidates, key=lambda key: (frequencies[key], key))]
    selected_docs = set()
    cases = []
    while len(cases) < min(limit, len(failed)):
        for kind, queue in queues:
            while queue and queue[0][1] in selected_docs:
                queue.popleft()
            if queue:
                _, doc_id, group = queue.popleft()
                row, predicted = failed[doc_id]
                cases.append(_describe_case(row, predicted, group, kind, train_counts, vocab, sources))
                selected_docs.add(doc_id)
                if len(cases) == limit:
                    break
    return {
        "split": "test", "documents": documents, "failed_documents": len(failed),
        "exact_match": precision_recall_f1(counts), "error_components_by_kind": frequencies,
        "sampling": "one error per distinct failed document; round-robin by error kind, rarest first; "
                    "SHA-256 of document ID and offsets orders candidates within each kind",
        "offsets": "zero-based original document token offsets; end exclusive",
        "bio_labels": list(labels), "cases": cases,
    }
