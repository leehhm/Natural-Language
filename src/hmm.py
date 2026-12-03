"""Model A. Fit a fixed-transition, multi-source HMM using weak labels only."""

from collections import Counter

import numpy as np

from src.data_adapter import spans_to_tags, weak_label_ids
from src.inference import bio_path_to_spans, forward_backward, viterbi


def normalize_counts(counts):
    return counts / counts.sum(axis=-1, keepdims=True)


def consensus_spans(source_spans, length):
    votes = Counter(tuple(span) for spans in source_spans for span in spans)
    chosen = []
    occupied = np.zeros(length, dtype=bool)
    for span, _ in sorted(votes.items(), key=lambda item: (-item[1], -(item[0][1] - item[0][0]), item[0])):
        start, end, _ = span
        if not occupied[start:end].any():
            chosen.append(span)
            occupied[start:end] = True
    return chosen


def bio_transition_mask(labels):
    return np.array([[not current.startswith("I-") or previous in (f"B-{current[2:]}", current)
                      for current in labels] for previous in labels])


def observation_batches(observations, batch_size):
    ordered = sorted(observations, key=len)
    for offset in range(0, len(ordered), batch_size):
        batch = ordered[offset:offset + batch_size]
        lengths = np.array([len(document) for document in batch])
        padded = np.zeros((len(batch), lengths.max(), batch[0].shape[1]), dtype=np.intp)
        for index, document in enumerate(batch):
            padded[index, :len(document)] = document
        yield padded, lengths


def log_parameters(transition, emission):
    log_transition = np.full(transition.shape, -np.inf)
    np.log(transition, out=log_transition, where=transition > 0)
    return log_transition, np.log(emission).swapaxes(-1, -2)


def emission_evidence(observations, log_emission):
    return log_emission[np.arange(log_emission.shape[0]), observations].sum(axis=-2)


class MultiSourceHMM:
    def __init__(self, labels, sources, transition, emission):
        self.labels = tuple(labels)
        self.label_to_id = {label: idx for idx, label in enumerate(labels)}
        self.sources = tuple(sources)
        self.transition = transition
        self.emission = emission
        self.log_transition, self.log_emission = log_parameters(transition, emission)

    @classmethod
    def initialize_from_consensus(cls, rows, labels, sources):
        if not rows:
            raise ValueError("expected at least one training document")
        label_to_id = {label: idx for idx, label in enumerate(labels)}
        states = len(labels)
        allowed = bio_transition_mask(labels)
        transition_counts = allowed.astype(float)
        emission_counts = np.ones((len(sources), states, states))
        observations = []
        for row in rows:
            obs = np.array(weak_label_ids(row, label_to_id), dtype=np.intp)
            observations.append(obs)
            length = len(obs)
            weak_consensus = consensus_spans(row["weak_spans"], length)
            path = np.array([label_to_id[tag] for tag in spans_to_tags(weak_consensus, length)])
            np.add.at(transition_counts, (np.r_[0, path[:-1]], path), 1)
            for source in range(len(sources)):
                np.add.at(emission_counts[source], (path, obs[:, source]), 1)

        return cls(labels, sources, normalize_counts(transition_counts), normalize_counts(emission_counts)), observations

    @classmethod
    def fit(cls, rows, labels, sources, epochs, batch_size=16):
        if epochs < 1 or batch_size < 1:
            raise ValueError("training requires positive epochs and a positive batch size")
        initial, observations = cls.initialize_from_consensus(rows, labels, sources)
        transition, emission = initial.transition, initial.emission
        allowed = bio_transition_mask(labels)
        batches = list(observation_batches(observations, batch_size))
        history = []
        for _ in range(epochs):
            log_transition, log_emission = log_parameters(transition, emission)
            transition_counts = allowed.astype(float)
            emission_counts = np.ones_like(emission)
            total_log_likelihood = 0.0
            for observations_batch, lengths in batches:
                evidence = emission_evidence(observations_batch, log_emission)
                log_likelihood, gamma, counts = forward_backward(evidence, log_transition, lengths)
                total_log_likelihood += log_likelihood.sum()
                transition_counts += counts
                for source in range(len(sources)):
                    np.add.at(emission_counts[source].T, observations_batch[:, :, source], gamma)
            transition = normalize_counts(transition_counts)
            emission = normalize_counts(emission_counts)
            history.append(float(total_log_likelihood))

        return cls(labels, sources, transition, emission), history

    def predict(self, document):
        observations = np.array(weak_label_ids(document, self.label_to_id), dtype=np.intp)
        path = viterbi(emission_evidence(observations, self.log_emission), self.log_transition)
        return bio_path_to_spans(path, self.labels)

    def save(self, path, input_hashes):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, labels=self.labels, sources=self.sources,
                     input_hashes=input_hashes, transition=self.transition, emission=self.emission)
        temporary.replace(path)

    @classmethod
    def load(cls, path, labels, sources, input_hashes):
        with np.load(path, allow_pickle=False) as saved:
            if (tuple(saved["labels"]) != tuple(labels) or tuple(saved["sources"]) != tuple(sources)
                    or tuple(saved["input_hashes"]) != tuple(input_hashes)):
                raise ValueError("checkpoint does not match the prepared dataset; retrain model A")
            return cls(labels, sources, saved["transition"], saved["emission"])
