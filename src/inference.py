"""Log-space inference for a first-order HMM with a virtual O start state."""

import numpy as np


def bio_path_to_spans(path, labels):
    """Convert a BIO-constrained Viterbi path to end-exclusive entity spans."""
    spans = []
    for position, state in enumerate(path):
        label = labels[state]
        if label.startswith("B-"):
            spans.append((position, position + 1, label[2:]))
        elif label.startswith("I-"):
            start, _, kind = spans[-1]
            spans[-1] = (start, position + 1, kind)
    return spans


def forward_backward(log_evidence, log_transition, lengths):
    """Return log likelihood, valid-token posteriors, and expected transition counts."""
    batch_size, steps, _ = log_evidence.shape
    valid = np.arange(steps) < lengths[:, None]
    evidence = np.where(valid[:, :, None], log_evidence, 0.0)
    alpha = np.empty_like(evidence)
    beta = np.zeros_like(evidence)
    alpha[:, 0] = log_transition[0] + evidence[:, 0]
    for t in range(1, steps):
        alpha[:, t] = evidence[:, t] + np.logaddexp.reduce(
            alpha[:, t - 1, :, None] + log_transition, axis=1)
    for t in reversed(range(steps - 1)):
        beta[:, t] = np.logaddexp.reduce(
            log_transition + (evidence[:, t + 1] + beta[:, t + 1])[:, None, :], axis=2)

    log_likelihood = np.logaddexp.reduce(alpha[np.arange(batch_size), lengths - 1], axis=1)
    gamma = np.exp(alpha + beta - log_likelihood[:, None, None]) * valid[:, :, None]
    log_xi = (alpha[:, :-1, :, None] + log_transition
              + (evidence[:, 1:] + beta[:, 1:])[:, :, None, :]
              - log_likelihood[:, None, None, None])
    transition_counts = (np.exp(log_xi) * valid[:, 1:, None, None]).sum(axis=(0, 1))
    transition_counts[0] += gamma[:, 0].sum(axis=0)
    return log_likelihood, gamma, transition_counts


def viterbi(log_evidence, log_transition):
    """Decode a document with either a shared or a per-token transition matrix."""
    steps, states = log_evidence.shape
    transition = np.broadcast_to(log_transition, (steps, states, states))
    score = transition[0, 0] + log_evidence[0]
    back = np.empty((steps, states), dtype=np.intp)
    for t in range(1, steps):
        candidates = score[:, None] + transition[t]
        back[t] = candidates.argmax(axis=0)
        score = candidates.max(axis=0) + log_evidence[t]

    path = np.empty(steps, dtype=np.intp)
    path[-1] = score.argmax()
    for t in reversed(range(1, steps)):
        path[t - 1] = back[t, path[t]]
    return path
