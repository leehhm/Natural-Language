"""Models B and C with a shared generalized EM trainer for weak BIO labels."""

from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from src.data_adapter import weak_label_ids
from src.hmm import bio_transition_mask
from src.inference import bio_path_to_spans, viterbi


class ContextHMM(nn.Module):
    def __init__(self, labels, sources, embedding_dim, mode):
        super().__init__()
        if mode not in ("B", "C") or not labels or labels[0] != "O" or not sources or embedding_dim < 1:
            raise ValueError("expected mode B/C, a BIO label list starting with O, and nonempty sources/embeddings")
        self.labels = list(labels)
        self.sources = list(sources)
        self.embedding_dim = embedding_dim
        self.mode = mode
        self.label_to_id = {label: idx for idx, label in enumerate(labels)}
        states = len(labels)
        self.emission_shape = (len(sources), states, states)
        self.register_buffer("allowed", torch.as_tensor(bio_transition_mask(labels)))
        self.transition_head = nn.Linear(embedding_dim, states * states)
        if mode == "B":
            self.shared_emission = nn.Parameter(torch.zeros(self.emission_shape))
        else:
            self.emission_head = nn.Linear(embedding_dim, len(sources) * states * states)

    @torch.no_grad()
    def initialize(self, transition, emission):
        """Set logit biases to weak-only probabilities and start close to the shared target."""
        self.transition_head.bias.copy_(transition.clamp_min(1e-30).log().flatten())
        self.transition_head.weight.mul_(0.01)
        if self.mode == "B":
            self.shared_emission.copy_(emission.log())
        else:
            self.emission_head.bias.copy_(emission.log().flatten())
            self.emission_head.weight.mul_(0.01)

    def log_distributions(self, embeddings):
        """Return per-token transition and per-source emission log probabilities."""
        batch, steps, _ = embeddings.shape
        states = len(self.labels)
        logits = self.transition_head(embeddings).reshape(batch, steps, states, states)
        transition = logits.masked_fill(~self.allowed, -torch.inf).log_softmax(-1)
        if self.mode == "B":
            emission = self.shared_emission.log_softmax(-1).expand(batch, steps, *self.emission_shape)
        else:
            logits = self.emission_head(embeddings).reshape(batch, steps, *self.emission_shape)
            emission = logits.log_softmax(-1)
        return transition, emission

    def forward(self, embeddings, observations):
        transition, emission = self.log_distributions(embeddings)
        # Select one observed BIO tag for each source and candidate hidden state.
        indices = observations[..., None, None].expand(*observations.shape, len(self.labels), 1)
        evidence = emission.gather(-1, indices).squeeze(-1).sum(dim=2)
        return transition, evidence

    @torch.no_grad()
    def predict(self, document, embeddings):
        device = self.transition_head.weight.device
        batch_embeddings, observations, _ = _batch(self, [document], lambda _: embeddings, device)
        transition, evidence = self(batch_embeddings, observations)
        path = viterbi(evidence[0].cpu().numpy(), transition[0].cpu().numpy())
        return bio_path_to_spans(path, self.labels)


@torch.no_grad()
def posterior(log_transition, evidence, lengths):
    """Scaled forward-backward with a virtual O start, using arrival-token transitions."""
    batch, steps, states = evidence.shape
    valid = torch.arange(steps, device=lengths.device)[None, :] < lengths[:, None]
    alpha = torch.empty_like(evidence)
    scale = evidence.new_empty(batch, steps)
    current = log_transition[:, 0, 0] + evidence[:, 0]
    scale[:, 0] = torch.logsumexp(current, dim=-1)
    alpha[:, 0] = current - scale[:, 0, None]
    for t in range(1, steps):
        current = torch.logsumexp(alpha[:, t - 1, :, None] + log_transition[:, t], dim=1) + evidence[:, t]
        scale[:, t] = torch.logsumexp(current, dim=-1)
        alpha[:, t] = current - scale[:, t, None]

    beta = torch.zeros_like(alpha)
    for t in reversed(range(steps - 1)):
        future = evidence[:, t + 1] + beta[:, t + 1]
        backward = torch.logsumexp(log_transition[:, t + 1] + future[:, None, :], dim=-1)
        beta[:, t] = torch.where(valid[:, t + 1, None], backward - scale[:, t + 1, None], 0.0)
    gamma = (alpha + beta).softmax(-1) * valid[:, :, None]

    xi = evidence.new_zeros(batch, steps, states, states)
    xi[:, 0, 0] = gamma[:, 0]
    pairs = alpha[:, :-1, :, None] + log_transition[:, 1:] + (evidence[:, 1:] + beta[:, 1:])[:, :, None, :]
    xi[:, 1:] = pairs.flatten(2).softmax(-1).reshape_as(xi[:, 1:]) * valid[:, 1:, None, None]
    return (scale * valid).sum(dim=1), gamma, xi


def _batch(model, rows, embedding_for, device):
    embeddings = []
    observations = []
    lengths = []
    for row in rows:
        length = len(row["tokens"])
        values = np.asarray(embedding_for(row))
        if length < 1 or values.shape != (length, model.embedding_dim) or not np.isfinite(values).all():
            raise ValueError(f"invalid or unaligned embeddings for {row.get('id')}")
        if len(row["weak_spans"]) != len(model.sources):
            raise ValueError(f"unexpected weak source count for {row.get('id')}")
        embeddings.append(torch.tensor(values, dtype=torch.float32))
        observations.append(torch.tensor(weak_label_ids(row, model.label_to_id), dtype=torch.long))
        lengths.append(length)
    return (pad_sequence(embeddings, batch_first=True).to(device),
            pad_sequence(observations, batch_first=True).to(device),
            torch.tensor(lengths, dtype=torch.long, device=device))


def fit_context_model(rows, embedding_for, labels, sources, mode, *, epochs, seed, batch_size,
                      lr, device, pretrain_epochs, initial_hmm):
    rows = list(rows)
    if not rows or epochs < 1 or batch_size < 1 or pretrain_epochs < 0 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("invalid training data or hyperparameters")
    sample = np.asarray(embedding_for(rows[0]))
    if sample.ndim != 2:
        raise ValueError("expected one vector per original token")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ContextHMM(labels, sources, sample.shape[1], mode).to(device)
    transition = torch.as_tensor(initial_hmm.transition, dtype=torch.float32, device=device)
    emission = torch.as_tensor(initial_hmm.emission, dtype=torch.float32, device=device)
    if transition.shape != model.allowed.shape or tuple(emission.shape) != model.emission_shape:
        raise ValueError("weak-label initializer shape mismatch")
    if (not torch.equal(transition > 0, model.allowed) or not torch.all(emission > 0)
            or not torch.allclose(transition.sum(-1), torch.ones_like(transition[..., 0]))
            or not torch.allclose(emission.sum(-1), torch.ones_like(emission[..., 0]))):
        raise ValueError("weak-label initializer probabilities must be normalized with valid BIO transitions")
    model.initialize(transition, emission)
    # The first training document is a fixed probe for comparing both initializations.
    with torch.no_grad():
        probe, _, _ = _batch(model, rows[:1], embedding_for, device)
        initial_trans, initial_emiss = model.log_distributions(probe)
        history = [{"stage": "initialization", "epoch": 0, "document": rows[0].get("id"),
                    "transition_probability_mse": float((initial_trans.exp() - transition).square().mean()),
                    "emission_probability_mse": float((initial_emiss.exp() - emission).square().mean())}]

    for stage, epoch_count in (("pretrain", pretrain_epochs), ("em", epochs)):
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for epoch in range(epoch_count):
            order = rng.permutation(len(rows))
            total_loss = total_nll = 0.0
            tokens = 0
            for offset in range(0, len(order), batch_size):
                batch = [rows[index] for index in order[offset:offset + batch_size]]
                embeddings, obs, lengths = _batch(model, batch, embedding_for, device)
                token_count = sum(len(row["tokens"]) for row in batch)
                optimizer.zero_grad(set_to_none=True)
                if stage == "pretrain":
                    log_trans, log_emiss = model.log_distributions(embeddings)
                    mask = torch.arange(embeddings.shape[1], device=device)[None, :] < lengths[:, None]
                    trans_error = (log_trans.exp() - transition).square().mean(dim=(-2, -1))
                    emiss_error = (log_emiss.exp() - emission).square().mean(dim=(-3, -2, -1))
                    loss = ((trans_error + emiss_error) * mask).sum() / token_count
                else:
                    log_trans, evidence = model(embeddings, obs)
                    log_z, gamma, xi = posterior(log_trans, evidence, lengths)
                    # Mask impossible BIO moves before multiplication to avoid 0 * -inf.
                    transition_term = xi * log_trans.masked_fill(~model.allowed, 0.0)
                    loss = -(transition_term.sum() + (gamma * evidence).sum()) / token_count
                    total_nll -= float(log_z.sum())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite loss during {stage}, epoch {epoch + 1}")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * token_count
                tokens += token_count
            record = {"stage": stage, "epoch": epoch + 1}
            if stage == "pretrain":
                record["probability_mse"] = total_loss / tokens
            else:
                record["negative_q_per_token"] = total_loss / tokens
                record["weak_observation_nll_per_token"] = total_nll / tokens
            history.append(record)
            print(f"{mode} {stage} {epoch + 1}/{epoch_count}  loss={total_loss / tokens:.6f}",
                  file=sys.stderr, flush=True)
    return model.eval(), history


def save_context_model(model, path, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"version": 1, "mode": model.mode, "labels": model.labels,
                  "sources": model.sources, "embedding_dim": model.embedding_dim,
                  "metadata": metadata, "state_dict": model.state_dict()}
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_context_model(path, expected_metadata, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != 1 or any(
            checkpoint["metadata"].get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("checkpoint metadata differs from this experiment")
    model = ContextHMM(checkpoint["labels"], checkpoint["sources"], checkpoint["embedding_dim"], checkpoint["mode"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
