"""Plot transition and emission probabilities from the fitted models and cached test embeddings."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _figure(width, height):
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _heatmap(axis, matrix, labels, title):
    image = axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
    axis.set_xticks(range(len(labels)), labels=labels, rotation=35, ha="right")
    axis.set_yticks(range(len(labels)), labels=labels)
    axis.set(xlabel="Current tag", ylabel="Previous tag", title=title)
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                  color="black" if value > 0.48 else "white", fontsize=8)
    return image


def _plot_transitions(path, panels, labels, title):
    figure = _figure(4.6 * len(panels[0]) + .8, 4.3 * len(panels) + .7)
    axes = figure.subplots(len(panels), len(panels[0]), squeeze=False)
    for i, row in enumerate(panels):
        for j, (name, matrix) in enumerate(row):
            image = _heatmap(axes[i, j], matrix, labels, name)
    figure.colorbar(image, ax=axes.ravel().tolist(), shrink=.78, label="Transition probability")
    figure.suptitle(title, fontsize=16)
    figure.savefig(path, dpi=150)


def _plot_emissions(path, values, labels, sources):
    # Each group of columns is one hidden state. Within a group each cell is a
    # source's P(observed BIO label | hidden state) averaged across test tokens.
    states = len(labels)
    figure = _figure(max(9, 2.9 * states + 3), max(5, .28 * len(sources) + 3))
    axis = figure.subplots()
    image = axis.imshow(values.reshape(len(sources), states ** 2), vmin=0, vmax=1, cmap="viridis",
                        interpolation="nearest", aspect="auto")
    axis.set_xticks(range(states ** 2), labels=labels * states, rotation=65, ha="right", fontsize=8)
    axis.set_yticks(range(len(sources)), labels=sources, fontsize=8)
    for boundary in range(states, states ** 2, states):
        axis.axvline(boundary - .5, color="white", lw=1.4)
    hidden = axis.secondary_xaxis("top")
    hidden.set_xticks(np.arange(states) * states + (states - 1) / 2, labels=labels)
    hidden.set_xlabel("Hidden BIO tag")
    axis.set(xlabel="Observed tag emitted by the source", ylabel="Weak label source")
    figure.colorbar(image, ax=axis, shrink=.75, label="Mean emission probability")
    figure.suptitle("Model C emission probabilities averaged over test tokens", fontsize=16)
    figure.savefig(path, dpi=150)


def _plot_scores(path, valid_scores, test_scores):
    figure = _figure(11, 4.8)
    axes = figure.subplots(1, 2, sharey=True)
    groups = ("all", "iv_entity", "oov_entity")
    positions = np.arange(len(groups))
    for axis, (name, scores) in zip(axes, (("Validation", valid_scores), ("Test", test_scores))):
        for offset, (model, color) in enumerate((("A", "#4b6790"), ("B", "#207769"), ("C", "#b75528"))):
            values = [100 * scores[model][group]["f1"] for group in groups]
            bars = axis.bar(positions + .27 * (offset - 1), values, width=.25, label=model, color=color)
            axis.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        axis.set_xticks(positions, ["All entities", "IV entities", "OOV entities"])
        axis.set(title=name, ylim=(0, 106))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dddddd", lw=.7)
    axes[0].set_ylabel("Exact-match entity micro-F1 (%)")
    axes[1].legend(title="Model", loc="lower right", ncols=3, fontsize=8)
    figure.suptitle("Entity recognition by vocabulary coverage", fontsize=16)
    figure.savefig(path, dpi=150)


def generate_figures(output_dir, rows, lookup, models, labels, sources, valid_scores, test_scores, cases):
    """Write four PNGs. Each unpadded test token contributes equally to a mean matrix."""
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels, sources = list(labels), list(sources)
    rows = list(rows)
    if not rows:
        raise ValueError("probability figures require test documents")
    positions = list(dict.fromkeys((case["document_id"], case["first_tag_mismatch"]) for case in cases))[:2]
    if not positions:
        positions = [(rows[0]["id"], 0)]
    transitions = {mode: np.zeros((len(labels), len(labels))) for mode in ("B", "C")}
    emission = np.zeros((len(sources), len(labels), len(labels)))
    examples = {}
    token_count = 0
    with torch.inference_mode():
        for row in rows:
            tokens = row["tokens"]
            token_count += len(tokens)
            positions_here = [pos for doc_id, pos in positions if doc_id == row["id"]]
            vectors = lookup(row)
            if vectors.shape[0] != len(tokens):
                raise ValueError(f"unaligned embeddings for {row['id']}")
            for mode in ("B", "C"):
                model = models[mode]
                values = torch.tensor(vectors, device=model.transition_head.weight.device,
                                      dtype=model.transition_head.weight.dtype).unsqueeze(0)
                log_trans, log_emission = model.log_distributions(values)
                probabilities = log_trans[0].exp()
                transitions[mode] += probabilities.sum(dim=0).cpu().numpy()
                if mode == "C":
                    emission += log_emission[0].exp().sum(dim=0).cpu().numpy()
                for pos in positions_here:
                    key = (row["id"], pos)
                    example = examples.setdefault(key, {"token": tokens[pos]})
                    example[mode] = probabilities[pos].cpu().numpy()
    if token_count == 0 or set(examples) != set(positions):
        raise ValueError("test tokens or requested example positions are missing")

    paths = [output_dir / name for name in ("transition_means.png", "transition_examples.png",
                                             "emissions_C_by_source.png", "entity_f1.png")]
    panels = [[("A · Fixed transition", models["A"].transition),
               ("B · Mean over test tokens", transitions["B"] / token_count),
               ("C · Mean over test tokens", transitions["C"] / token_count)]]
    _plot_transitions(paths[0], panels, labels, "BIO transition probabilities")
    panels = []
    for key in positions:
        example = examples[key]
        caption = f"{key[0]} [{key[1]}]  {example['token'][:35]}"
        panels.append([(f"{mode} · {caption}", example[mode]) for mode in ("B", "C")])
    _plot_transitions(paths[1], panels, labels, "Token-specific BIO transition probabilities")
    _plot_emissions(paths[2], emission / token_count, labels, sources)
    _plot_scores(paths[3], valid_scores, test_scores)
    return {"files": [path.name for path in paths], "documents": len(rows), "tokens": token_count,
            "mean_weighting": "equal weight per unpadded original test token",
            "examples": [{"document_id": doc_id, "token_index": pos, "token": examples[(doc_id, pos)]["token"]}
                         for doc_id, pos in positions]}
