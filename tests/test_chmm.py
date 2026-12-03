import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from src.chmm import ContextHMM, fit_context_model, load_context_model, posterior, save_context_model
    from src.hmm import bio_transition_mask, normalize_counts
    from src.inference import viterbi


@unittest.skipUnless(torch is not None, "PyTorch is required for the conditional models")
class ConditionalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_posteriors_match_all_paths_for_dynamic_transitions_and_padding(self):
        rng = np.random.default_rng(21)
        transitions = normalize_counts(rng.uniform(0.1, 1.0, (2, 3, 2, 2)))
        emissions = rng.uniform(0.1, 1.0, (2, 3, 2))
        lengths = [3, 1]
        trans = torch.tensor(np.log(transitions), requires_grad=True)
        obs = torch.tensor(np.log(emissions), requires_grad=True)
        log_z, gamma, xi = posterior(trans, obs, torch.tensor(lengths))
        self.assertFalse(gamma.requires_grad)
        self.assertFalse(xi.requires_grad)
        for b, length in enumerate(lengths):
            paths = list(itertools.product(range(2), repeat=length))
            weights = np.array([
                np.prod([transitions[b, t, prev, cur] * emissions[b, t, cur]
                         for t, (prev, cur) in enumerate(zip((0, *path), path))])
                for path in paths])
            self.assertAlmostEqual(log_z[b].exp().item(), weights.sum())
            np.testing.assert_array_equal(viterbi(obs[b, :length].detach().numpy(),
                                                 trans[b, :length].detach().numpy()), paths[weights.argmax()])
            expected_gamma = np.zeros((3, 2))
            expected_xi = np.zeros((3, 2, 2))
            for path, prob in zip(paths, weights / weights.sum()):
                for t, (prev, cur) in enumerate(zip((0, *path), path)):
                    expected_gamma[t, cur] += prob
                    expected_xi[t, prev, cur] += prob
            np.testing.assert_allclose(gamma[b].numpy(), expected_gamma)
            np.testing.assert_allclose(xi[b].numpy(), expected_xi)

    def test_context_ablation_training_and_checkpoint(self):
        labels = ["O", "B-Chemical", "I-Chemical"]
        sources = ["dictionary", "suffix"]
        rows = [{"tokens": ["A", "B"], "weak_spans": [[[0, 1, "Chemical"]], []], "id": "train:0"},
                {"tokens": ["C"], "weak_spans": [[], [[0, 1, "Chemical"]]], "id": "train:1"}]
        values = {"train:0": np.array([[1.0, 0], [0, 1.0]]), "train:1": np.array([[0.4, -0.4]])}
        initial = SimpleNamespace(transition=normalize_counts(bio_transition_mask(labels).astype(float)),
                                  emission=normalize_counts(np.tile(1 + np.eye(3), (2, 1, 1))))
        embedding_for = lambda row: values[row["id"]]
        embeddings = torch.tensor(values["train:0"][None], dtype=torch.float32)
        initial_transitions = []
        for mode in ("B", "C"):
            torch.manual_seed(42)
            untrained = ContextHMM(labels, sources, 2, mode)
            untrained.initialize(torch.tensor(initial.transition), torch.tensor(initial.emission))
            initial_transitions.append(untrained.log_distributions(embeddings)[0])
            model, history = fit_context_model(rows, embedding_for, labels, sources, mode,
                                               epochs=2, seed=42, batch_size=2, lr=0.01, device="cpu",
                                               pretrain_epochs=1, initial_hmm=initial)
            trans, emiss = model.log_distributions(embeddings)
            self.assertFalse(torch.equal(trans[0, 0], trans[0, 1]))
            self.assertEqual(torch.equal(emiss[0, 0], emiss[0, 1]), mode == "B")
            if mode == "B":
                self.assertFalse(torch.equal(model.shared_emission, untrained.shared_emission))
            torch.testing.assert_close(trans.exp().sum(-1), torch.ones_like(trans[..., 0]))
            torch.testing.assert_close(emiss.exp().sum(-1), torch.ones_like(emiss[..., 0]))
            self.assertTrue(np.isfinite(history[-1]["negative_q_per_token"]))
            with TemporaryDirectory() as folder:
                path = Path(folder) / f"{mode}.pt"
                save_context_model(model, path, {"corpus": "toy"})
                loaded = load_context_model(path, {"corpus": "toy"}, "cpu")
                self.assertEqual(model.predict(rows[0], values["train:0"]),
                                 loaded.predict(rows[0], values["train:0"]))
                with self.assertRaises(ValueError):
                    load_context_model(path, {"corpus": "other"}, "cpu")
        torch.testing.assert_close(*initial_transitions)
