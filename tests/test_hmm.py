import itertools
import unittest

import numpy as np

from src.inference import forward_backward, viterbi


class InferenceTests(unittest.TestCase):
    def test_against_exhaustive_paths_with_padding(self):
        transition = np.array([[0.8, 0.2], [0.3, 0.7]])
        evidence = np.array([[[0.3, 0.7], [0.1, 0.9], [0.8, 0.2]],
                             [[0.2, 0.8], [0.99, 0.01], [0.01, 0.99]]])
        lengths = np.array([3, 1])
        likelihood, gamma, counts = forward_backward(np.log(evidence), np.log(transition), lengths)
        expected_counts = np.zeros_like(transition)

        for index, length in enumerate(lengths):
            paths = list(itertools.product(range(len(transition)), repeat=length))
            weights = np.array([np.prod([transition[prev, cur] * evidence[index, t, cur]
                                         for t, (prev, cur) in enumerate(zip((0, *path), path))])
                                for path in paths])
            self.assertAlmostEqual(np.exp(likelihood[index]), weights.sum())
            np.testing.assert_array_equal(viterbi(np.log(evidence[index, :length]), np.log(transition)),
                                          paths[weights.argmax()])
            posterior = np.zeros_like(gamma[index])
            for path, weight in zip(paths, weights / weights.sum()):
                for t, (prev, cur) in enumerate(zip((0, *path), path)):
                    posterior[t, cur] += weight
                    expected_counts[prev, cur] += weight
            np.testing.assert_allclose(gamma[index], posterior)
        np.testing.assert_allclose(counts, expected_counts)
