import unittest

import numpy as np

from overlap import diversify, tail_overlap


class OverlapTests(unittest.TestCase):
    def test_disjoint_and_duplicate(self):
        rows = np.array([[0, 0, 0, 2], [0, 0, 0, 2], [0, 2, 0, 0], [1, 1, 1, 1]])
        np.testing.assert_allclose(
            tail_overlap(rows), [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
        )
        self.assertEqual(diversify(rows, 2), [0, 2])
        self.assertEqual(diversify(rows, 2, penalty=0), [0, 1])

    def test_ties_and_permutation(self):
        rows = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 1]])
        self.assertEqual(tail_overlap(rows)[0, 1], 0.5)
        np.testing.assert_allclose(tail_overlap(rows), tail_overlap(rows[:, ::-1]))
        self.assertEqual(sorted(diversify(rows, 3)), [0, 1, 2])

    def test_bad_input(self):
        for bad in [np.zeros(3), np.array([[1, np.inf], [0, 0]])]:
            with self.assertRaises(ValueError):
                tail_overlap(bad)
        with self.assertRaises(ValueError):
            diversify(np.ones((3, 4)), 4)
