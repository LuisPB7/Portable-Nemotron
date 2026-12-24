import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from evaluation.exact import POSTING_DTYPE, exact_topk


class ExactTest(unittest.TestCase):
    def rank(self, queries, docs, workers=1, k=11):
        q = sparse.csr_matrix(queries, dtype=np.float32)
        d = sparse.csc_matrix(docs, dtype=np.float32)
        q.sort_indices()
        d.sort_indices()
        spans = {}
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "postings"
            offset = 0
            with path.open("wb") as target:
                for term in np.unique(q.indices):
                    lo, hi = d.indptr[term:term + 2]
                    if lo == hi:
                        continue
                    part = np.empty(hi - lo, dtype=POSTING_DTYPE)
                    part["doc"], part["weight"] = d.indices[lo:hi], d.data[lo:hi]
                    part.tofile(target)
                    spans[int(term)] = (offset, offset + len(part))
                    offset += len(part)
            return exact_topk(q, path, spans, d.shape[0], workers, k)

    def test_exact_parity(self):
        rng = np.random.default_rng(42)
        docs = rng.integers(0, 4, size=(5001, 16)).astype(np.float32)
        queries = rng.integers(0, 4, size=(31, 16)).astype(np.float32)
        queries[0] = 0
        scores = queries @ docs.T
        expected = np.argsort(-scores, axis=1, kind="stable")[:, :11]
        expected[np.take_along_axis(scores, expected, axis=1) <= 0] = -1
        for workers in (1, 2):
            np.testing.assert_array_equal(self.rank(queries, docs, workers), expected)

    def test_tied_cutoff_and_long_posting(self):
        docs = np.ones((300001, 1), dtype=np.float32)
        docs[299999] = 1.00001
        docs[270000] = 1.00002
        np.testing.assert_array_equal(self.rank([[1]], docs, k=4), [[270000, 299999, 0, 1]])

    def test_missing_and_empty(self):
        queries = [[0, 1], [1, 0], [0, 0]]
        docs = [[1, 0], [0, 0]]
        np.testing.assert_array_equal(self.rank(queries, docs), [[-1, -1], [0, -1], [-1, -1]])
        np.testing.assert_array_equal(self.rank([[0, 1]], docs), [[-1, -1]])
        self.assertEqual(self.rank(queries, np.empty((0, 2))).shape, (3, 0))

    def test_small_positive_impact_is_retained(self):
        np.testing.assert_array_equal(self.rank([[1]], [[0], [1e-6], [1e-5]]), [[2, 1, -1]])


if __name__ == "__main__":
    unittest.main()
