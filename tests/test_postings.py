import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from evaluation.exact import exact_topk
from evaluation.postings import build_postings, term_name


class MatrixEncoder:
    def __init__(self, docs):
        self.docs = docs

    def encode_document(self, texts, as_csr):
        assert as_csr
        return self.docs[texts]


class PostingTests(unittest.TestCase):
    def test_striped_index(self):
        # Repeated stripe, high column, empty row, tiny weights and absent query terms.
        rng = np.random.default_rng(42)
        values = rng.integers(0, 5, size=(259, 8)).astype("f") / 8
        values[:, -1] = 0
        values[1] = 0
        values[0, 0] = 0.00001
        cols = np.array([0, 128, 256, 1, 15000001, 16224351, 42, 16])
        matrix = sparse.csr_matrix(values)
        docs = sparse.csr_matrix((matrix.data, cols[matrix.indices], matrix.indptr),
                                 shape=(len(values), 16224352))
        query = sparse.csr_matrix([[1, 2, 0, 0, 0, 0, 0, 1], [0, 0, 0, 2, 1, 1, 0, 0]], dtype="f")
        q = sparse.csr_matrix((query.data, cols[query.indices], query.indptr), shape=(2, docs.shape[1]))
        q.sort_indices()
        for workers in (1, 2):
            with tempfile.TemporaryDirectory() as work:
                folder = Path(work)
                texts = [(str(i), i) for i in range(len(values))]
                pids, spans, stats = build_postings(MatrixEncoder(docs), texts, q, folder, workers, 17)
                self.assertEqual(pids, [p for p, _ in texts])
                self.assertNotIn(42, spans)
                rows = exact_topk(q, folder / "exact.bin", spans, len(values), workers)
                expected = np.argsort(-(query @ values.T), axis=1, kind="stable")[:, :11]
                np.testing.assert_array_equal(rows, expected)

                index = folder / "pisa"
                names = (index / "fwd.terms").read_text().splitlines()
                quant = np.rint(values.astype("d") * 1000).astype(int)
                self.assertEqual(names, sorted(term_name(c) for c in cols[:-1]))
                self.assertEqual(stats["pisa_postings"], np.count_nonzero(quant))
                docs_file = np.fromfile(index / "inv.docs", "<u4")
                freq_file = np.fromfile(index / "inv.freqs", "<u4")
                sizes = np.fromfile(index / "inv.sizes", "<u4")
                np.testing.assert_array_equal(sizes, [len(values), *quant.sum(axis=1)])
                np.testing.assert_array_equal(docs_file[:2], [1, len(values)])
                cursor = 0
                for name in names:
                    col = list(map(term_name, cols)).index(name)
                    ids = np.flatnonzero(quant[:, col])
                    n = len(ids)
                    np.testing.assert_array_equal(docs_file[2+cursor:3+cursor+n], [n, *ids])
                    np.testing.assert_array_equal(freq_file[cursor:cursor+n+1], [n, *quant[ids, col]])
                    cursor += n + 1
                self.assertEqual(cursor, len(freq_file))
                self.assertEqual(cursor + 2, len(docs_file))


if __name__ == "__main__":
    unittest.main()
