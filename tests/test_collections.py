import math
import pickle
import tempfile
import unittest
from pathlib import Path

from evaluation.collections import (
    BEIR, FORUMS, MSMARCO, iter_documents, load_queries, resolve_collections,
    score, validate_data,
)


class CollectionsTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def fixture(self, name, split):
        folder = self.root / name
        folder.mkdir(parents=True)
        for key, value in {
            "documents": {"01": "first", "02": "second"},
            "pids": ["02", "01"],
            "titles": {"01": "", "02": "Heading"},
            "queries": {"train": "ignore", "01": "one", "02": " two "},
            f"{split}_qids": ["02", "01"],
            f"qrels_{split}": {"01": {"02": 0}, "02": {"01": 2}},
        }.items():
            with (folder / f"{key}.pkl").open("wb") as target:
                pickle.dump(value, target)

    def test_expansion(self):
        self.assertEqual(len(BEIR), 25)
        self.assertEqual(len(FORUMS), 12)
        self.assertEqual(resolve_collections(), [*BEIR, MSMARCO])
        self.assertEqual(resolve_collections(["beir", "fiqa"]), list(BEIR))
        self.assertEqual(resolve_collections(["cqadupstack", "cqadupstack/tex"]), list(FORUMS))
        self.assertEqual(resolve_collections(["msmarco", "beir/msmarco", MSMARCO]), [MSMARCO])
        with self.assertRaises(ValueError):
            resolve_collections(["../other"])

    def test_beir(self):
        name = "beir/fiqa"
        self.fixture(name, "test")
        validate_data(self.root, [name])
        self.assertEqual(list(iter_documents(self.root, name)), [("02", "Heading second"), ("01", "first")])
        ids, texts, qrels = load_queries(self.root, name)
        self.assertEqual(ids, ["02", "01"])
        self.assertEqual(texts, ["two", "one"])
        self.assertEqual(qrels, {"01": {"02": 0}, "02": {"01": 2}})
        with self.assertRaisesRegex(FileNotFoundError, "qrels_dev_small"):
            validate_data(self.root, [name, MSMARCO])

    def test_msmarco_passages_and_query_selection(self):
        self.fixture(MSMARCO, "dev_small")
        validate_data(self.root, [MSMARCO])
        self.assertEqual(list(iter_documents(self.root, MSMARCO)), [("02", "second"), ("01", "first")])
        self.assertEqual(load_queries(self.root, MSMARCO)[0], ["02", "01"])

    def test_msmarco_mirror(self):
        self.fixture("beir/msmarco", "test")
        validate_data(self.root, [MSMARCO])
        self.assertEqual(load_queries(self.root, MSMARCO)[0], ["02", "01"])

    def test_linear_gain_and_duplicate_filter(self):
        result = score("beir/fiqa", "q", ["q", "a", "a", "b"], {"a": 1, "b": 3})
        expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
        self.assertAlmostEqual(result["ndcg_10"], expected)
        self.assertEqual(result["mrr_10"], 1.0)

    def test_identical_ids_and_cutoffs(self):
        ranking = [str(i) for i in range(11)]
        self.assertEqual(score(MSMARCO, "0", ranking, {"0": 1})["mrr_10"], 1.0)
        self.assertEqual(score(MSMARCO, "0", ranking, {"10": 1})["mrr_10"], 0.0)
        result = score("beir/fiqa", "0", ranking, {"10": 1})
        self.assertEqual(result["mrr_10"], 0.1)
        self.assertAlmostEqual(result["ndcg_10"], 1 / math.log2(11))
        zeros = {"mrr_10": 0.0, "ndcg_10": 0.0}
        self.assertEqual(score(MSMARCO, "0", [], {"2": 1}), zeros)
        self.assertEqual(score(MSMARCO, "0", ranking, {"2": 0}), zeros)


if __name__ == "__main__":
    unittest.main()
