"""Small end-to-end checks with the real compact encoder and a synthetic teacher."""
import json
import pickle
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse

import evaluate
from evaluation.collections import BEIR, FORUMS, MSMARCO, load_queries, iter_documents
from evaluation.report import summarize


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_teacher_paths(self):
        nemotron = evaluate.parse_args([])
        denseon = evaluate.parse_args(["--teacher", "DenseOn"])
        self.assertEqual((nemotron.teacher, nemotron.lookup, nemotron.output),
                         ("Nemotron", Path("runs/nemotron.npz"), Path("runs/portable")))
        self.assertEqual((denseon.lookup, denseon.output),
                         (Path("runs/denseon.npz"), Path("runs/portable-denseon")))
        for flag, path in [("--lookup", nemotron.lookup), ("--output", nemotron.output)]:
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                evaluate.parse_args(["--teacher", "DenseOn", flag, str(path)])

    def test_denseon_compilation_and_cache_identity(self):
        from static_sparse import TEACHERS

        lookup = self.root / "table.npz"
        with patch("static_sparse.StaticSparseEncoder") as encoder:
            encoder.return_value.save_static.side_effect = lambda path: path.write_bytes(b"table")
            encoder.load_static.return_value[0].variant = "compact"
            for _ in range(2):
                evaluate.prepare(lookup, "cuda", "DenseOn")
            encoder.assert_called_once_with("lightonai/DenseOn", revision=TEACHERS["DenseOn"][1],
                                            device="cuda", variant="compact")
            with self.assertRaisesRegex(ValueError, "teacher"):
                evaluate.prepare(lookup, "cuda", "Nemotron")
        lookup.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "hash"):
            evaluate.check_lookup(lookup, "DenseOn")

    def test_protect_custom_output(self):
        evaluate.mark_output(self.root, "DenseOn")
        evaluate.mark_output(self.root, "DenseOn")
        with self.assertRaisesRegex(SystemExit, "another teacher"):
            evaluate.mark_output(self.root, "Nemotron")
        legacy = self.root / "legacy"
        legacy.mkdir()
        (legacy / "summary.json").write_text("{}")
        with self.assertRaisesRegex(SystemExit, "legacy"):
            evaluate.mark_output(legacy, "DenseOn")
        evaluate.mark_output(legacy, "Nemotron")

    def test_sae_scale_aggregation(self):
        records = {name: {"ndcg_10": .5, "latency_mean_ms": 2} for name in BEIR}
        for i, name in enumerate(FORUMS):
            out = self.root / name
            out.mkdir(parents=True)
            samples = [12.] * 3 if i == 0 else [1.]
            (out / "queries.jsonl").write_text("".join(
                json.dumps({"latency_ms": ms}) + "\n" for ms in samples))
            records[name]["ndcg_10"] = 1 if i == 0 else 0
        records[MSMARCO] = {"ndcg_10": 1., "latency_mean_ms": 3.,
                            "latency_p95_ms": 4., "mrr_10": .25}
        summary = summarize(records, self.root)
        forum = summary["benchmarks"]["beir/cqadupstack"]
        self.assertAlmostEqual(forum["ndcg_10"], 1/12)
        self.assertAlmostEqual(forum["latency_mean_ms"], 47/14)
        self.assertAlmostEqual(summary["beir_14"]["ndcg_10"], (6.5+1/12)/14)
        self.assertAlmostEqual(summary["beir_15"]["latency_mean_ms"], (26+47/14+3)/15)
        self.assertEqual(summary[MSMARCO]["mrr_10"], .25)
        del records[FORUMS[0]]
        self.assertNotIn("beir_14", summarize(records, self.root))

    def test_compact_encoder_rankings_and_resume(self):
        from static_sparse import StaticSparseEncoder
        from evaluation.postings import canonical

        rng = np.random.default_rng(42)
        words = "car cars road cat cats air mat animal insurance green state new the is".split()
        model = StaticSparseEncoder(lambda batch: rng.normal(size=(len(batch), 32)),
                                    words=words, device="cpu")
        lookup = self.root / "example.npz"
        model.save_static(lookup)
        args = Namespace(teacher="Nemotron", data_root=self.root, output=self.root / "out", scratch=self.root,
                         force=False, workers=1, batch_size=3, warmup=0, repeats=1)
        name = "beir/scifact"
        data = self.root / name
        data.mkdir(parents=True)
        docs = {str(i): s for i, s in enumerate([
            "Car insurance", "insurance for cars", "cats", "green", "road",
            "the", "air insurance", "cat on a mat", "many green cars", "solar energy",
            "Road insurance", "car insurance premiums", "insurance on a new car",
            "Air and cars in New York State", "animal shelters"])}
        queries = {"0": "car insurance", "q": "what are cats?", "none": "", "s": "Solar energy"}
        for k, obj in dict(documents=docs, pids=list(docs), queries=queries, test_qids=list(queries),
                           qrels_test={qid: {"1": 1, "12": 2} for qid in queries}).items():
            (data / f"{k}.pkl").write_bytes(pickle.dumps(obj))

        qids, texts, _ = load_queries(self.root, name)
        pids, passages = zip(*iter_documents(self.root, name))
        q = canonical(model.encode_query(texts, as_csr=True))
        d = canonical(model.encode_document(passages, as_csr=True))
        # Compare against exhaustive dot products on just the active columns.
        active = np.union1d(q.indices, d.indices)
        dense = lambda x: sparse.csr_matrix((x.data, np.searchsorted(active, x.indices), x.indptr),
                                            shape=(x.shape[0], len(active))).toarray()
        scores = dense(q) @ dense(d).T

        # PISA is Linux-only. Its transform boundary and binary files are
        # tested separately. Here only the external timing samples are fixed.
        with patch.object(evaluate, "signature", return_value={"example": True}), \
                patch.object(evaluate, "isolated_call", side_effect=[
                    None, (np.array([2., 3., 0., 1.]), 1), None]) as invoke:
            evaluate.run(args, [name], lookup)
            evaluate.run(args, [name], lookup)
            self.assertEqual(invoke.call_count, 3)
        path = args.output / name / "queries.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual([r["qid"] for r in rows], qids)
        for i, row in enumerate(rows):
            expected = [pids[j] for j in np.argsort(-scores[i], kind="stable")
                        if scores[i, j] > 0 and pids[j] != row["qid"]][:10]
            self.assertEqual(row["top10"], expected)
        self.assertEqual(rows[2]["top10"], [])
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual(summary["teacher"], "Nemotron")
        self.assertEqual(summary["collections"][name]["latency_mean_ms"], 1.5)
        self.assertNotIn("beir_14", summary)


if __name__ == "__main__":
    unittest.main()
