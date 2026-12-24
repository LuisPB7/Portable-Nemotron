import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np
from scipy.sparse import csr_matrix

from evaluation import pisa
from evaluation.postings import term_name


class PisaTest(unittest.TestCase):
    def test_one_thread_one_query_timing(self):
        queries = csr_matrix([[0.5, 0.0004], [0, 0.0005], [0.003, 0.0015]])
        native = Mock()
        retriever = native.PisaIndex.return_value.quantized.return_value
        clock = 0.0
        frames = []
        make_frame = pisa._query_frame
        durations = iter([80, 2, 5, 4, 7])

        def prepare(*args):
            nonlocal clock
            clock += 1.0  # one second of untimed preparation
            return make_frame(*args)

        def search(frame):
            nonlocal clock
            frames.append(frame.to_dict("records"))
            clock += next(durations) / 1000

        retriever.transform.side_effect = search
        with tempfile.TemporaryDirectory() as work, patch.dict("sys.modules", {"pyterrier_pisa": native}), \
                patch.object(pisa, "perf_counter", side_effect=lambda: clock), \
                patch.object(pisa, "_query_frame", side_effect=prepare):
            path = Path(work)
            (path / "fwd.terms").write_text(f"{term_name(0)}\n{term_name(1)}\n")
            timings, empty = pisa.benchmark(path, queries, 3, warmup=2, repeats=2)
            self.assertEqual((path / "fwd.documents").read_text(), "0\n1\n2\n")
            self.assertEqual(json.loads((path / "pt_meta.json").read_text())["stemmer"], "none")
            native._pisathon.build_binlex.assert_has_calls([
                call(str(path / "fwd.documents"), str(path / "fwd.doclex")),
                call(str(path / "fwd.terms"), str(path / "fwd.termlex")),
            ])
            native.PisaIndex.assert_called_once_with(
                work, stemmer="none", stops="none", index_encoding="block_simdbp", threads=1)
            native.PisaIndex.return_value.quantized.assert_called_once_with(
                toks_scale=1, query_weighted=True, num_results=1000, query_algorithm="maxscore", threads=1)
        first = [{"qid": "0", "query_toks": {term_name(0): 500}}]
        last = [{"qid": "2", "query_toks": {term_name(0): 3, term_name(1): 2}}]
        self.assertEqual(frames, [first, first, last, first, last])
        self.assertEqual(empty, 1)
        np.testing.assert_allclose(timings, [3, 0, 6])

    def test_invalid_timing_settings(self):
        for kwargs in ({"repeats": 0}, {"warmup": -1}):
            with self.assertRaises(ValueError):
                pisa.benchmark(Path("."), csr_matrix([[1]]), 3, **kwargs)

    @unittest.skipUnless(importlib.util.find_spec("pyterrier_pisa"), "Linux pyterrier-pisa required")
    def test_native_index_and_search(self):
        pisa.check_pisa()


if __name__ == "__main__":
    unittest.main()
