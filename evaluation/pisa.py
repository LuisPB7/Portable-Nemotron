"""Single-threaded top-1000 PISA search latency on prepared sparse queries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from .postings import SCALE, build_postings, term_name


DEPTH = 1000
ENCODING = "block_simdbp"
ALGORITHM = "maxscore"


def _retriever(index_dir, n_docs):
    """Finish an uncompressed PISA index and prepare compression and WAND bounds."""
    from pyterrier_pisa import PisaIndex, _pisathon

    if n_docs < 1 or not (index_dir / "fwd.terms").stat().st_size:
        raise ValueError("PISA needs at least one document and one positive impact")
    # Row numbers are sufficient for timing. Exact evaluation uses the original IDs.
    with (index_dir / "fwd.documents").open("w") as out:
        out.writelines(f"{row}\n" for row in range(n_docs))
    for source, target in (("documents", "doclex"), ("terms", "termlex")):
        _pisathon.build_binlex(str(index_dir / f"fwd.{source}"), str(index_dir / f"fwd.{target}"))
    (index_dir / "pt_meta.json").write_text(json.dumps({
        "type": "sparse_index", "format": "pisa",
        "package_hint": "pyterrier-pisa", "stemmer": "none",
    }))
    index = PisaIndex(str(index_dir), stemmer="none", stops="none",
                      index_encoding=ENCODING, threads=1)
    return index.quantized(toks_scale=1, query_weighted=True, num_results=DEPTH,
                           query_algorithm=ALGORITHM, threads=1)


def _query_frame(queries, row):
    import pandas as pd

    start, stop = queries.indptr[row:row + 2]
    weights = np.rint(queries.data[start:stop].astype(np.float64) * SCALE)
    terms = {term_name(int(column)): int(weight)
             for column, weight in zip(queries.indices[start:stop], weights) if weight > 0}
    if terms:
        return pd.DataFrame([{"qid": str(row), "query_toks": terms}])
    return None


def benchmark(index_dir: Path, queries: csr_matrix, n_docs: int,
              warmup: int = 0, repeats: int = 1) -> tuple[np.ndarray, int]:
    """Return mean milliseconds per query and the number rounded to empty.

    Match SAE-SCALE's single_query_transform timing. Count each prepared query
    once per pass, including zero time for empty queries. Exclude preparation,
    result disposal, warm-up calls and index construction from the timer.
    """
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    if queries.format != "csr":
        raise ValueError("PISA query rows must be CSR")
    if not queries.has_canonical_format:
        queries = queries.copy()
        queries.sum_duplicates()
    retriever = _retriever(index_dir, n_docs)
    n_queries = queries.shape[0]
    for row in range(min(n_queries, warmup)):
        frame = _query_frame(queries, row)
        if frame is not None:
            retriever.transform(frame)

    latencies = np.zeros(n_queries, dtype=np.float64)
    empty = 0
    for repeat in range(repeats):
        for row in range(n_queries):
            frame = _query_frame(queries, row)
            if frame is None:
                if repeat == 0:
                    empty += 1
                continue
            start = perf_counter()
            result = retriever.transform(frame)
            latencies[row] += (perf_counter() - start) * 1000
            del result
    return latencies / repeats, empty


def check_pisa():
    """Smoke-test the native extension and on-disk format before a full run."""
    class TinyEncoder:
        def encode_document(self, texts, as_csr):
            return csr_matrix(texts, dtype=np.float32)

    with TemporaryDirectory() as work:
        path = Path(work)
        # Document 2 matches both terms and wins over the single-term documents.
        query = csr_matrix([[1., 1.]])
        docs = enumerate([[2., 0.], [0., 2.], [3., 2.]])
        build_postings(TinyEncoder(), docs, query, path, workers=1, batch_size=2)
        result = _retriever(path / "pisa", 3).transform(_query_frame(query, 0))
        if result.empty or str(result.sort_values("rank").iloc[0]["docno"]) != "2":
            raise RuntimeError("PISA preflight returned an unexpected ranking")
