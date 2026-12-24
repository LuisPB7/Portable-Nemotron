"""Full-precision dot products over the unrounded, query-reachable postings."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np


POSTING_DTYPE = np.dtype([("doc", "<u4"), ("weight", "<f4")])
_BLOCK = 256
_CHUNK = 1 << 18


def _top_rows(scores, k):
    """Select positive hits by descending score, breaking ties by document row."""
    # A block outside the best k maxima cannot contribute a hit: at least k
    # documents already beat its maximum, using earlier blocks to break ties.
    # This avoids a corpus-sized temporary array for argsort or argpartition.
    blocks = scores.reshape(-1, _BLOCK)
    peaks = blocks.max(axis=1)
    if len(peaks) > k:
        cutoff = np.partition(peaks, -k)[-k]
        above = np.flatnonzero(peaks > cutoff)
        tied = np.flatnonzero(peaks == cutoff)[:k - len(above)]
        chosen = np.concatenate((above, tied))
    else:
        chosen = np.arange(len(peaks))
    block, offset = np.nonzero(blocks[chosen] > 0)
    docs = chosen[block] * _BLOCK + offset
    return docs[np.lexsort((docs, -scores[docs]))[:k]]


class _Searcher:
    def __init__(self, queries, postings, spans, n_docs, k):
        self.queries = queries
        self.postings = postings
        self.spans = spans
        self.k = k
        # The last block is zero-padded. Zero scores never count as matches.
        self.scores = np.empty(((n_docs + _BLOCK - 1) // _BLOCK) * _BLOCK, np.float32)

    def __call__(self, row):
        result = np.full(self.k, -1, dtype=np.int64)
        start, stop = self.queries.indptr[row:row + 2]
        matched = False
        for term, weight in zip(self.queries.indices[start:stop], self.queries.data[start:stop]):
            span = self.spans.get(int(term))
            if span is None or weight == 0:
                continue
            if not matched:
                self.scores.fill(0)
                matched = True
            left, right = span
            # A term occurs at most once per document. Slice long lists to
            # bound the temporary gather and multiply buffers on common terms.
            for pos in range(left, right, _CHUNK):
                part = self.postings[pos:min(pos + _CHUNK, right)]
                self.scores[part["doc"]] += weight * part["weight"]
        if matched:
            docs = _top_rows(self.scores, self.k)
            result[:len(docs)] = docs
        return result


def _init_worker(*args):
    global _search
    _search = _Searcher(*args)


def _search_row(row):
    return _search(row)


def exact_topk(queries, path, spans, n_docs, workers, k=11):
    """Return document row IDs for each CSR query, with -1 for missing hits.

    Spans are half-open offsets measured in POSTING_DTYPE records. The query
    columns must be in ascending order for reproducible FP32 summation.
    """
    if workers < 1 or k < 1 or n_docs < 0:
        raise ValueError("Invalid worker count, search depth or document count")
    rows = queries.shape[0]
    k = min(k, n_docs)
    if not rows or not k or not spans:
        return np.full((rows, k), -1, dtype=np.int64)
    postings = np.asarray(np.memmap(path, dtype=POSTING_DTYPE, mode="r"))
    args = (queries, postings, spans, n_docs, k)
    workers = min(workers, rows)
    if workers == 1:
        search = _Searcher(*args)
        return np.stack([search(row) for row in range(rows)])

    # Fork before starting PISA. The read-only mapping and sparse queries are
    # shared. Each worker allocates just one reusable dense score vector.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork"),
                             initializer=_init_worker, initargs=args) as pool:
        return np.stack(list(pool.map(_search_row, range(rows), chunksize=8)))
