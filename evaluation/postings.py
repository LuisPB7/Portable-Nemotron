"""Build exact and PISA posting lists without a corpus-wide CSR/CSC copy."""

import os
import shutil
import struct
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import sparse

from .exact import POSTING_DTYPE

SCALE = 1000
# Stripe terms across files to balance common stem fields against rare hashes.
# A stripe has < 2**31 postings even when the complete matrix does not.
_STRIPES = 128
_RECORD = np.dtype([("doc", "<u4"), ("column", "<u4"), ("weight", "<f4")])


def term_name(term):
    """Fixed-width names make stripe order lexicographic for PISA's termlex."""
    column, stripe = divmod(int(term), _STRIPES)
    return f"kt{stripe:03d}{column:06d}"


def canonical(matrix):
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("Expected finite nonnegative sparse weights")
    return matrix


def _write_batch(model, folder, batch):
    start, texts = batch
    x = canonical(model.encode_document(texts, as_csr=True))
    docs = np.repeat(np.arange(start, start + len(texts), dtype=np.uint32), np.diff(x.indptr))
    stripes = (x.indices % _STRIPES).astype(np.uint8)
    counts = np.bincount(stripes, minlength=_STRIPES)
    order = np.argsort(stripes, kind="stable")
    records = np.empty(x.nnz, dtype=_RECORD)
    records["doc"] = docs[order]
    records["column"] = x.indices[order] // _STRIPES
    records["weight"] = x.data[order]
    # One writer per file. Save offsets so batch completion order never
    # affects the original document order within a posting list.
    worker = os.getpid()
    offsets = np.zeros(_STRIPES, dtype=np.int64)
    left = 0
    for stripe, count in enumerate(counts):
        if count:
            with (folder / f"{stripe}.{worker}").open("ab") as stream:
                offsets[stripe] = stream.tell()
                records[left:left + count].tofile(stream)
            left += count

    impacts = np.rint(x.data.astype(np.float64) * SCALE)
    sizes = np.bincount(docs - start, weights=impacts, minlength=len(texts))
    if np.any(sizes > np.iinfo(np.uint32).max):
        raise OverflowError("PISA document size exceeds uint32")
    return (worker, offsets, counts), sizes.astype("<u4")


def _batch_worker(batch):
    return _write_batch(_model, _folder, batch)


def _init_worker(model, folder):
    global _model, _folder
    _model, _folder = model, folder


def _batches(documents, pids, batch_size):
    source = iter(documents)
    while batch := list(islice(source, batch_size)):
        start = len(pids)
        pids.extend(pid for pid, _ in batch)
        yield start, [text for _, text in batch]


def _encode(model, folder, batches, workers):
    if workers == 1:
        for batch in batches:
            yield _write_batch(model, folder, batch)
        return
    # Fork the CPU-only lookup before unpickling millions of documents.
    # Limit outstanding input batches even on Python versions without buffersize.
    with ProcessPoolExecutor(workers, mp_context=get_context("fork"),
                             initializer=_init_worker, initargs=(model, folder)) as pool:
        pool.submit(os.getpid).result()  # Start workers before consuming the generator.
        pending = deque()
        for batch in batches:
            pending.append(pool.submit(_batch_worker, batch))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _read_stripe(folder, stripe, parts, n_docs, width):
    n = sum(count for _, _, count in parts)
    if n >= 2**31:
        raise OverflowError("Too many postings in one stripe")
    records = np.empty(n, dtype=_RECORD)
    files = {}
    pos = 0
    with ExitStack() as stack:
        for worker, offset, count in parts:
            if worker not in files:
                files[worker] = stack.enter_context((folder / f"{stripe}.{worker}").open("rb"))
            file = files[worker]
            file.seek(offset)
            target = records[pos:pos + count]
            if file.readinto(target) != target.nbytes:
                raise IOError(f"Truncated posting run: {file.name}")
            pos += count
    for file in files.values():
        Path(file.name).unlink()
    # Stable partitioning preserved CSR row order. Transpose only this stripe.
    ptr = np.empty(n_docs + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(np.bincount(records["doc"], minlength=n_docs), out=ptr[1:])
    n_columns = (width + _STRIPES - 1 - stripe) // _STRIPES
    rows = sparse.csr_matrix((records["weight"], records["column"], ptr),
                             shape=(n_docs, n_columns))
    return rows.tocsc()


def _invert(task):
    folder, stripe, parts, n_docs, width, wanted = task
    x = _read_stripe(folder, stripe, parts, n_docs, width)
    prefix = folder / f"part-{stripe}"
    # Only terms present in at least one query can affect exact dot products.
    # Copy their entire unrounded lists, including sub-quantization weights.
    local = x[:, wanted // _STRIPES]
    raw = np.empty(local.nnz, dtype=POSTING_DTYPE)
    raw["doc"], raw["weight"] = local.indices, local.data
    raw.tofile(prefix.with_suffix(".exact"))
    lengths = np.diff(local.indptr)
    del raw, local

    # PISA receives the whole collection vocabulary, independent of queries.
    # Drop rounded zeros, then insert a uint32 length before each nonempty list.
    x.data = np.rint(x.data.astype(np.float64) * SCALE).astype("<u4")
    x.eliminate_zeros()
    columns = np.flatnonzero(np.diff(x.indptr))
    with prefix.with_suffix(".terms").open("w") as terms:
        terms.writelines(term_name(c * _STRIPES + stripe) + "\n" for c in columns)
    headers = x.indptr[columns] + np.arange(len(columns))
    data = np.ones(x.nnz + len(columns), dtype=bool)
    data[headers] = False
    buffer = np.empty(len(data), dtype="<u4")
    buffer[headers] = np.diff(x.indptr)[columns]
    for suffix, values in ((".docs", x.indices), (".freqs", x.data)):
        buffer[data] = values
        buffer.tofile(prefix.with_suffix(suffix))
    return prefix, wanted, lengths, x.nnz


def _assemble(folder, index_dir, tasks, n_docs, workers):
    spans = {}
    offset = total = 0
    with ExitStack() as stack:
        outputs = {suffix: stack.enter_context(path.open("wb")) for suffix, path in (
            (".docs", index_dir / "inv.docs"), (".freqs", index_dir / "inv.freqs"),
            (".terms", index_dir / "fwd.terms"), (".exact", folder / "exact.bin"))}
        outputs[".docs"].write(struct.pack("<II", 1, n_docs))
        if workers == 1:
            results = map(_invert, tasks)
        else:
            pool = stack.enter_context(ProcessPoolExecutor(workers, mp_context=get_context("fork")))
            results = pool.map(_invert, tasks)
        for prefix, wanted, lengths, nnz in results:
            total += nnz
            for term, length in zip(wanted.tolist(), lengths.tolist()):
                if length:
                    spans[term] = offset, offset + length
                    offset += length
            for suffix, output in outputs.items():
                part = prefix.with_suffix(suffix)
                with part.open("rb") as source:
                    shutil.copyfileobj(source, output, length=4 << 20)
                part.unlink()
    return spans, total


def build_postings(model, documents, queries, folder, workers, batch_size):
    """Use a fresh scratch folder for a single collection. Return original IDs."""
    index_dir = folder / "pisa"
    index_dir.mkdir()
    pids, parts = [], []
    batches = _batches(documents, pids, batch_size)
    with (index_dir / "inv.sizes").open("wb") as file:
        file.write(struct.pack("<I", 0))
        n_docs = nnz = 0
        for part, sizes in _encode(model, folder, batches, workers):
            parts.append(part)
            sizes.tofile(file)
            n_docs += len(sizes)
            nnz += int(part[2].sum())
            if len(parts) % 100 == 0:
                print(f"Encoded {n_docs:,} documents, {nnz:,} nonzeros", flush=True)
        file.seek(0)
        file.write(struct.pack("<I", n_docs))
    if not nnz or n_docs != len(pids):
        raise ValueError("Expected a complete, nonempty document index")

    print(f"Inverting {nnz:,} nonzeros in {n_docs:,} documents", flush=True)
    terms = np.unique(queries.indices)
    buckets = terms % _STRIPES
    counts = np.sum([part[2] for part in parts], axis=0)
    def tasks():
        for s in np.flatnonzero(counts):
            runs = [(pid, int(offsets[s]), int(sizes[s]))
                    for pid, offsets, sizes in parts if sizes[s]]
            yield folder, int(s), runs, n_docs, queries.shape[1], terms[buckets == s]

    # Limit simultaneous transposes and disk traffic independently of encoders.
    spans, postings = _assemble(folder, index_dir, tasks(), n_docs,
                                min(workers, 6, np.count_nonzero(counts)))
    return pids, spans, {"documents": n_docs, "document_nnz": nnz, "pisa_postings": postings}
