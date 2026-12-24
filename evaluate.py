"""Evaluate Portable-Nemotron on SAE-SCALE's prepared BEIR and MS MARCO data."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import socket
import tempfile
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy import sparse

from evaluation import pisa
from evaluation.collections import (
    MSMARCO, input_paths, iter_documents, load_queries, resolve_collections, score, validate_data,
)
from evaluation.exact import exact_topk
from evaluation.postings import SCALE, build_postings, canonical
from evaluation.report import latency_stats, summarize, write_json


def prepare(lookup, device):
    """Compile the pinned query teacher once, in a different process from retrieval."""
    from static_sparse import StaticSparseEncoder, TEACHERS

    if not lookup.exists():
        teacher, revision = TEACHERS["Nemotron"]
        print(f"Compiling {teacher} at {revision} on {device}", flush=True)
        model = StaticSparseEncoder(teacher, device=device, variant="compact")
        lookup.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=lookup.parent) as tmp:
            path = Path(tmp) / "lookup.npz"
            model.save_static(path)
            StaticSparseEncoder.load_static(path)
            path.replace(lookup)
    load_model(lookup)


def load_model(lookup):
    from static_sparse import StaticSparseEncoder

    model = StaticSparseEncoder.load_static(lookup)
    if model[0].variant != "compact":
        raise ValueError(f"{lookup}: expected the compact profile")
    print(f"Loaded {lookup}: {model.statistics()}", flush=True)
    return model


def encode_queries(model, texts):
    """Time one raw query per call, separately from prepared-query PISA timing."""
    encoded, samples = [], []
    for text in texts:
        start = perf_counter()
        row = model.encode_query([text], as_csr=True)
        samples.append((perf_counter() - start) * 1000)
        encoded.append(row)
    return canonical(sparse.vstack(encoded, format="csr")), samples


def isolated_call(function, *args):
    # A JVM/native PISA runtime must never be inherited by forked indexing workers.
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(function, *args).result()


def evaluate_collection(name, model, args, folder, out):
    qids, texts, qrels = load_queries(args.data_root, name)
    queries, encoding = encode_queries(model, texts)
    documents = iter_documents(args.data_root, name)
    pids, spans, stats = build_postings(
        model, documents, queries, folder, args.workers, args.batch_size)
    # Fetch one spare hit in case removing a BEIR self-match shifts rank 11 to 10.
    print(f"Exact FP32 retrieval for {len(qids):,} queries", flush=True)
    exact = folder / "exact.bin"
    top = exact_topk(queries, exact, spans, len(pids), args.workers, k=11)
    exact.unlink()
    rows = []
    for qid, indices, ms in zip(qids, top, encoding):
        ranked = [pids[i] for i in indices if i >= 0]
        if name != MSMARCO:
            ranked = [pid for pid in ranked if pid != qid]
        rows.append({"qid": qid, "top10": ranked[:10], "encode_ms": ms,
                     **score(name, qid, ranked, qrels[qid])})
    del pids, spans
    quality = {key: mean(row[key] for row in rows) for key in ("ndcg_10", "mrr_10")}
    print(f"{name} exact {quality}. Starting single-thread PISA", flush=True)
    latencies, empty = isolated_call(pisa.benchmark, folder / "pisa", queries,
                                    stats["documents"], args.warmup, args.repeats)
    if len(latencies) != len(rows) or not np.isfinite(latencies).all():
        raise ValueError("Invalid PISA timings")
    tmp = out / "queries.jsonl.tmp"
    with tmp.open("w") as stream:
        for row, latency in zip(rows, latencies):
            stream.write(json.dumps({**row, "latency_ms": float(latency)}) + "\n")
    tmp.replace(out / "queries.jsonl")
    return {
        "dataset": name, "split": "dev_small" if name == MSMARCO else "test",
        "queries": len(rows), **quality, "quality_search": "exact_fp32",
        "query_nnz": int(queries.nnz), **stats, "empty_queries": empty,
        "encode_mean_ms": mean(encoding), **latency_stats(latencies),
        "timing": "single_query_transform", "search_depth": pisa.DEPTH,
        "algorithm": pisa.ALGORITHM, "index_encoding": pisa.ENCODING,
        "impact_scale": SCALE, "search_threads": 1, "workers": args.workers,
        "repeats": args.repeats, "warmup_queries": min(len(rows), args.warmup),
    }


def signature(args, lookup):
    base = Path(__file__).resolve().parent
    code = [Path(__file__), base / "static_sparse.py", *sorted((base / "evaluation").glob("*.py"))]
    return {
        "lookup_sha256": hashlib.sha256(lookup.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in code)).hexdigest(),
        "host": socket.gethostname(), "warmup": args.warmup, "repeats": args.repeats,
        "workers": args.workers, "batch_size": args.batch_size,
        "versions": {p: version(p) for p in ("numpy", "scipy", "PyStemmer", "pyterrier-pisa",
                                             "pandas", "sentence-transformers")},
    }


def run(args, names, lookup):
    isolated_call(pisa.check_pisa)
    model = load_model(lookup)
    settings = signature(args, lookup)
    args.scratch.mkdir(parents=True, exist_ok=True)
    if hasattr(os, "sched_getaffinity"):
        print(f"CPU affinity: {len(os.sched_getaffinity(0))} logical CPUs", flush=True)
    print(f"Scratch free: {shutil.disk_usage(args.scratch).free / 2**30:.1f} GiB", flush=True)
    records = {}
    for number, name in enumerate(names, 1):
        print(f"[{number}/{len(names)}] {name}", flush=True)
        out = args.output / name
        out.mkdir(parents=True, exist_ok=True)
        result = out / "results.json"
        inputs = {str(f.resolve()): [f.stat().st_size, f.stat().st_mtime_ns]
                  for f in input_paths(args.data_root, name).values()}
        key = {**settings, "inputs": inputs}
        saved = {}
        if result.exists() and (out / "queries.jsonl").exists() and not args.force:
            saved = json.loads(result.read_text())
        if saved.get("signature") == key:
            print("Reusing completed collection", flush=True)
        else:
            start = perf_counter()
            # A result marker is valid only after all of its query rows are saved.
            with tempfile.TemporaryDirectory(dir=args.scratch, prefix="portable-") as work:
                row = evaluate_collection(name, model, args, Path(work), out)
                saved = {**row, "signature": key, "elapsed_s": perf_counter() - start,
                         "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
                write_json(result, saved)
        records[name] = {k: v for k, v in saved.items() if k != "signature"}
        print(json.dumps(records[name]), flush=True)
    summary = summarize(records, args.output)
    write_json(args.output / "summary.json", summary)
    for name in ("beir_14", "beir_15", MSMARCO):
        if name in summary:
            print(name, json.dumps(summary[name]), flush=True)
    print(f"Saved {args.output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get(
        "DATA_ROOT", Path.home() / "sae-scale/data")))
    parser.add_argument("--output", type=Path, default=Path("runs/portable"))
    parser.add_argument("--lookup", type=Path, default=Path("runs/nemotron.npz"))
    parser.add_argument("--scratch", type=Path, default=Path(
        os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()))
    parser.add_argument("--collections", nargs="+", help="Default: beir msmarco_v1")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--batch-size", type=int, default=1024, help="Documents per worker batch")
    parser.add_argument("--warmup", type=int, default=0, help="Untimed initial PISA queries")
    parser.add_argument("--repeats", type=int, default=1, help="Timed PISA passes")
    parser.add_argument("--force", action="store_true", help="Rerun completed collections")
    parser.add_argument("--prepare", action="store_true", help="Check data, compile lookup and exit")
    parser.add_argument("--device", default="cuda", help="Teacher device for --prepare only")
    args = parser.parse_args()
    if min(args.workers, args.batch_size, args.repeats) < 1 or args.warmup < 0:
        parser.error("workers, batch-size, repeats must be positive and warmup nonnegative")
    names = resolve_collections(args.collections)
    print(f"Data: {args.data_root}, {len(names)} corpora, scratch: {args.scratch}", flush=True)
    validate_data(args.data_root, names)
    if args.prepare:
        prepare(args.lookup, args.device)
    elif not args.lookup.is_file():
        parser.error(f"Missing {args.lookup}. Run with --prepare first")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"An evaluation is already writing {args.output}. Choose another --output")
            run(args, names, args.lookup)


if __name__ == "__main__":
    main()
