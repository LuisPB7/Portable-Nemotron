"""Reproduce the NanoBEIR comparison with sparse dot products on CPU."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from model2vec.sparse import SparseStaticModel

from static_sparse import (StaticSparseEncoder, PROFILES, NemotronMLX, NativeEncoder, TEACHERS,
                           download_teacher, vocabulary, TEMPLATES, select_device, precision,
                           clear_cache, NemotronTorch)
from sentence_transformers import SentenceTransformer

SHIMMER_REV = "5340bba846fb05cd1f1b8f027f2659f5fdbf2f06"
REVISIONS = {
    "ArguAna": "8f4a982d470a32c45817738b9d29042ca55d75ad",
    "ClimateFEVER": "96741bfa30b9f56db8c9eb7d08e775ed6474f206",
    "DBPedia": "438f1c25129f05db6238699b5afdc9c6b58d2096",
    "FEVER": "a8bfdf1bf15181167a7e22e69cf8754bdea9b4c8",
    "FiQA2018": "4163ba032953d5044a7a6244261413f609c14342",
    "HotpotQA": "d79c0cdda980aba54842756770928035e1b61a51",
    "MSMARCO": "7b8ff22f2771dc65ac5b439f222eb19a1f56abda",
    "NFCorpus": "dd542a7efb9ad2136b9e00768b60fca9038f8156",
    "NQ": "77540146379abf95df8326a3c5bb9eb21c7146c3",
    "QuoraRetrieval": "2ab2d73e6c862026282808b913a34f4136928545",
    "SCIDOCS": "484eb90549fc3f0b9c42b3551e80ceb999515537",
    "SciFact": "309f1d1ae3ae2e092444a8a0c25bed59b82318bc",
    "Touche2020": "0d2f26ed8c5ad309f95c7f9499c70a40e140fccd"
}


def fetch(root, teachers):
    """Fetch only pinned data and model files. RACINE tokenizer code is verified before use."""
    def download(repo, revision, files, dest, kind="model"):
        for filename in files:
            if not (dest / filename).is_file():
                hf_hub_download(repo_id=repo, revision=revision, filename=filename,
                                local_dir=dest, repo_type=kind, token=False)

    for key in teachers:
        download_teacher(key, root / key)
    download("minishlab/shimmer", SHIMMER_REV,
             ["model.safetensors", "config.json", "tokenizer.json"], root / "shimmer")
    for name, revision in REVISIONS.items():
        repo = "zeta-alpha-ai/Nano" + name
        download(repo, revision, [part + "/train-00000-of-00001.parquet"
                                  for part in ("queries", "corpus", "qrels")],
                 root / repo, "dataset")


def data(root, name):
    """Match the text and qrel handling of the Sentence Transformers evaluator."""
    def read(part):
        file = root / "zeta-alpha-ai" / ("Nano" + name) / part / "train-00000-of-00001.parquet"
        return pq.read_table(file).to_pylist()

    docs = {r["_id"]: r["text"] for r in read("corpus") if r["text"]}
    rel = defaultdict(set)
    for r in read("qrels"):
        rel[r["query-id"]].add(r["corpus-id"])
    queries = {r["_id"]: r["text"] for r in read("queries") if r["text"] and rel[r["_id"]]}
    dev = np.zeros(len(queries), dtype=bool)
    dev[np.random.default_rng(42).permutation(len(queries))[:20]] = True
    truth = np.array([[d in rel[q] for d in docs] for q in queries])
    counts = np.array([len(rel[q]) for q in queries])
    return queries, list(docs.values()), truth, counts, dev


def metrics(scores, truth, counts):
    """Binary relevance. Break equal scores by original corpus order for all models."""
    order = np.argsort(-scores, axis=1, kind="stable")[:, :100]
    hits = np.take_along_axis(truth, order, axis=1)
    discount = 1 / np.log2(np.arange(2, 12))
    ndcg = (hits[:, :10] @ discount) / np.cumsum(discount)[np.minimum(counts, 10) - 1]
    return np.column_stack((ndcg, hits.sum(1) / counts))


def summarize(results, split, candidate, reference="Shimmer"):
    rng = np.random.default_rng(2026)
    averages = defaultdict(list)
    pooled = []
    draws = np.zeros(10_000)
    wins = 0
    for result in results.values():
        dev = np.array(result["dev"])
        mask = {"all": np.ones_like(dev), "remaining": ~dev, "dev": dev}[split]
        for name, scores in result["scores"].items():
            averages[name].append(np.array(scores)[mask].mean(axis=0))
        delta = (np.array(result["scores"][candidate]) -
                 np.array(result["scores"][reference]))[mask, 0]
        wins += int(delta.mean() > 0)
        pooled.extend(delta)
        draws += rng.choice(delta, (len(draws), len(delta))).mean(axis=1) / len(results)
    means = {k: np.mean(v, axis=0).tolist() for k, v in averages.items()}
    return dict(means=means, queries=len(pooled), wins=wins,
                delta=means[candidate][0] - means[reference][0],
                interval=np.quantile(draws, [.025, .975]).tolist())


def unit(x):
    x = x.float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or (norms == 0).any():
        raise ValueError("Invalid dense embedding. Retry with --fp32.")
    return x / norms


class NemotronCache:
    """Keep vector checkpoints separate by backend, precision and input fingerprint."""

    def __init__(self, path, device, fp32=False):
        self.path = Path(path)
        self.device = device
        self.fp32 = fp32
        self.mlx = device == "mps" and not fp32
        tag = "mlx" if self.mlx else f"{device.split(':')[0]}-{precision(device, fp32, 'Nemotron')}"
        self.root = self.path / ("vectors-" + tag)
        self.root.mkdir(exist_ok=True)
        self.model = None

    def vectors(self, texts, key, query, chunk):
        import hashlib
        from time import monotonic
        fingerprint = hashlib.sha256()
        fingerprint.update(TEACHERS["Nemotron"][1].encode())
        fingerprint.update(bytes([query]))
        for s in texts:
            b = s.encode()
            fingerprint.update(len(b).to_bytes(8, "little"))
            fingerprint.update(b)
        stem = self.root / (key + "-" + fingerprint.hexdigest())
        target, temp, marker = (stem.with_suffix(s) for s in (".npy", ".tmp", ".pos"))
        if target.exists():
            return np.load(target, mmap_mode="r")
        if self.model is None:
            if self.mlx:
                import mlx.core as mx
                mx.set_cache_limit(320 * 1024**2)
                self.model = NemotronMLX(self.path)
            else:
                self.model = NemotronTorch(self.path, self.device, self.fp32)
        fn = self.model.encode_query if query else self.model.encode_document
        n = int(marker.read_text()) if marker.exists() and temp.exists() else 0
        data = np.lib.format.open_memmap(temp, mode="r+" if n else "w+", dtype="f",
                                         shape=(len(texts), 4096))
        start = monotonic()
        for i in range(n, len(texts), chunk):
            batch = texts[i:i + chunk]
            data[i:i + len(batch)] = unit(fn(batch))
            data.flush()
            marker.with_suffix(".writing").write_text(str(i + len(batch)))
            marker.with_suffix(".writing").replace(marker)
            print(f"Nemotron {key}: {i + len(batch)}/{len(texts)}, {monotonic()-start:.1f}s", flush=True)
        del data
        temp.replace(target)
        return np.load(target, mmap_mode="r")

    def query_table(self):
        """Cache the two vocabulary views, then free the 8B weights before graph search."""
        words = vocabulary()
        keys = ("bare", "topic")
        inputs = [TEMPLATES[k].format(w)
                  for k in keys for w in words]
        views = [self.vectors(inputs[i * len(words):(i + 1) * len(words)], k, True, 15000)
                 for i, k in enumerate(keys)]
        self.model = None
        if self.mlx:
            import mlx.core as mx
            mx.clear_cache()
        clear_cache(self.device)

        class QueryTable:
            def __init__(self):
                self.cursor = 0

            def encode_query(self, batch, batch_size):
                pos = self.cursor
                if inputs[pos:pos + len(batch)] != batch:
                    raise ValueError("Unexpected token probe")
                self.cursor += len(batch)
                view, first = divmod(pos, len(words))
                return views[view][first:first + len(batch)]

        return QueryTable()


class NanoBEIRExperiment:
    """Common full-corpus evaluator for original and converted models."""

    def __init__(self, root, device="auto", fp32=False, batch_size=512):
        self.root = Path(root).resolve()
        self.device = select_device(device)
        self.fp32 = fp32
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        self.batch_size = batch_size

    def teacher(self, name, dense=False):
        if name == "Nemotron":
            cache = NemotronCache(self.root / name, self.device, self.fp32)
            return cache if dense else cache.query_table()
        if name != "DenseOn":
            return NativeEncoder(self.root / name, name, self.device, self.fp32)
        dtype = precision(self.device, self.fp32, name, dense)
        return SentenceTransformer(str(self.root / name), device=self.device,
                                   model_kwargs={"dtype": dtype}).eval()

    def compile(self, name, rebuild=False, controls=False):
        """One dictionary per teacher. Optional controls reuse the same graph."""
        dtype = precision(self.device, self.fp32, name)
        backend = self.device.split(":")[0]
        dest = self.root / f"portable-{name}-{backend}-{dtype}-{self.batch_size}.npz"
        if rebuild or not dest.exists():
            teacher = self.teacher(name)
            model = StaticSparseEncoder(teacher, device=self.device, batch_size=self.batch_size)
            model.save_static(dest)
            del teacher
            clear_cache(self.device)
        model = StaticSparseEncoder.load_static(dest)
        if model[0].variant != "compact":
            raise ValueError(f"Unexpected variant in {dest}. Run with --rebuild.")
        print(name, model.statistics(), flush=True)
        suite = {"compact": model}
        if name == "Nemotron" and controls:
            for tag in PROFILES[1:]:
                suite[tag] = model.control(tag)
        return suite

    def dense_scores(self, teacher, name, dataset, texts, docs):
        if isinstance(teacher, NemotronCache):
            q = teacher.vectors(texts, dataset + "-q", True, 128)
            d = teacher.vectors(docs, dataset + "-d", False, 1024)
            return q @ d.T
        options = dict(batch_size=32)
        if name == "DenseOn":
            options.update(convert_to_tensor=True, show_progress_bar=False)
        q = unit(teacher.encode_query(texts, **options))
        d = unit(teacher.encode_document(docs, **options))
        return q @ d.T

    @staticmethod
    def static_vectors(model, texts, docs):
        return model.encode_query(texts, as_csr=True), model.encode_document(docs, as_csr=True)

    def evaluate(self, models, controls=False):
        shimmer = SparseStaticModel.from_pretrained(str(self.root / "shimmer"))
        matrix = shimmer.embedding
        params = {"Shimmer": dict(tokens=int(matrix.shape[0]), stored_values=int(matrix.count_nonzero()),
                                  diagonal=int(np.count_nonzero(matrix.diagonal())))}
        results = {}
        for name, suite in models.items():
            model = suite["compact"]
            label = name + "_sparse"
            params[label] = model.statistics()
            if params[label]["stored_values"] > 3 * params["Shimmer"]["stored_values"]:
                raise ValueError(f"Weight budget exceeded for {name}")
            teacher = self.teacher(name, dense=True)
            variants = {label: model}
            if controls:
                for key in suite:
                    if key != "compact":
                        variants[key] = suite[key]
                        params[key] = suite[key].statistics()
            for dataset in REVISIONS:
                queries, docs, truth, counts, dev = data(self.root, dataset)
                texts = list(queries.values())
                row = results.setdefault(dataset, dict(query_ids=list(queries), docs=len(docs),
                    dev=dev.tolist(), missing=int(counts.sum() - truth.sum()), scores={}, nnz={}))

                def record(key, q, d):
                    scores = (q @ d.T).toarray()
                    row["scores"][key] = metrics(scores, truth, counts).tolist()
                    row["nnz"][key] = [int(q.nnz), int(d.nnz)]

                if "Shimmer" not in row["scores"]:
                    record("Shimmer", shimmer.encode_query(texts), shimmer.encode_document(docs))
                dense = self.dense_scores(teacher, name, dataset, texts, docs)
                row["scores"][name] = metrics(dense, truth, counts).tolist()
                for key, encoder in variants.items():
                    record(key, *self.static_vectors(encoder, texts, docs))
                scores = [np.mean(row["scores"][key], axis=0)[0] for key in ("Shimmer", name, label)]
                print(f"{name:9s} {dataset:16s}  Shimmer {scores[0]:.6f}  "
                      f"dense {scores[1]:.6f}  sparse {scores[2]:.6f}", flush=True)
            del teacher
            clear_cache(self.device)
            if name == "Nemotron" and self.device == "mps" and not self.fp32:
                import mlx.core as mx
                mx.clear_cache()
        stats = {}
        for split in ("dev", "remaining", "all"):
            tests = {}
            for name in models:
                label = name + "_sparse"
                refs = ["Shimmer", name]
                if controls and name == "Nemotron":
                    refs += [k for k in models[name] if k != "compact"]
                for ref in refs:
                    stat = summarize(results, split, label, ref)
                    tests[label + "_vs_" + ref] = {k: stat[k] for k in ("delta", "wins", "interval")}
            stats[split] = dict(queries=stat["queries"], means=stat["means"], comparisons=tests)
            print(f"\n{split} ({stat['queries']} queries)    nDCG@10  Recall@100")
            for key, (ndcg, recall) in stat["means"].items():
                print(f"{key:23s} {ndcg:.6f}  {recall:.6f}")
        return dict(summary=stats, datasets=results, parameters=params, revisions=TEACHERS,
                    device=self.device, fp32=self.fp32, batch_size=self.batch_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("nanobeir-cache"))
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:N, mps or cpu")
    parser.add_argument("--batch-size", type=int, default=512, help="Probe batch size")
    parser.add_argument("--fp32", action="store_true", help="Use float32 for all teacher calls")
    parser.add_argument("--rebuild", action="store_true", help="Recompile sparse models")
    parser.add_argument("--offline", action="store_true", help="Require existing public files")
    parser.add_argument("--controls", action="store_true",
                        help="Also evaluate three query-encoder controls for Nemotron")
    parser.add_argument("--teachers", nargs="+", choices=list(TEACHERS),
                        default=list(TEACHERS))
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(8)
    args.device = select_device(args.device)
    print("Teacher device:", args.device, flush=True)
    if not args.offline:
        fetch(root, args.teachers)
    job = NanoBEIRExperiment(root, args.device, args.fp32, args.batch_size)
    # Freeze all sparse models before opening NanoBEIR.
    models = {key: job.compile(key, args.rebuild, controls=args.controls) for key in args.teachers}
    out = job.evaluate(models, controls=args.controls)
    path = root / ("portable-controls.json" if args.controls else "portable-results.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Per-query results saved in", path)


if __name__ == "__main__":
    main()
