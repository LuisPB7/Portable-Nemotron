"""Aggregate exact quality and single-query latencies in SAE-SCALE units."""

import json
from pathlib import Path
from statistics import mean

import numpy as np

from .collections import BEIR, FORUMS, MSMARCO


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    tmp.replace(path)


def latency_stats(samples):
    return {
        "latency_mean_ms": float(np.mean(samples)),
        "latency_std_ms": float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.,
        "latency_p50_ms": float(np.percentile(samples, 50)),
        "latency_p95_ms": float(np.percentile(samples, 95)),
        "latency_p99_ms": float(np.percentile(samples, 99)),
    }


def summarize(records, output):
    """Count all 12 forums as one benchmark. Never label a partial mean BEIR."""
    groups = {name: records[name] for name in BEIR if name not in FORUMS and name in records}
    if all(name in records for name in FORUMS):
        # Scores are macro-averaged over forums. Latency pools individual queries.
        samples = []
        for name in FORUMS:
            with (output / name / "queries.jsonl").open() as source:
                samples.extend(json.loads(row)["latency_ms"] for row in source)
        groups["beir/cqadupstack"] = {
            "ndcg_10": mean(records[name]["ndcg_10"] for name in FORUMS),
            "queries": len(samples), **latency_stats(samples),
        }

    def macro():
        return {key: mean(row[key] for row in groups.values())
                for key in ("ndcg_10", "latency_mean_ms")}

    result = {}
    if len(groups) == 14:
        result["beir_14"] = macro()
    if MSMARCO in records:
        groups["beir/msmarco"] = records[MSMARCO]
        result[MSMARCO] = {key: records[MSMARCO][key] for key in
                           ("mrr_10", "ndcg_10", "latency_mean_ms", "latency_p95_ms")}
    if len(groups) == 15:
        result["beir_15"] = macro()
    return {**result, "benchmarks": groups, "collections": records}
