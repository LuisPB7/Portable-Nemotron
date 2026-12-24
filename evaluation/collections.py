"""Read trusted SAE-SCALE pickles and score the original benchmark IDs."""

import math
import pickle
from pathlib import Path


FORUMS = tuple(f"beir/cqadupstack/{forum}" for forum in (
    "android", "english", "gaming", "gis", "mathematica", "physics",
    "programmers", "stats", "tex", "unix", "webmasters", "wordpress",
))
BEIR = tuple(f"beir/{name}" for name in (
    "arguana", "climate-fever", "dbpedia-entity", "fever", "fiqa", "hotpotqa",
    "nfcorpus", "nq", "quora", "scidocs", "scifact", "trec-covid",
    "webis-touche2020",
)) + FORUMS
MSMARCO = "msmarco_v1"


def resolve_collections(names: list[str] | None = None) -> list[str]:
    """Expand groups in request order, counting MS MARCO only once."""
    groups = {
        "beir": BEIR, "cqadupstack": FORUMS, "beir/cqadupstack": FORUMS,
        "msmarco": (MSMARCO,), "beir/msmarco": (MSMARCO,), MSMARCO: (MSMARCO,),
    }
    selected = []
    for name in names or ["beir", MSMARCO]:
        if name in groups:
            selected.extend(groups[name])
        else:
            full = name if name.startswith("beir/") else f"beir/{name}"
            if full not in BEIR:
                raise ValueError(f"Unknown collection: {name}")
            selected.append(full)
    return list(dict.fromkeys(selected))


def input_paths(root: Path, name: str) -> dict[str, Path]:
    """Resolve the split as a unit. The BEIR mirror links to the same dev_small data."""
    if name not in BEIR and name != MSMARCO:
        raise ValueError(f"Unknown collection: {name}")
    folder = Path(root) / name
    split = "test"
    if name == MSMARCO:
        mirror = Path(root) / "beir/msmarco"
        if not (folder / "dev_small_qids.pkl").is_file() and (mirror / "test_qids.pkl").is_file():
            folder = mirror
        else:
            split = "dev_small"
    paths = {
        "documents": folder / "documents.pkl", "pids": folder / "pids.pkl",
        "queries": folder / "queries.pkl", "qids": folder / f"{split}_qids.pkl",
        "qrels": folder / f"qrels_{split}.pkl",
    }
    # Use the original MS MARCO passages, without SAE-SCALE's extra Tevatron titles.
    if name != MSMARCO and (folder / "titles.pkl").is_file():
        paths["titles"] = folder / "titles.pkl"
    return paths


def validate_data(root: Path, names) -> None:
    """Detect missing inputs before starting the expensive model conversion."""
    missing = [str(path) for name in names for path in input_paths(root, name).values()
               if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing SAE-SCALE inputs:\n" + "\n".join(missing))


def _read(path):
    with path.open("rb") as source:
        return pickle.load(source)


def load_queries(root: Path, name: str):
    """Use the split's ordered IDs, even when queries.pkl also contains training queries."""
    paths = input_paths(root, name)
    ids = _read(paths["qids"])
    queries = _read(paths["queries"])
    judgments = _read(paths["qrels"])
    qids = list(map(str, ids))
    if not ids or len(set(qids)) != len(ids):
        raise ValueError(f"Expected nonempty, unique query IDs in {paths['qids']}")
    texts = [queries[qid].strip() for qid in ids]
    qrels = {str(qid): {str(pid): int(grade) for pid, grade in judgments[qid].items()}
             for qid in ids}
    return qids, texts, qrels


def iter_documents(root: Path, name: str):
    """Yield title + body in passage row order without materializing a second corpus."""
    paths = input_paths(root, name)
    ids = _read(paths["pids"])
    documents = _read(paths["documents"])
    titles = _read(paths["titles"]) if "titles" in paths else {}
    if not ids or len(ids) != len(documents):
        raise ValueError(f"Expected one passage ID per document in {paths['pids']}")
    for pid in ids:
        title = titles.get(pid) or ""
        body = documents.pop(pid)
        yield str(pid), (f"{title} {body}" if title else body).strip()


def score(name, qid, ranked_pids, judgments_for_query):
    """Match SAE-SCALE's graded, linear-gain nDCG and first-hit reciprocal rank."""
    # BEIR excludes identical IDs before cutting at 10. Passage and query IDs
    # in MS MARCO are independent numeric namespaces.
    ranking = list(dict.fromkeys(ranked_pids))
    if name in BEIR:
        ranking = [pid for pid in ranking if pid != qid]
    gains = [max(0, judgments_for_query.get(pid, 0)) for pid in ranking[:10]]
    ideal = sorted((g for g in judgments_for_query.values() if g > 0), reverse=True)[:10]

    def dcg(grades):
        return sum(g / math.log2(rank + 1) for rank, g in enumerate(grades, 1))

    rr = next((1.0 / rank for rank, g in enumerate(gains, 1) if g >= 1), 0.0)
    return {"ndcg_10": dcg(gains) / dcg(ideal) if ideal else 0.0, "mrr_10": rr}
