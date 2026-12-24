"""Compile a frozen query encoder into a sparse Sentence Transformers model.

    m = StaticSparseEncoder("nvidia/Nemotron-3-Embed-8B-BF16", device="auto")
    m.save_static("lookup.npz")
    m = StaticSparseEncoder.load_static("lookup.npz")
    print(m.similarity(m.encode_query(["car"]), m.encode_document(["automobile"])))

Only compilation uses a teacher. Runtime encoding and scoring use the CPU.
"""
from __future__ import annotations

import hashlib
import re
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import Stemmer
import torch
from scipy import sparse as sp
from sentence_transformers import SentenceTransformer, SparseEncoder
from sentence_transformers.base.modules import InputModule
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer
from wordfreq import top_n_list, zipf_frequency

TEACHERS = {
    "Nemotron": ("nvidia/Nemotron-3-Embed-8B-BF16", "70cddd3786bb2d033367b1d67646ea9fdc2aa5b9"),
    "DenseOn": ("lightonai/DenseOn", "cb9947ebccb33862d24e3c7ca2edb25e51acd887"),
    "RACINE": ("Linkup-Platform/linkup-racine-dense", "486449ee2d96c48122df56795881210e8ccf6dd7"),
    "SimLM": ("intfloat/simlm-base-msmarco-finetuned", "d7c349172a8b3dad9dbf108b8e2bfb968bbbf106"),
}
FILES = {
    "Nemotron": ["*.json", "*.safetensors"],
    "DenseOn": ["config.json", "config_sentence_transformers.json", "modules.json",
                "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                "1_Pooling/config.json", "sentence_bert_config.json", "special_tokens_map.json"],
    "RACINE": ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "normalize.py", "tokenization_lextok.py"],
    "SimLM": ["config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "vocab.txt"],
}


def download_teacher(name, dest=None):
    """Fetch only the files needed for the published query and document encoders."""
    repo, rev = TEACHERS[name]
    return Path(snapshot_download(repo, revision=rev, allow_patterns=FILES[name],
                                  local_dir=dest, token=False))


def select_device(device="auto"):
    """Default to the visible CUDA GPU with most free memory, then MPS, then CPU."""
    if device is None or str(device) == "auto":
        if torch.cuda.is_available():
            ids = range(torch.cuda.device_count())
            return f"cuda:{max(ids, key=lambda i: torch.cuda.mem_get_info(i)[0])}"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    d = torch.device(device)
    if d.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device auto or install CUDA PyTorch.")
        index = torch.cuda.current_device() if d.index is None else d.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"No visible CUDA device {index}")
        return f"cuda:{index}"
    if d.type == "mps" and torch.backends.mps.is_available():
        return "mps"
    if d.type == "cpu":
        return "cpu"
    raise ValueError("Select an available backend: auto, cuda, cuda:N, mps or cpu")


def precision(device, fp32=False, name=None, dense=False):
    if fp32 or device == "cpu":
        return torch.float32
    if device.startswith("cuda"):
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return torch.bfloat16
            # The 8B checkpoint can exceed FP16 range.
            return torch.float32 if name == "Nemotron" else torch.float16
    return torch.float16 if name == "DenseOn" and not dense else torch.bfloat16


def clear_cache(device):
    if device.startswith("cuda"):
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


class NemotronTorch:
    """PyTorch backend for the pinned 8B encoder. No MLX dependency."""

    def __init__(self, path, device, fp32=False):
        self.device = select_device(device)
        dtype = precision(self.device, fp32, "Nemotron")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                        padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        options = dict(dtype=dtype, local_files_only=True, use_cache=False,
                       attn_implementation="sdpa")
        # Leave space for activations. Accelerate can stage layers from host RAM.
        if self.device.startswith("cuda"):
            index = torch.device(self.device).index
            free, _ = torch.cuda.mem_get_info(index)
            room = free - 2 * 1024**3
            if room < 1024**3:
                raise RuntimeError("Free at least 3 GiB of GPU memory or use --device cpu.")
            required = 8_100_000_000 * torch.empty((), dtype=dtype).element_size()
            import importlib.util
            if room < required:
                if importlib.util.find_spec("accelerate") is None:
                    raise RuntimeError("Install accelerate for CPU offload on this GPU.")
                options.update(device_map="auto", max_memory={index: room, "cpu": required})
                print("Nemotron is using CUDA with CPU offload.", flush=True)
            elif importlib.util.find_spec("accelerate") is not None:
                options.update(device_map={"": self.device})
        self.model = AutoModel.from_pretrained(path, **options).eval()
        if "device_map" not in options:
            self.model.to(self.device)
        if self.model.config.is_causal:
            raise ValueError("Nemotron retrieval requires bidirectional attention.")

    @torch.inference_mode()
    def _encode(self, texts, prefix, batch_size):
        rows = self.tokenizer([prefix + s for s in texts], max_length=32768, truncation=True,
                              return_attention_mask=True)
        order = sorted(range(len(texts)), key=lambda i: len(rows["input_ids"][i]), reverse=True)
        result = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        start = 0
        while start < len(order):
            length = len(rows["input_ids"][order[start]])
            size = max(1, min(batch_size, 4096 // length))
            while True:
                ix = order[start:start + size]
                raw = {key: [rows[key][i] for i in ix] for key in ("input_ids", "attention_mask")}
                batch = self.tokenizer.pad(raw, return_tensors="pt", verbose=False)
                try:
                    result[ix] = self._pool(batch)
                    break
                except torch.cuda.OutOfMemoryError:
                    if size == 1:
                        raise
                    size //= 2
                clear_cache(self.device)
            start += len(ix)
        return result

    def _pool(self, batch):
        batch = batch.to(self.device)
        hidden = self.model(**batch, use_cache=False).last_hidden_state.float()
        mask = batch["attention_mask"].to(hidden.device)
        hidden.masked_fill_(~mask[..., None].bool(), 0.)
        vectors = hidden.sum(1) / mask.sum(1, keepdim=True)
        return vectors.cpu().numpy()

    def encode_query(self, texts, batch_size=512):
        return self._encode(texts, "query: ", batch_size)

    def encode_document(self, texts, batch_size=128):
        return self._encode(texts, "passage: ", batch_size)


class NemotronMLX:
    """BF16 inference on Apple Silicon for the pinned bidirectional Ministral3 model."""

    def __init__(self, path, tokens_per_batch=2048):
        import mlx.core as mx
        from tokenizers import Tokenizer
        from transformers import AutoConfig
        from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding
        path = Path(path)
        self.tokens = tokens_per_batch
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        cfg = AutoConfig.from_pretrained(path, local_files_only=True)
        if cfg.is_causal or cfg.num_hidden_layers != 34 or cfg.hidden_size != 4096:
            raise ValueError("Expected the pinned bidirectional Nemotron 3 Embed 8B checkpoint")
        rotary = Ministral3RotaryEmbedding(cfg)
        self.freq = mx.array(rotary.inv_freq.cpu().numpy())
        self.scale = float(rotary.attention_scaling)
        self.mx = mx
        # Read only one block of BF16 parameters at a time. NumPy stores
        # their bit patterns as uint16 until MLX reinterprets the bytes.
        import json
        self.tensors = {}
        for file in sorted(path.glob("model-*-of-00004.safetensors")):
            with file.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                if not 0 < size < 8_000_000:
                    raise ValueError("Invalid safetensors header")
                for key, spec in json.loads(f.read(size)).items():
                    if key == "__metadata__":
                        continue
                    begin, end = spec["data_offsets"]
                    shape = tuple(spec["shape"])
                    if (spec["dtype"] != "BF16" or begin < 0 or end - begin != 2 * np.prod(shape)
                            or 8 + size + end > file.stat().st_size):
                        raise ValueError(f"Unexpected tensor {key}")
                    self.tensors[key] = file, 8 + size + begin, shape

    def _array(self, key, ids=None):
        file, offset, shape = self.tensors[key]
        buf = np.memmap(file, dtype="<u2", mode="r", offset=offset, shape=shape)
        if ids is not None:
            buf = buf[ids]
        return self.mx.array(buf).view(self.mx.bfloat16)

    def _prepare(self, batch):
        mx = self.mx
        b, length = len(batch), max(map(len, batch))
        ids = np.full((b, length), 11, dtype=np.int32)
        for i, t in enumerate(batch):
            ids[i, :len(t)] = t
        sizes = mx.array(list(map(len, batch)))
        h = self._array("embed_tokens.weight", ids)
        pos = mx.arange(length)
        valid = pos[None, :] < sizes[:, None]
        mask = None if all(len(t) == length for t in batch) else valid[:, None, None, :]
        angles = pos[:, None] * self.freq
        co = (mx.cos(angles) * self.scale).astype(h.dtype)
        si = (mx.sin(angles) * self.scale).astype(h.dtype)
        scaling = (1 + .1 * mx.log(1 + pos // 16384)).astype(h.dtype)

        return h, (co, si, scaling, valid, mask, sizes)

    def _layer(self, h, aux, w):
        mx = self.mx
        b, length, _ = h.shape
        co, si, scaling, _, mask, _ = aux

        def rotate(x):
            a, b = mx.split(x, 2, axis=-1)
            return mx.concatenate([a * co - b * si, b * co + a * si], axis=-1)

        def weight(key):
            return w[key]

        def attn_proj(key, heads):
            return (u @ weight("self_attn." + key + "_proj").T).reshape(
                b, length, heads, 128).transpose(0, 2, 1, 3)

        u = mx.fast.rms_norm(h, weight("input_layernorm"), 1e-5)
        q = rotate(attn_proj("q", 32))
        if length > 16384:
            q = q * scaling[None, None, :, None]
        k = rotate(attn_proj("k", 8))
        v = attn_proj("v", 8)
        ctx = mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -.5, mask=mask)
        h = h + ctx.transpose(0, 2, 1, 3).reshape(b, length, 4096) @ weight("self_attn.o_proj").T
        u = mx.fast.rms_norm(h, weight("post_attention_layernorm"), 1e-5)
        gate = u @ weight("mlp.gate_proj").T
        proj = u @ weight("mlp.up_proj").T
        h = h + ((mx.sigmoid(gate) * gate) * proj) @ weight("mlp.down_proj").T
        return h

    def _forward(self, batches):
        mx = self.mx
        hidden, aux = map(list, zip(*(self._prepare(batch) for batch in batches)))
        mx.eval(hidden)
        for layer in range(34):
            prefix = f"layers.{layer}."
            w = {k[len(prefix):-7]: self._array(k) for k in self.tensors if k.startswith(prefix)}
            for i in range(len(batches)):
                hidden[i] = self._layer(hidden[i], aux[i], w)
                mx.async_eval(hidden[i])
                if i > 1:
                    mx.eval(hidden[i - 2])
            mx.eval(hidden)
            del w
        norm = self._array("norm.weight")
        out = []
        for h, (_, _, _, valid, _, sizes) in zip(hidden, aux):
            y = mx.fast.rms_norm(h, norm, 1e-5).astype(mx.float32)
            out.append(np.asarray(mx.sum(y * valid[:, :, None], axis=1) / sizes[:, None]))
        return np.vstack(out)

    def _encode(self, texts, prefix, batch_size):
        tokens = [x.ids[:32768] for x in self.tokenizer.encode_batch([prefix + s for s in texts])]
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        result = np.empty((len(tokens), 4096), dtype=np.float32)
        start = 0
        group, indices, total = [], [], 0
        while start < len(order):
            end = start + 1
            while (end < len(order) and end - start < batch_size
                   and (end - start + 1) * len(tokens[order[end]]) <= self.tokens):
                end += 1
            ix = order[start:end]
            group.append([tokens[i] for i in ix])
            indices.extend(ix)
            total += len(ix) * len(tokens[ix[-1]])
            if total >= 96000 or end == len(order):
                result[indices] = self._forward(group)
                group, indices, total = [], [], 0
            start = end
        return result

    def encode_query(self, texts, batch_size=512):
        return self._encode(texts, "query: ", batch_size)

    def encode_document(self, texts, batch_size=128):
        return self._encode(texts, "passage: ", batch_size)


class NativeEncoder:
    """CLS retrieval interfaces for the pinned RACINE and SimLM checkpoints."""
    def __init__(self, path, name, device="auto", fp32=False):
        device = select_device(device)
        if name not in ("RACINE", "SimLM"):
            raise ValueError("NativeEncoder expects RACINE or SimLM")
        self.name = name
        self.device = device
        path = Path(path).resolve()
        racine = name == "RACINE"
        if racine:
            # Only permit the reviewed tokenizer and normalizer at the pinned revision.
            for f, digest in {
                "normalize.py": "6b37598b852f15d109d172f52f062d4db0298abae427f609a17f8c5581f88fda",
                "tokenization_lextok.py": "9210aa699668f9b7d480925c2d564a090b8ffedcb04467f6bf68b7af0f55f8ee",
                "tokenizer_config.json": "5cd7d3578f0540f47f797a33e7bb751ae3dbde44128817c3c4f2bd59ad90f78c",
            }.items():
                if hashlib.sha256((path / f).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Unexpected RACINE tokenizer file {f}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=racine, local_files_only=True)
        dtype = precision(device, fp32, name)
        self.model = AutoModel.from_pretrained(path, local_files_only=True, weights_only=True,
                                               dtype=dtype).eval().to(device)

    def inputs(self, texts, query):
        if self.name == "SimLM":
            # Use the model card's missing-title convention.
            args = (texts,) if query else (["-"] * len(texts), texts)
            limit = 32 if query else 144
            return self.tokenizer(*args, truncation=True, max_length=limit)
        prefix = "[Q] " if query else "[D] "
        return self.tokenizer([prefix + s for s in texts], max_length=8192, truncation=True)

    @torch.inference_mode()
    def _encode(self, texts, query, batch_size):
        tokens = self.inputs(texts, query)
        lengths = np.array([len(row) for row in tokens["input_ids"]])
        order = np.argsort(lengths, kind="stable")[::-1]
        vectors = []
        start = 0
        while start < len(texts):
            length = int(lengths[order[start]])
            size = max(1, min(batch_size, 8192 // length, 8_000_000 // length**2))
            ix = order[start:start + size]
            batch = {key: [rows[i] for i in ix] for key, rows in tokens.items()}
            batch = self.tokenizer.pad(batch, return_tensors="pt", verbose=False)
            x = self.model(**batch.to(self.device)).last_hidden_state[:, 0].float().cpu().numpy()
            if not np.isfinite(x).all() or (np.linalg.norm(x, axis=1) == 0).any():
                raise ValueError("Invalid embedding. Retry with --fp32.")
            vectors.append(x)
            start += size
        return np.vstack(vectors)[np.argsort(order)]

    def encode_query(self, texts, batch_size=32):
        return self._encode(texts, True, batch_size)

    def encode_document(self, texts, batch_size=32):
        return self._encode(texts, False, batch_size)

    def __call__(self, texts):
        return self.encode_query(texts, batch_size=len(texts))


ANCHORS = frozenset("""
a an the and or to but of as in for on at by with from it is into be if its are this that
these those your you our my their his her we i he she they has have had was were been so
than do does did can could would should may will shall there when what how why where which
who whom whose whether no also about some any all them me him being such then more other
most each many much out up just get very use using used s t re ve ll don d m
""".split())
WORD = re.compile(r"[^\W_]+")
OOV = 2**19
PAIRS = 2**20
STEMMER = Stemmer.Stemmer("english")

STOP = ANCHORS | frozenset("""
although among another both even however include including often particularly
several since still therefore thus various while yet
""".split())
LIMIT = 3 * 76_292
K = 4

# One deployable configuration. The optional controls share its lookup table.
PROFILES = ("compact", "baseline", "answer_only", "no_graph")
DEFINE = re.compile(r"\b(?:is|are|was|were|called|means)\b")
WH = re.compile(r"\b(?:what|where|why|which|who|whose|how|when)\b", re.I)
ASK = re.compile(r"\b(?:what|where|why|which|who|whose|how|when)\b|"
                 r"^(?:is|does|do|can|will|should|could|are|has|was|did|would)\b", re.I)


def _pair(left, right):
    return (left * 2654435761 + right * 486187739) % PAIRS


CAPITALIZED = re.compile(r"\b[A-Z][a-z]+")
CANDIDATES = 32
CHARS = 2**20
TEMPLATES = {"bare": "{}", "topic": "information about {}"}


@lru_cache(maxsize=150_000)
def _grams(word):
    framed = "^" + word + "$"
    return tuple(zlib.crc32(framed[i:i + 4].encode()) % CHARS
                 for i in range(len(framed) - 3))


@lru_cache(maxsize=400_000)
def _stem(word):
    return STEMMER.stemWord(word)


def vocabulary():
    """Deterministic uncased whole words, independent of the teacher tokenizer."""
    return [w for w in top_n_list("en", 90_000)
            if w.isascii() and w.isalpha() and len(w) > 1][:60_000]


@torch.inference_mode()
def _cuda_neighbors(x, k, device, block):
    rows = torch.as_tensor(x, device=device, dtype=torch.float32)
    ids, values = [], []
    for start in range(0, len(x), block):
        sims = rows[start:start + block] @ rows.T
        sims[:, start:start + len(sims)].diagonal().fill_(-torch.inf)
        scores, indices = sims.topk(k, dim=1)
        ids.append(indices.int().cpu().numpy())
        values.append(scores.cpu().numpy())
    return np.vstack(ids), np.vstack(values)


def _neighbors(x, device, block=512):
    """Exact kNN without storing all V squared similarities."""
    x = _unit(x)  # Ensure unit rows at the candidate search boundary.
    k = min(CANDIDATES, len(x) - 1)
    ids, values = [], []
    if device.startswith("cuda"):
        try:
            return _cuda_neighbors(x, k, device, block)
        except torch.cuda.OutOfMemoryError:
            print("Insufficient VRAM for dictionary search. Retrying on CPU.", flush=True)
    for start in range(0, len(x), block):
        similarities = x[start:start + block] @ x.T
        rows = np.arange(len(similarities))[:, None]
        similarities[rows, start + rows] = -np.inf
        idx = np.argpartition(similarities, -k, axis=1)[:, -k:]
        idx = idx[rows, np.argsort(-similarities[rows, idx], axis=1)]
        ids.append(idx.astype(np.int32))
        values.append(similarities[rows, idx])
    return np.vstack(ids), np.vstack(values)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _probe(teacher, words, name, prefix, batch_size):
    """Use only the teacher's query view, including for document expansion."""
    parts = []
    step = 5000 if isinstance(teacher, SentenceTransformer) else batch_size
    if isinstance(teacher, NemotronMLX):
        step = 15000
    with torch.inference_mode():
        for start in range(0, len(words), step):
            batch = [TEMPLATES[name].format(w) for w in words[start:start + step]]
            if isinstance(teacher, SentenceTransformer):
                x = teacher.encode_query(batch, prompt=prefix, batch_size=batch_size,
                                         normalize_embeddings=(name == "bare"),
                                         show_progress_bar=False, convert_to_numpy=True)
            else:
                inputs = [(prefix or "") + s for s in batch]
                if hasattr(teacher, "encode_query"):
                    x = teacher.encode_query(inputs, batch_size=batch_size)
                else:
                    x = teacher(inputs)
            if torch.is_tensor(x):
                x = x.detach().float().cpu().numpy()
            x = np.asarray(x, dtype=np.float32)
            if x.ndim != 2 or len(x) != len(batch) or not np.isfinite(x).all():
                raise ValueError("Expected one finite vector per probe. Try half=False.")
            parts.append(x)
    return _unit(np.vstack(parts))


def _support(ids):
    """Fractions of two-step routes and shared outgoing neighbors among the candidates."""
    n, k = ids.shape
    adjacency = sp.csr_matrix((np.ones(n * k, dtype=np.float32), ids.ravel(),
                               np.arange(n + 1, dtype=np.int32) * k), shape=(n, n))
    out = np.empty((n, k), dtype=np.float32)
    overlap = np.empty_like(out)
    reverse = adjacency.T.tocsr()
    for start in range(0, n, 1024):
        block = ids[start:start + 1024]
        local = adjacency[start:start + len(block)]
        paths = (local @ adjacency).tocsr()
        shared = (local @ reverse).tocsr()
        rows = np.repeat(np.arange(len(block)), k)
        out[start:start + len(block)] = np.asarray(paths[rows, block.ravel()]).reshape(block.shape) / k
        overlap[start:start + len(block)] = np.asarray(shared[rows, block.ravel()]).reshape(block.shape) / k
    return out, overlap


def _rerank(topic, device):
    """Select four neighbors using only the geometry of the dictionary."""
    x = topic - topic.mean(axis=0)
    ids, scores = _neighbors(_unit(x), device)
    paths, overlap = _support(ids)
    scores = scores - .1 * (paths - .5 * overlap)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :K]
    return np.take_along_axis(ids, order, axis=1), np.take_along_axis(scores, order, axis=1)


def _compile(teacher, words, prefix, batch_size, device):
    """Use only the teacher's query interface for both dictionary views."""
    n = len(words)
    freq = np.array([zipf_frequency(w, "en") for w in words], dtype=np.float32)
    weights = np.clip((6.4 - freq) / 2.5, .12, 1.35)
    roots = {}
    base = np.array([roots.setdefault(_stem(w), i) for i, w in enumerate(words)], np.int32)
    bare = _probe(teacher, words, "bare", prefix, batch_size)
    anchors = [i for i, w in enumerate(words) if w in ANCHORS]
    if anchors:
        direction = bare[anchors].mean(axis=0) - bare.mean(axis=0)
        weights = np.sqrt(weights * np.clip(1.15 - 10 * (bare @ direction), .15, 1.3))
    topic = _probe(teacher, words, "topic", prefix, batch_size)
    del bare
    j, sim = _rerank(topic, device)
    low = float(np.median(sim[:, -1]))
    high = max(low + 1e-6, float(np.percentile(sim[:, 0], 75)))
    allowed = np.array([w not in STOP and len(w) > 2 for w in words])
    mask = ((sim > low) & (base[:, None] != base[j])
            & allowed[:, None] & allowed[j])
    value = np.clip((sim - low) / (high - low), 0, 1)
    src, rank = np.nonzero(mask)
    dst = base[j[src, rank]]
    # Candidates are sorted by decreasing score. Keep the best per stem.
    _, keep = np.unique(src * n + dst, return_index=True)
    # Reserve room even for two implicit lexical mappings per token.
    budget = LIMIT - 2 * n
    if len(keep) > budget:
        keep = keep[np.argsort(-value[src[keep], rank[keep]], kind="stable")[:budget]]
    graph = sp.csr_matrix((value[src, rank][keep], (src[keep], dst[keep])),
                          shape=(n, n), dtype=np.float32)
    graph.eliminate_zeros()
    return dict(words=np.array(words), weights=weights, edges=graph.data,
                columns=graph.indices, offsets=graph.indptr, bounds=np.array([low, high]))


def _counts(indices, ptr, width):
    indices = np.asarray(indices, dtype=np.int32)
    values = np.ones(len(indices), dtype=np.float32)
    x = sp.csr_matrix((values, indices, np.asarray(ptr, np.int32)),
                      shape=(len(ptr) - 1, width))
    x.sum_duplicates()
    return x


class StaticLookup(InputModule):
    """Text-only input module. Each channel has a disjoint range of coordinates."""
    forward_kwargs = {"max_active_dims"}

    def __init__(self, resources, variant="compact", max_length=2048):
        super().__init__()

        self.variant = variant
        if variant not in PROFILES:
            raise ValueError(f"Unknown control {variant!r}")
        self.stops = STOP
        if set(resources) != {"words", "weights", "edges", "columns", "offsets", "bounds"}:
            raise ValueError("Unexpected table format")
        if (len(resources["edges"]) + 2 * len(resources["words"]) > LIMIT
                or resources["weights"].shape != resources["words"].shape
                or np.any(np.diff(resources["offsets"]) > K)):
            raise ValueError("Invalid compact table")
        self.resources = resources
        self.max_seq_length = max_length
        words = resources["words"].tolist()
        self.ids = {w: i for i, w in enumerate(words)}
        self.n = len(words)
        self.width = self.n + OOV
        self.roots = {}
        self.base = np.array([self.roots.setdefault(_stem(w), i)
                              for i, w in enumerate(words)], dtype=np.int32)
        # Unknown stems share one fallback scalar across all hash buckets.
        self.weight = resources["weights"]
        self.graph = sp.csr_matrix((resources["edges"], resources["columns"],
                                    resources["offsets"]), shape=(self.n, self.width))
        self.graph.check_format(full_check=True)

    def statistics(self):
        content = np.array([w not in self.stops and len(w) > 1 for w in self.ids])
        g = self.graph
        # No self-edges. The equivalent packed square matrix puts token
        # priors on the diagonal and associations off the diagonal.
        packed_nnz = int(g.count_nonzero() + np.count_nonzero(self.weight))
        return dict(tokens=self.n, anchors=len(ANCHORS.intersection(self.ids)),
                    filtered=self.n - int(content.sum()),
                    content_words=int(content.sum()), stems=len(set(self.base[content])),
                    expansion_sources=int(np.count_nonzero(np.diff(g.indptr))),
                    expansion_targets=len(np.unique(g.indices)),
                    graph_nnz=int(g.count_nonzero()), stored_values=packed_nnz,
                    direct_plus_graph=int(g.nnz + 2 * content.sum()),
                    dimensions=self.get_embedding_dimension(),
                    bounds=self.resources["bounds"].tolist())

    def get_embedding_dimension(self):
        return 17 * self.width + 5 * PAIRS + CHARS

    def _prior(self, indices):
        weights = np.full(len(indices), 1.3, dtype=np.float32)
        known = indices < self.n
        weights[known] = self.weight[indices[known]]
        return weights

    def _lookup(self, word):
        idx = self.ids.get(word)
        if idx is not None:
            return idx
        root = _stem(word)
        if root in self.roots:
            return self.roots[root]
        return self.n + zlib.crc32(root.encode()) % OOV

    def _structure(self, texts, query, roots, ids, ptr, lengths, stems):
        """Sparse side fields and multiplicative term impacts from the input alone."""
        nrows = len(lengths)
        terminal, capitals, first, phrases, rewrites = [], [], [], [], []
        modifiers, early = [], []
        prominence, lead_terms, spread = [], [], []
        for i, text in enumerate(texts):
            statement = text.rstrip().endswith(".")
            lower = text.islower()
            a, b = ptr[i], ptr[i + 1]
            seq = roots[a:b].astype(np.int64)
            if not len(seq):
                continue
            if query:
                if lower and ASK.search(text):
                    for j in np.unique(seq):
                        first.append((i, j, .2))
            else:
                first.append((i, seq[0], 1.))
            # Recover the case and punctuation of each unexpanded occurrence.
            p = 0
            limit = len(seq)
            # A document stem receives at most one vote per 12-word window.
            if not query and self.variant in {"compact", "no_graph"}:
                windows = {}
                for pos, term in enumerate(seq):
                    windows.setdefault(term, set()).add(pos // 12)
                for term, blocks in windows.items():
                    if len(blocks) > 1:
                        spread.append((i, term, np.log(len(blocks))))
            previous = 0
            initial = True
            for raw, match in enumerate(WORD.finditer(text)):
                if raw >= self.max_seq_length:
                    break
                if initial and any(c in ".!?\n" for c in text[previous:match.start()]):
                    initial = False
                previous = match.end()
                word = match[0].lower()
                if len(word) < 2 or word in self.stops:
                    continue
                if p >= len(seq):
                    break
                j = seq[p]
                if not query:
                    if match[0][0].isupper():
                        prominence.append((i, j, 1.))
                    if raw < 6 and p < 2:
                        lead_terms.append((i, j, 1.))
                else:
                    if word.endswith(("ed", "ing", "ly", "er", "est")):
                        prominence.append((i, j, 1.))
                    if p < 3:
                        lead_terms.append((i, j, 1.))
                if query:
                    if statement and len(seq) <= 12 and (p + 1) / len(seq) > .66:
                        modifiers.append((i, j, .4))
                    if "?" in text and not lower and raw > 0 and match[0][0].isupper():
                        early.append((i, j, .75))
                else:
                    value = .3 * initial - .2 * word.endswith(("ed", "ing", "ly", "er", "est"))
                    if value:
                        modifiers.append((i, j, value))
                    if p < 3 and (j >= self.n or self.weight[j] > .8):
                        early.append((i, j, .3))
                if not query and raw >= 48:
                    limit = min(limit, p)
                if any(c in ".?!" for c in text[match.end():match.end() + 3]):
                    terminal.append((i, j, 1.))
                if not query and match[0].isupper():
                    capitals.append((i, j, 1.))
                p += 1
            if query or limit:
                for p, (left, right) in enumerate(zip(seq[:-1], seq[1:])):
                    code = _pair(left, right)
                    if query:
                        if statement:
                            phrases.append((i, code, 1.))
                            rewrites.append((i, _pair(right, left), .4))
                        if lower and self.variant != "no_graph":
                            for swap in (0, 1):
                                src = ids[a + p + swap]
                                if src >= self.n:
                                    continue
                                lo, hi = self.graph.indptr[src:src + 2]
                                for k in range(lo, hi):
                                    other = int(self.graph.indices[k])
                                    dest = _pair(left, other) if swap else _pair(other, right)
                                    rewrites.append((i, dest, .4 * self.graph.data[k]))
                    elif p + 1 < limit:
                        phrases.append((i, code, np.exp(-p / 2)))

        def matrix(rows, width):
            if not rows:
                return sp.csr_matrix((nrows, width), dtype=np.float32)
            ii, jj, vv = zip(*rows)
            return sp.csr_matrix((np.asarray(vv, 'f'), (ii, jj)), shape=(nrows, width))

        focus = matrix(first, self.width)
        if query:
            focus.data *= self._prior(focus.indices)
        pairs = matrix(phrases, PAIRS)
        np.minimum(pairs.data, 1, out=pairs.data)
        inv = stems.copy()
        inv.data = 1 / inv.data
        boundary = matrix(terminal, self.width).multiply(inv)
        if query:
            boundary.data *= .2
            impact = stems.copy()
            impact.data = .2 * (self._prior(impact.indices) > 1).astype('f')
            impact.eliminate_zeros()
        else:
            impact = matrix(capitals, self.width).multiply(inv)
            impact.data *= .2
        return (focus, pairs, boundary, impact, matrix(rewrites, PAIRS),
                matrix(modifiers, self.width).multiply(inv),
                matrix(early, self.width).multiply(inv),
                matrix(prominence, self.width).multiply(inv),
                matrix(lead_terms, self.width).multiply(inv),
                matrix(spread, self.width))

    def features(self, texts, query):
        """Collect unexpanded counts and the original evidence for the lead."""
        texts = list(texts)
        ids, ptr, other, offsets = [], [0], [], [0]
        grams, weights, charptr = [], [], [0]
        has_subject = []
        for text in texts:
            if query:
                eligible = "?" in text
                has_subject.append(text.rstrip().endswith(".") or
                                   (eligible and bool(CAPITALIZED.search(text[1:]))))
            tokens = WORD.findall(text.lower())[:self.max_seq_length]
            for w in tokens:
                if len(w) < 2 or w in self.stops:
                    continue
                ids.append(self._lookup(w))
                eligible = (len(w) >= 6 and w not in self.ids) if query else len(w) >= 5
                if eligible:
                    pieces = _grams(w)
                    if not query and len(pieces) > 4:
                        pieces = pieces[:2] + pieces[-2:]
                    grams.extend(pieces)
                    if query:
                        weights.extend([1 / len(w)] * len(pieces))
            ptr.append(len(ids))
            charptr.append(len(grams))
            other.extend(zlib.crc32((a + " " + b).encode()) % PAIRS
                         for a, b in zip(tokens, tokens[1:])
                         if len(a) == 1 or a in self.stops or b in self.stops or len(b) == 1)
            offsets.append(len(other))
        if query:
            chars = sp.csr_matrix((np.asarray(weights, np.float32),
                                   np.asarray(grams, np.int32), np.asarray(charptr, np.int32)),
                                  shape=(len(ptr) - 1, CHARS))
            chars.sum_duplicates()
        else:
            chars = _counts(grams, charptr, CHARS)
        ids = np.asarray(ids, dtype=np.int32)
        roots = ids.copy()
        known = ids < self.n
        roots[known] = self.base[ids[known]]
        lengths = np.diff(ptr)
        ends = np.asarray(ptr[1:], dtype=np.int64)[lengths > 0] - 1
        a = roots.astype(np.int64)
        pairs = (a * 2654435761 + np.roll(a, -1) * 486187739) % PAIRS
        pairptr = np.r_[0, np.maximum(0, lengths - 1).cumsum()]
        lead = None
        if not query:
            size = (lengths + 2) // 3
            mask = np.arange(len(roots)) < np.repeat(np.asarray(ptr[:-1]) + size, lengths)
            lead = _counts(roots[mask], np.r_[0, size.cumsum()], self.width)
        # Match early stems in a separate field. Repeated occurrences cannot
        # contribute more than one unit per field before query weighting.
        count = np.minimum(lengths, 21 if query else 14)
        if query:
            count = np.where((lengths >= 3) & np.asarray(has_subject, dtype=bool), count, 0)
        pos = np.arange(len(roots)) - np.repeat(np.asarray(ptr[:-1]), lengths)
        keep = pos < np.repeat(count, lengths)
        rank = pos[keep].astype(np.float32)
        values = (1 + rank) ** -1.5 if query else np.exp(-rank / 3)
        opening = sp.csr_matrix((values, roots[keep], np.r_[0, count.cumsum()]),
                                shape=(len(lengths), self.width), dtype=np.float32)
        opening.sum_duplicates()
        np.minimum(opening.data, 1, out=opening.data)
        if query:
            opening.data *= 2 * self._prior(opening.indices)
        # CSR duplicate reduction may sort its column buffer in place.
        stems = _counts(roots.copy(), ptr, self.width)
        extra = self._structure(texts, query, roots, ids, ptr, lengths, stems)
        return (_counts(ids, ptr, self.width), stems,
                _counts(np.delete(pairs, ends), pairptr, PAIRS),
                _counts(other, offsets, PAIRS), lengths.astype(np.float32), lead, chars, opening, extra)

    def transform(self, texts, query):
        """Factor query-dependent scoring into disjoint sparse dot products."""
        texts = list(texts)
        surface, stems, content, other, length, lead, chars, opening, extra = self.features(texts, query)
        (focus, phrases, boundary, impact, rewrites, modifier, early,
         prominence, lead_terms, spread) = extra
        repeated = stems.copy()
        repeated.data = (stems.data > 1).astype("f")
        repeated.eliminate_zeros()
        distinct = np.diff(stems.indptr).astype("f")
        full = self.variant in {"compact", "no_graph"}
        if query:
            def mask(flag):
                return np.fromiter((flag(t) for t in texts), dtype=bool, count=len(texts))

            lower = mask(str.islower)
            statement = mask(lambda t: t.rstrip().endswith("."))
            question = mask(lambda t: "?" in t)
            claim = statement & (length <= 12)
            fact = lower & mask(lambda t: bool(WH.search(t))) & ~claim
            ask = question & ~lower
            title = ~question & ~lower & ~statement & (length < 24)
            plain = ask & ~mask(lambda t: bool(CAPITALIZED.search(t[1:])))
            brief = length <= 3
            keyword = lower & ~claim & ~fact
            medium = (length > 12) & (length < 24)
            if full:
                chars.data *= np.repeat(np.where(title, 1.75, 1.).astype("f"), np.diff(chars.indptr))
            chars.data *= np.repeat(np.where(brief, 1.5, 1.).astype("f"), np.diff(chars.indptr))
            boundary.data *= np.repeat(np.where(plain, .5, 1.).astype("f"), np.diff(boundary.indptr))
        if self.variant != "no_graph":
            expansion = surface[:, :self.n] @ self.graph
            if query:
                gain = np.full(len(length), .1, dtype=np.float32)
                gain[length <= 3] = .5
                expansion.data *= np.repeat(gain, np.diff(expansion.indptr))
            stems = stems + expansion

        if query:
            mix = length / (10 + length)
            gate = np.clip((length - 24) / 24, 0, 1)
            factor = 1.5
            chars.data *= factor * np.repeat(1 - gate, np.diff(chars.indptr))
        else:
            ratio = np.clip(length, 1, 240) / 60
            short = np.maximum(0, 1 - length / 24)
            atten = 1 - .1 * short
            chars.data *= 2 / (chars.data + np.repeat(ratio ** .75, np.diff(chars.indptr)))

        def responses(counts):
            u = counts.data
            nnz = np.diff(counts.indptr)
            first, second = counts.copy(), counts.copy()
            first.data = 2 * u / (u + np.repeat(ratio ** .6, nnz))
            second.data = 1.5 * u / (u + .5 * np.repeat(ratio, nnz))
            second.data += .05 * np.minimum(u, 1)
            second.data *= np.repeat(1 - .5 * short, nnz)
            return first, second

        first, second, extended = [], [], []
        for pos, counts in enumerate((stems, surface, content, other)):
            nnz = np.diff(counts.indptr)
            if query:
                z = counts.copy()
                z.data *= (1., .3, .4, .1)[pos]
                if pos < 2:
                    z.data *= self._prior(z.indices)
                elif pos == 2:
                    z.data *= np.repeat(np.where(length <= 3, .5, 1.).astype("f"), nnz)
                    z = z + rewrites
                    nnz = np.diff(z.indptr)
                else:
                    z.data *= np.repeat(np.where(length >= 12, 3., 1.).astype("f"), nnz)
                if pos == 2:
                    z.data *= np.repeat(np.where(plain, .5, 1.).astype("f"), nnz)
                if pos == 3:
                    z.data *= np.repeat((~fact).astype("f"), nnz)
                if full and pos > 0:
                    if pos == 1:
                        factor = np.where(brief, 1.5, 1.)
                    elif pos == 2:
                        factor = np.where(keyword, .9, 1.) * np.where(medium, 2., 1.)
                        factor *= np.where(ask & ~plain, .75, 1.)
                    else:
                        factor = np.where(title, 1.5, 1.)
                    z.data *= np.repeat(factor.astype("f"), nnz)
                x, y = z.copy(), z.copy()
                blend = (1 - gate) * (1 - mix)
                blend = blend * np.where(length >= 8, 1.5, 1.).astype("f")
                x.data *= np.repeat(blend, nnz)
                y.data *= np.repeat((1 - gate) * mix, nnz)
                z.data *= np.repeat(gate, nnz)
            else:
                x, y = responses(counts)
                if pos == 0 and lead is not None:
                    early_x, early_y = responses(lead)
                    x, y = x + .05 * early_x, y + .05 * early_y
                x.data *= np.repeat(atten, np.diff(x.indptr))
                y.data *= np.repeat(atten, np.diff(y.indptr))
                z = counts.copy()
                z.data *= 3 / (z.data + 2 * np.repeat(ratio ** 1.5, nnz))
            first.append(x)
            second.append(y)
            extended.append(z)
        endings = []
        for channel in (first, second, extended):
            endings.append(channel[0].multiply(boundary))
            channel[0] = channel[0] + channel[0].multiply(impact)

        # Route only stem evidence. Each text is processed independently.
        def scale(matrix, factor):
            result = matrix.copy()
            result.data *= np.repeat(np.asarray(factor, dtype="f"), np.diff(result.indptr))
            return result

        def adjust(matrix, change):
            return matrix + matrix.multiply(change)

        left, right = first[0], second[0]
        if query:
            def attenuate_unknown(matrix):
                matrix.data[(matrix.indices >= self.n) &
                            np.repeat(brief, np.diff(matrix.indptr))] *= .5
                return matrix

            left, right = attenuate_unknown(left), attenuate_unknown(right)
            if np.any(ask):
                cap = scale(early, ask)
                left, right = adjust(left, cap), adjust(right, cap)
            original = left + right
            if full:
                # Discount suffixes only on plain questions. Reward query topic words.
                delta = scale(lead_terms, .5 * medium) - scale(prominence, .3 * plain)
                left, right = adjust(left, delta), adjust(right, delta)
            total = left + right
            keep = ~(claim | fact | title)
            first[0], second[0] = scale(left, keep), scale(right, keep)
            routes = [adjust(scale(total, claim), modifier), scale(total, fact),
                      scale(total, title), scale(total, ask)]
        else:
            scope = np.log(np.clip(distinct, 5, 240) / 60)
            diversity = distinct / np.maximum(length, 1)
            blend = .6 * left + .4 * right
            routes = [scale(blend, 1 + .2 * scope),
                      scale(.9 * left + .1 * right, .3 + .7 * diversity),
                      adjust(.5 * left + .5 * right, modifier), blend.multiply(early)]
        # Factual questions use a passage-wide cue plus per-stem evidence.
        # The two kinds of evidence add, avoiding a multiplicative cross term.
        if self.variant != "baseline" and not query:
            cue = np.fromiter((bool(DEFINE.search(t)) for t in texts),
                              dtype=np.float32, count=len(texts))
            factual = routes[1]
            routes[1] = scale(factual, 1 + .4 * cue) + factual.multiply(
                .25 * prominence + .5 * lead_terms)
        if full:
            if query:
                routes.extend([scale(original, .4 * keyword),
                               scale(original, .75 * medium),
                               scale(original.multiply(repeated), .3 * plain)])
            else:
                routes.extend([blend.multiply(lead_terms), blend.multiply(spread),
                               blend.multiply(repeated)])
        else:
            routes.extend([sp.csr_matrix(stems.shape, dtype=np.float32)] * 3)
        # Tie short-text responses outside the stem channel. Only the
        # stem portion of the second response needs its own coordinates.
        for pos in (1, 2, 3):
            if query:
                first[pos] = first[pos] + second[pos]
            else:
                first[pos] = .4 * first[pos] + .6 * second[pos]
        out = sp.hstack(first + [second[0]] + extended + [chars, opening, focus, phrases]
                        + endings + routes, format="csr")
        out.eliminate_zeros()
        return out

    def preprocess(self, inputs, prompt=None, task=None, **kwargs):
        if task not in (None, "query", "document"):
            raise ValueError("Expected query or document")
        if prompt:
            inputs = self._prepend_prompt(inputs, prompt)
        return {"texts": inputs, "query": task == "query"}

    def forward(self, features, max_active_dims=None, **kwargs):
        x = self.transform(features["texts"], features["query"])
        if max_active_dims is not None:  # ST's optional top-k routine expects dense input.
            tensor = torch.from_numpy(x.toarray())
        else:
            coo = x.tocoo()
            ij = torch.from_numpy(np.stack((coo.row, coo.col)).astype(np.int64))
            tensor = torch.sparse_coo_tensor(ij, torch.from_numpy(coo.data), x.shape,
                                           check_invariants=True).coalesce()
        return {**features, "sentence_embedding": tensor}

    def save(self, output_path, *args, **kwargs):
        folder = Path(output_path)
        folder.mkdir(parents=True, exist_ok=True)
        self.write(folder / "static.npz")

    def write(self, path):
        with Path(path).open("wb") as file:
            np.savez_compressed(file, **self.resources, variant=self.variant,
                                max_length=self.max_seq_length)

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        variant = str(arrays.pop("variant"))
        max_length = int(arrays.pop("max_length"))
        return cls(arrays, variant, max_length)

    @classmethod
    def load(cls, model_name_or_path, subfolder="", **kwargs):
        return cls.read(Path(model_name_or_path) / subfolder / "static.npz")


class StaticSparseEncoder(SparseEncoder):
    """Adapt a dense model at construction, then discard it.

    teacher accepts a model ID, local directory, SentenceTransformer, or batch
    callable returning one vector per string. For a callable, implement the
    teacher's query prompting, tokenization and pooling there. An object providing encode_query
    can be used directly. For local SimLM or RACINE files pass a NativeEncoder.
    The optional variants compare the same frozen weights. Selecting auto
    prefers CUDA, then MPS, then CPU. All sparse inference uses the CPU.
    """

    def __init__(self, teacher, *, device="auto", batch_size=512, words=None,
                 revision=None, query_prefix=None, variant="compact", half=None):
        if isinstance(teacher, StaticLookup):
            lookup = teacher  # Restoring a saved model needs no teacher.
        else:
            if variant not in PROFILES:
                raise ValueError(f"Unknown variant {variant!r}, choose from {list(PROFILES)}")
            words = vocabulary() if words is None else list(words)
            if (not 2 <= len(words) <= 60_000 or len(words) != len(set(words)) or
                    any(w.lower() != w or not WORD.fullmatch(w) for w in words)):
                raise ValueError("Supply 2 to 60,000 unique lowercase tokens")
            if batch_size < 1:
                raise ValueError("batch_size must be positive")
            device = select_device(device)
            half = device != "cpu" if half is None else half
            if isinstance(teacher, (str, Path)):
                name = next((name for name, (repo, _) in TEACHERS.items()
                             if str(teacher) == repo), None)
                if name == "Nemotron":
                    if revision and revision != TEACHERS[name][1]:
                        raise ValueError("Use the pinned checkpoint or pass a query encoder")
                    path = download_teacher(name)
                    teacher = (NemotronMLX(path) if device == "mps" and half else
                               NemotronTorch(path, device, fp32=not half))
                elif name in ("RACINE", "SimLM"):
                    if revision and revision != TEACHERS[name][1]:
                        raise ValueError("Use the pinned checkpoint or pass a query encoder")
                    teacher = NativeEncoder(download_teacher(name), name, device, fp32=not half)
                else:
                    if name and not revision:
                        revision = TEACHERS[name][1]
                    teacher = SentenceTransformer(
                        str(teacher), device=device, revision=revision,
                        model_kwargs={"dtype": precision(device, not half, name)})
            arrays = _compile(teacher, words, query_prefix, batch_size, device)
            lookup = StaticLookup(arrays, variant)
        super().__init__(modules=[lookup], similarity_fn_name="dot", device="cpu")

    def encode_query(self, inputs, *args, as_csr=False, **kwargs):
        """Encode the query with weak expansion. Default to ST sparse tensors or request SciPy CSR."""
        if as_csr:
            if args or kwargs:
                raise TypeError("as_csr=True accepts raw text inputs only")
            texts = [inputs] if isinstance(inputs, str) else inputs
            return self[0].transform(texts, query=True)
        return super().encode_query(inputs, *args, **kwargs)

    def encode_document(self, inputs, *args, as_csr=False, **kwargs):
        """Expand document stems and apply length-dependent saturation."""
        if as_csr:
            if args or kwargs:
                raise TypeError("as_csr=True accepts raw text inputs only")
            texts = [inputs] if isinstance(inputs, str) else inputs
            return self[0].transform(texts, query=False)
        return super().encode_document(inputs, *args, **kwargs)

    def control(self, variant):
        """Reuse precisely the same dictionary and graph for an inference control."""
        return type(self)(StaticLookup(self[0].resources, variant, self[0].max_seq_length))

    def statistics(self):
        return self[0].statistics()

    def save_static(self, path):
        self[0].write(path)

    @classmethod
    def load_static(cls, path):
        return cls(StaticLookup.read(path))
