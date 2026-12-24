# Portable-Nemotron

[StaticSparseEncoder](static_sparse.py) uses a frozen query encoder to build an English word-weight table and a directed expansion graph. The compact model then encodes queries and documents on CPU. [Method and NanoBEIR results](method_and_results.txt) describes the conversion and the original experiments. [experiment.py](experiment.py) reproduces that small benchmark.

## Full evaluation on G08

From the repository root on the cluster, run

```bash
git pull --ff-only
sbatch evaluate.slurm
```

This submits the whole run. The first job builds the lookup with one GPU, then queues [the CPU job](evaluate_cpu.slurm) with an `afterok` dependency so the GPU is released before indexing. Both jobs use `hlt_phd` on `g08`. The first log, `portable-compile-<jobid>.log`, prints the second job ID. Follow `portable-<jobid>.log` for indexing progress and results.

- The default input is `$HOME/sae-scale/data`. Use `sbatch evaluate.slurm --data-root /path/to/sae-scale/data` to override it. The jobs only read the prepared data.
- The GPU job activates `myenv` from `$HOME/anaconda3`, uses its CUDA PyTorch, and installs [additional packages](requirements-g08.txt) into `.venv-g08` with system packages visible. The first run needs access to PyPI and the pinned public Nemotron checkpoint on Hugging Face, or populated caches. Allow about 16 GB for the teacher weights.
- The CPU job requests 32 physical cores and 160 GiB of RAM. Use **large, disk-backed local scratch**. The default is `$SLURM_TMPDIR`, falling back to Python's temporary directory (usually `/tmp`). Override with `--scratch /path/to/local/scratch`. Temporary files for one large collection can exceed 100 GB. The initial posting runs use 12 bytes per document nonzero. The merged files use about 8 bytes per quantized posting plus 8 per full-precision posting reachable by a query, with extra space needed during merging and compression. Actual usage depends on the corpus. Each collection's temporary index is released after evaluation.
- The jobs check for the required data files and run a tiny native PISA indexing and retrieval test before the expensive stages. If the cluster disallows submissions from compute nodes, submit `sbatch evaluate_cpu.slurm` manually after the lookup has been saved.

To test a single full collection first, use a separate results directory.

```bash
sbatch evaluate.slurm --collections scifact --output runs/scifact
```

After `runs/nemotron.npz` and the environment exist, resume or start CPU evaluation directly.

```bash
sbatch evaluate_cpu.slurm
# Example subset with three timed passes and ten untimed warm-up queries
sbatch evaluate_cpu.slurm --collections msmarco_v1 --output runs/marco --warmup 10 --repeats 3
```

The default run resumes **at collection boundaries**. It checks the code and lookup hashes, input paths, sizes and modification times, host, timing settings and package versions. Use `--force` for new measurements. Use a different `--output` for concurrent runs or different selections. A supplied `--lookup` must be a trusted compact Nemotron table. The original NPZ format does not identify its teacher.

## Protocol

The default selection follows SAE-SCALE's public BEIR suite and MS MARCO passage v1. The 25 BEIR test corpora consist of 13 individual datasets and the 12 independent CQADupStack forums. MS MARCO uses the entire passage collection and the judged `dev_small` query list. It is processed once. The additional BEIR-15 mean includes its nDCG@10.

| Result | Definition |
| --- | --- |
| `beir_14.ndcg_10` | Macro mean of 14 benchmarks excluding MS MARCO. CQADupStack contributes one unweighted mean of 12 forum scores. |
| `beir_15.ndcg_10` | SAE-SCALE RQ1 macro mean including MS MARCO. |
| `msmarco_v1.mrr_10` | Mean reciprocal rank of the first passage with grade at least 1 among the first 10. |
| `latency_mean_ms` | Single-query PISA MaxScore search for 1,000 hits, using one thread. BEIR means weight benchmarks equally and pool the CQADupStack queries first. |
| `encode_mean_ms` | Separate wall time for one raw query passed to the static CSR encoder, averaged per collection. |

### Data and scoring

The loader reads trusted SAE-SCALE pickle files. Each `beir/<dataset>` or `beir/cqadupstack/<forum>` directory needs `documents.pkl`, `pids.pkl`, `queries.pkl`, `test_qids.pkl` and `qrels_test.pkl`. BEIR joins an optional `titles.pkl` title with the passage body. `msmarco_v1` uses `dev_small_qids.pkl` and `qrels_dev_small.pkl`, with passage bodies only, matching SAE-SCALE's BEIR preparation. Its linked `beir/msmarco` test mirror also works. No pretokenized tensors, model-specific prefixes, or training queries are needed.

The adapter uses `encode_query` and `encode_document` with `as_csr=True`. The original compact model's 2,048-token limit applies. Indexing partitions document contributions on disk by coordinate. Exact FP32 scoring reads all postings of every active query term without quantization. It retains the best 11 positive scores to allow removal of identical query and document IDs on BEIR before the cutoff. MS MARCO uses independent ID spaces and keeps equal IDs. Ties use original passage row order. Queries without matches contribute zero. Graded nDCG uses linear positive gains with logarithmic discounts.

The PISA index includes the entire document vocabulary. Both sides use rounded positive impacts at scale 1,000 and `block_simdbp` compression. The timer surrounds a single prepared-query `retriever.transform` call including its result construction. It excludes encoding, quantization, DataFrame preparation, index building and warm-up. Defaults match SAE-SCALE with no warm-up and one measured pass. Empty queries count as zero milliseconds. Per-query times are averaged across repeats before computing the sample standard deviation and percentiles.

## Outputs

- `runs/portable/summary.json` contains the final means, benchmark results and individual collection records. Quality metrics are fractions in [0, 1]. Incomplete sets never receive a full BEIR mean.
- `runs/portable/<collection>/results.json` contains each completed collection's metrics, latency statistics, model hash and run settings.
- `runs/portable/<collection>/queries.jsonl` contains each QID, the exact top 10 PIDs, graded nDCG, reciprocal rank, encoding time and PISA search time.

To run the tests, use `python -m unittest discover -s tests -v` in the evaluation environment. Tests use tiny generated fixtures and do not download Nemotron. The native PISA check requires the Linux extension.
