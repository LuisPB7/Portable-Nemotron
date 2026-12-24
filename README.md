# Portable-Nemotron

[StaticSparseEncoder](static_sparse.py) uses a frozen query encoder to build an English word-weight table and a directed expansion graph. The compact model then encodes queries and documents on CPU. [Method and NanoBEIR results](method_and_results.txt) describes the conversion and the original experiments. [experiment.py](experiment.py) reproduces that small benchmark.

## Full evaluation on G08

Choose the teacher from the repository root on the cluster. Each command submits a complete evaluation.

```bash
git pull --ff-only
sbatch evaluate.slurm          # Nemotron
sbatch evaluate_denseon.slurm # DenseOn
```

| Teacher | Compiled lookup | Summary | Log prefix |
| --- | --- | --- | --- |
| `nvidia/Nemotron-3-Embed-8B-BF16` | `runs/nemotron.npz` | `runs/portable/summary.json` | `portable` |
| `lightonai/DenseOn` | `runs/denseon.npz` | `runs/portable-denseon/summary.json` | `denseon` |

Both launchers use the same compact sparse model, evaluation protocol and G08 resources. The GPU job compiles the chosen teacher, then queues [the CPU job](evaluate_cpu.slurm) with an `afterok` dependency so the GPU is released before indexing. Both jobs use `hlt_phd` on `g08`. The first log, `<prefix>-compile-<jobid>.log`, prints the second job ID. Follow `<prefix>-<jobid>.log` for indexing progress and results.

The runs use separate environments, lookup tables, temporary indexes, results and logs. For comparable latency measurements, avoid running the two CPU jobs at the same time. To queue DenseOn behind an active Nemotron evaluation, use `sbatch --dependency=afterany:<cpu-job-id> evaluate_denseon.slurm` with the **CPU** job ID from the Nemotron compilation log.

- The default input is `$HOME/sae-scale/data`. Use `sbatch evaluate.slurm --data-root /path/to/sae-scale/data` to override it. The jobs only read the prepared data.
- The GPU job activates `myenv` from `$HOME/anaconda3`, uses its CUDA PyTorch, and installs [additional packages](requirements-g08.txt) into `.venv-g08` (Nemotron) or `.venv-g08-denseon` (DenseOn) with system packages visible. The first run needs access to PyPI and the selected pinned checkpoint on Hugging Face, or populated caches. Allow about 16 GB for Nemotron weights or 600 MB for DenseOn.
- The CPU job requests 32 physical cores and 160 GiB of RAM. Use **large, disk-backed local scratch**. The default is `$SLURM_TMPDIR`, falling back to Python's temporary directory (usually `/tmp`). Override with `--scratch /path/to/local/scratch`. Temporary files for one large collection can exceed 100 GB. The initial posting runs use 12 bytes per document nonzero. The merged files use about 8 bytes per quantized posting plus 8 per full-precision posting reachable by a query, with extra space needed during merging and compression. Actual usage depends on the corpus. Each collection's temporary index is released after evaluation.
- The jobs check for the required data files and run a tiny native PISA indexing and retrieval test before the expensive stages. If the cluster disallows submissions from compute nodes, use the CPU commands below after the lookup has been saved.

To test a single full collection first, use a separate results directory.

```bash
sbatch evaluate.slurm --collections scifact --output runs/scifact
```

Once the selected lookup and environment exist, resume or start CPU evaluation directly.

```bash
sbatch evaluate_cpu.slurm         # Nemotron
sbatch evaluate_cpu.slurm DenseOn # DenseOn
# Example subset with three timed passes and ten untimed warm-up queries
sbatch evaluate_cpu.slurm --collections msmarco_v1 --output runs/marco --warmup 10 --repeats 3
```

The default run resumes **at collection boundaries**. It checks the code and lookup hashes, input paths, sizes and modification times, host, timing settings and package versions. Use `--force` for new measurements. Use a distinct `--output` for custom selections. New tables have an adjacent `.npz.json` file with the teacher, pinned revision and checksum. Keep it with the table. Trusted legacy Nemotron tables without metadata still load. The Python CLI accepts `--teacher DenseOn` or `--teacher Nemotron` (default) for both preparation and evaluation.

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

Use the selected results directory (`runs/portable` or `runs/portable-denseon`).

- `summary.json` contains the teacher, revision, final means, benchmark results and individual collection records. Quality metrics are fractions in [0, 1]. Incomplete sets never receive a full BEIR mean.
- `<collection>/results.json` contains each completed collection's metrics, latency statistics, model hash and run settings.
- `<collection>/queries.jsonl` contains each QID, the exact top 10 PIDs, graded nDCG, reciprocal rank, encoding time and PISA search time.

To run the tests, use `python -m unittest discover -s tests -v` in the evaluation environment. Tests use tiny generated fixtures and do not download Nemotron. The native PISA check requires the Linux extension.
