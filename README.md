# Elastic-Rank-LM

Research code for the ElastoSLM MSc thesis: **one trained network that can run at many sizes** (elastic or
nested models), moving from structured pruning (Elastoformer) to low-rank factorisation (FlexRank), first
on vision transformers and then on language models.

This README is the entry point. It explains what is in the repository, which documents to read and in what
order, where the project stands, and how to run an experiment on the two clusters we use.

Last updated: 2026-12-03.

---

## 1. The project in five sentences

1. **Elastoformer** (our group's earlier work, `Elastoformer/`) builds a ladder of smaller models from one
   pretrained ViT by structured pruning. Each level is grown from the one below with the shared weights frozen.
2. **FlexRank** (`FlexRank/`, third-party) does the same with **low-rank factorisation**. Every linear layer
   becomes `W ≈ V·U`, a smaller model is a prefix of the rank axis, and all sizes are trained jointly.
3. **Track 1, ViT (experiments E0-E10, DAS-6 cluster):** does joint nested training beat frozen-prefix
   growth? Does rank beat pruning at equal parameters? Is per-layer (DP) allocation worth it? Then port the
   result to language models (GPT-2 → Llama-class).
4. **Track 2, spectral (experiments S0-S4, hipster cluster):** can a better factorisation than SVD/DataSVD
   make FlexRank's nested LLMs smaller at equal quality? The candidates are DCT bandwidth, and a shared
   residual rotation plus narrowing of the residual width. The track is gated by cheap offline diagnostics
   before anything is trained.
5. Every run is recorded in [EXP-JOURNAL.md](EXP-JOURNAL.md) and interpreted in
   [INSIGHTS-AND-ANALYSIS.md](INSIGHTS-AND-ANALYSIS.md). Nothing is claimed that is not in a finished run's
   log.

## 2. Read in this order

| # | Document | What you get from it | Time |
|---|---|---|---|
| 1 | This README | Map of the repo, how to run things | 15 min |
| 2 | [INSIGHTS-AND-ANALYSIS.md](INSIGHTS-AND-ANALYSIS.md) | What has been measured on the ViT track and what it means | 20 min |
| 3 | [EXP-JOURNAL.md](EXP-JOURNAL.md): Index, Decision log, then the entries S0, S0b, S0c | The status of every experiment, decisions with dates, the latest spectral results | 30 min |
| 4 | [ELASTOFORMER_IMPLEMENTATION_PLAN.md](ELASTOFORMER_IMPLEMENTATION_PLAN.md) | The ViT/LM plan (E0-E10, F1-F4): code map (§1), design (§2), every experiment with its pass/fail criterion (§5) | 45 min |
| 5 | [spectral/paper_plan.md](spectral/paper_plan.md) → [spectral/implementation_plan.md](spectral/implementation_plan.md) | The spectral track: literature, hypotheses H0-H5 and gates (§6), phases and job list | 45 min |
| 6 | [elastoformer_flexrank_brainstorm.md](elastoformer_flexrank_brainstorm.md), [spectral/brainstorm.md](spectral/brainstorm.md) | Background reasoning behind both plans | optional |
| 7 | `project/` (thesis proposal) and `related papers/` (PDFs) | Thesis framing and the papers we reproduce or compare against. **Not in git**: ask your supervisor for a copy | optional |

## 3. Where the project stands (2026-12-03)

**ViT track (DAS-6).** Done: E0-E3, E4a pilot, E5, E6. Key results (single seed, pilot scale; details in
INSIGHTS §1-2):
- The published Elastoformer ladder reproduces within 0.3 pp (E1).
- Joint nested training beats the corrected frozen-prefix baseline by +9.5 pp (CR 0.8) and +12.9 pp
  (CR 0.5) on average. The top level is 0.5-1.2 pp worse (E4a).
- Low rank beats pruning at matched parameters: untrained (E2), and trained (E6, +30 to +37 pp at 19 M
  parameters).
- DP per-layer allocation is undecided until trained (E5).
- Open items: E5b, E4a follow-ups, E4b (full ImageNet), the Jetson measurements (E7), and the LM track
  (E8-E10). The ordered list is under "Next steps" at the end of the journal.

**Spectral track (hipster).**
- **S0:** the DCT/Haar idea is dead. Pretrained weights show no frequency compaction, with or without
  re-ordering.
- **S0b:** width alone (slicing in a shared basis) loses to DataSVD. Narrowing the residual and then
  factorising wins 2-4% at low budgets, and much more on GQA k/v projections.
- **S0c (done 2026-12-03):** with one residual width for the whole network and rank allocated across layers,
  narrowing adds nothing: within ±1.6% of DataSVD at low budgets and worse above. S0b's gain was really a
  budget-reallocation effect. Global rank allocation alone lowers DataSVD's error by 28-41% on TinyLlama,
  so that is the baseline any new factorisation must beat. **Idea A is stopped.** The next option is
  idea B (spectral patches on a trained FlexRank checkpoint), still to be decided.

## 4. Repository map

| Path | What it is | Ours? |
|---|---|---|
| `Elastoformer/` | ViT/CNN elastic pruning. Entry points: `main.py` (frozen-prefix ladder, the paper's method), `train_nested.py` (joint nested training, pruning or rank axis), `eval_fronts.py` (E2), `eval_prune_dp.py` (E5) | Yes (our group) |
| `Elastoformer/models/sliced_vit.py` | `SlicedViT`: one model that runs any ladder level by slicing (tested equal to the physically pruned model) | Added in this project |
| `Elastoformer/utils/` | `budget.py` (DP budget fill), `flexrank_bridge.py` (FlexRank layers inside the ViT), `nested_metadata.py`, `prune_utils.py`, `partial_freezing.py` | Mixed |
| `Elastoformer/tools/` | `audit_pruning.py` (E0), `eval_checkpoints.py` (E1), `bench_kernels.py` (E3) | Added |
| `Elastoformer/tests/` | `test_sliced_equivalence.py` | Added |
| `FlexRank/flexrank/` | FlexRank core library: `ODLinear`, SVD/DataSVD, GAR, Gram collection, DP profile search. Needs Python ≥ 3.11 for its own tests | Third-party (vendored) |
| `FlexRank/flextrain/` | FlexRank's Hydra + HF Trainer pipeline for LMs (E8-E10, S2) | Third-party |
| `Maestro-LoD/`, `nested-subspace-networks/` | Reference implementations (Maestro ordered dropout, ICML'24; Nested Subspace Networks, ICLR'26). Not on the execution path | Third-party |
| `spectral/` | Spectral track: `diagnostics.py` (S0), `diagnostics_shared.py` (S0b), `diagnostics_global.py` (S0c), plus the plans | Yes |
| `slurm/` | DAS-6 jobs (E-experiments): `common.sh` (environment), `sync.sh` (push code), `e*_run.sbatch`, `submit_*.sh` | Yes |
| `slurm/hipster/` | hipster jobs (S-experiments): `common.sh`, `sync.sh`, `s0*_*.sbatch` | Yes |
| `outputs/` | Local smoke-test outputs and one-off helper scripts (git-ignored, may not exist in your clone) | — |
| `EXP-JOURNAL.md`, `INSIGHTS-AND-ANALYSIS.md` | The record of runs and their interpretation | Yes |

Each third-party folder keeps its own README and licence. Cite the original papers (links in those READMEs)
when you use them.

## 5. Setting up

### 5.1 Accounts and access
You need your own accounts on **DAS-6** (`fs2.das6.science.uva.nl`, ViT/LM track) and/or **hipster**
(`hipster.science.uva.nl`, UvA FNWI, spectral track); ask your supervisor. Add SSH host aliases `das6` and
`hipster` to `~/.ssh/config`. The sync scripts expect a running ssh-agent. On Windows with Git Bash:

```bash
eval "$(ssh-agent -a ~/.ssh/agent.sock)" && ssh-add ~/.ssh/id_rsa      # once per login session
export SSH_AUTH_SOCK=$HOME/.ssh/agent.sock
```

### 5.2 Paths you must change
The scripts were written for user `skalra`. Before your first job, update these files for your own account:
- `slurm/common.sh` and `slurm/sync.sh` (DAS-6): `EROOT` (now `/var/scratch/skalra/elastoSLM`), the conda
  env path `PYENV`, the miniconda path, the ssh target.
- `slurm/hipster/common.sh` (hipster): uses `/home/$USER/...` and `/scratch/$USER/...`. Only the conda env
  name `my_env` and the miniconda path may need changing.

### 5.3 Python environments
| Where | Env | Versions | Used by |
|---|---|---|---|
| DAS-6 | conda prefix env (here `/var/scratch/skalra/prune_llm`) | Python 3.10, torch 2.7.0+cu126, transformers 4.28.0, torch-pruning 1.6.1 | `Elastoformer/` jobs. See `Elastoformer/requirements.txt` |
| hipster | conda `my_env` | Python 3.9, torch 2.8.0+cu128, transformers 4.57.x, datasets | `spectral/` (keep these scripts Python 3.9 compatible) |
| LM training (E8+, S2) | to be built | Python ≥ 3.11, transformers 4.57.5 (`FlexRank/requirements.txt`) | `FlexRank/flextrain` |
| Laptop | e.g. conda `elastoformer` (Python 3.10, CPU) | — | CPU smoke tests with `--dummy` (tiny model, random data) |

Rules: never `pip install` into a shared env from a job. On DAS-6 extra packages go to
`$EROOT/pylibs` (already on `PYTHONPATH`).

### 5.4 Data and models
- **ImageNet-1k (DAS-6):** `/var/scratch/dchabal/quokka/data/imagenet` (`train/`, `val/` class folders).
  The base ViT is DeiT-B (`facebook/deit-base-patch16-224`).
- **Published Elastoformer ladders (DeiT-B, CR 0.4/0.6/0.8):** download with `slurm/dl_checkpoints.sbatch`
  into `$EROOT/checkpoints`.
- **LMs and text (hipster):** GPT-2, TinyLlama-1.1B and wikitext-2-raw are in the HF cache
  (`$HF_HOME = /home/$USER/elasticrank/hf_cache`). Compute nodes run with `HF_HUB_OFFLINE=1`, so download
  new models beforehand. Llama-3.2-1B is gated: you need an HF token with access.

## 6. Running an experiment (the workflow)

Every experiment follows the same seven steps. The **experiment ID** (E4a, S0c, …) comes from the plan.

1. **Read its plan section and pass/fail rule** (E-experiments: implementation plan §5; S-experiments:
   `spectral/implementation_plan.md` and the journal entry of the previous S-step). Write the rule into the
   journal *before* the run.
2. **Code + a self-test or smoke test.** Every script has a quick mode: `--selftest` (spectral), `--dummy`
   or a smoke stage at the top of the batch script (ViT). Long jobs are chained behind a smoke job with
   `--dependency=afterok:<smoke id>`.
3. **Commit.** A run from uncommitted code does not count. The sync scripts stamp the commit into `GIT_SHA`
   (`-dirty` if the tree is not clean), and every run directory records it.
4. **Sync** from Git Bash on your laptop: `slurm/sync.sh` (DAS-6) or `slurm/hipster/sync.sh` (hipster).
5. **Submit** on the cluster from the repo root with `sbatch` (examples below). Record the job IDs in the
   journal entry (status `QUEUED`/`RUNNING`).
6. **Read the results** from the run directory: `runs/<EXP>_<date>_<sha>/`, with `summary.md`,
   `records.jsonl`/`results.json` and `config.json`. The Slurm log is in `jobs/<name>-<jobid>.out`.
7. **Record** the result, interpretation and decision in the journal (and in INSIGHTS for ViT results).
   Fill in numbers only from the files. Then commit.

### 6.1 Example: spectral track on hipster
```bash
# laptop (Git Bash), repo root
git commit -am "..."            # step 3
slurm/hipster/sync.sh           # step 4 -> /home/$USER/elasticrank/repo

# hipster login node
ssh hipster
cd ~/elasticrank/repo
sinfo -p capacity; squeue -p capacity -t PD | wc -l             # look at the load first
S=$(sbatch --parsable slurm/hipster/s0c_smoke_cpu.sbatch)       # CPU smoke (self-test + small run)
sbatch --dependency=afterok:$S slurm/hipster/s0c_gpu.sbatch     # the real run, only if the smoke passes
squeue -u $USER
# results: ~/elasticrank/runs/S0c_<model>_<date>_<sha>/summary.md
```
Earlier steps are run the same way: `s0_diag_cpu.sbatch gpt2`, `s0_diag_gpu.sbatch <hf model> --layer-stride 2`,
`s0b_gpu.sbatch`.

### 6.2 Example: ViT track on DAS-6
```bash
slurm/sync.sh                                         # laptop -> /var/scratch/<user>/elastoSLM/repo
ssh das6 && cd /var/scratch/<user>/elastoSLM/repo
sbatch slurm/env_check.sbatch                          # once: module + env + GPU visible
sbatch slurm/e2_run.sbatch                             # E2: training-free fronts (has its own smoke stage)
sbatch --export=ALL,ARM=JKD,CR=0.8 slurm/e4a_run.sbatch  # one E4a arm (arms: F, Fc, J, JKD)
bash slurm/submit_e4a.sh                               # GPU smoke, then all E4a arms behind it
sbatch --export=ALL,RCAP=0.5,CR=0.8 slurm/e6_run.sbatch  # E6 rank-axis run
# results: /var/scratch/<user>/elastoSLM/runs/<EXP>_<date>_<sha>/
```
Each `e*.sbatch` header says what it runs, the expected time and its arguments. Read it before submitting.

### 6.3 Local checks (no cluster)
```bash
python spectral/diagnostics_global.py --selftest           # needs torch; synthetic, seconds
cd Elastoformer && python -m pytest tests -q                # SlicedViT equals the pruned models (tiny configs, CPU;
                                                            # needs the Elastoformer env with torch-pruning)
```

## 7. Cluster rules (short version, enforced in every script)

Both clusters are shared, so these rules apply to every job.

| | DAS-6 (small, dedicated) | hipster (large, multi-tenant) |
|---|---|---|
| Jobs | `sbatch` only. Never python/training/tests on the login node | same. Short `ls`/`git`/`squeue` on the login node is fine; downloads and data processing go in a job |
| GPUs | `defq`: node205 2×A40, node206 1×A40, node207 1×A10, node208 2×A10. One job owns a node. Single-GPU work → 1-GPU nodes; evals `--exclude=node205` | `capacity` = L4 24 GB, 16 CPUs/GPU, also CPU-only jobs; `performance` = RTX 6000 Ada 48 GB, 32 CPUs/GPU. **Never `--exclusive`** |
| CPU-only | `fatq` (node201-203) | `capacity` without `--gres` |
| Memory | never `--mem` | never `--mem` |
| Time | `--time` = 2× a pessimistic estimate (≤ 150 h) | 2× pessimistic (≤ 7 days) |
| CUDA | `module load cuda12.x/toolkit/12.x` matching the env's torch, then check `torch.cuda.is_available()` (in `slurm/common.sh`) | `module load cuda/12.9.1` + check (in `slurm/hipster/common.sh`) |
| Storage | `/var/scratch/<user>` for everything big (not wiped) | `/home/<user>/elasticrank` for repo, caches, results and logs (200 GB shared by all your projects). `/scratch/<user>` **only for checkpoints**: it is wiped every few weeks |
| Habits | `squeue`/`sinfo` before submitting; chain with `afterok`; cancel what you no longer need | same, plus no duplicate jobs to hold a queue place; smoke-test before multi-GPU jobs |

A job that holds a GPU but sees none (`torch.cuda.is_available()` is False) is a missing module, not a
broken node: the `common.sh` scripts exit with code 4 in that case.

## 8. Conventions

- **Experiment IDs:** E0-E10 and F1-F4 for the ViT/LM plan, S0-S4 for the spectral plan. Re-runs get a
  suffix (`E4a-r2`). Each run gets one journal entry, using the template in the journal.
- **Run directories:** `runs/<EXP>_<YYYYMMDD>_<gitsha>[_HHMMSS]/`, created by `run_dir` in `common.sh`.
  They hold `git_sha.txt` and `slurm_job.txt`, and on DAS-6 also `pip_freeze.txt` and `gpus.txt`.
- **Statuses:** `PLANNED → READY → QUEUED/RUNNING → DONE | FAILED | ABANDONED`.
- **Decisions** go in the journal's Decision log with date, evidence and who decided.
- **Line endings:** Slurm rejects CRLF scripts. The sync scripts convert them, so edit freely on Windows.

## 9. If you start today: suggested first week

1. Read §2 above (one day).
2. Get cluster access, change the paths in §5.2, and run `slurm/env_check.sbatch` (DAS-6) or a hipster
   job's `--selftest` path.
3. Reproduce one finished result end to end to learn the workflow. Cheapest options: S0b on hipster
   (8 min on one L4; compare with the S0b journal entry) or E1 on DAS-6 (≤ 1 GPU-h; compare with E1).
4. Pick up the next open item:
   - Spectral track: idea A is stopped (S0c); next is idea B or closing the track (journal S0c, Decision log).
   - ViT track: "Next steps" at the end of the journal (E5b first).
