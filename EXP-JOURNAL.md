# Experiment Journal — ElastoFormer × FlexRank

Plan: [ELASTOFORMER_IMPLEMENTATION_PLAN.md](ELASTOFORMER_IMPLEMENTATION_PLAN.md) (section numbers below refer to it).

Rules
- Statuses: `PLANNED` → `READY` (code + config done, awaiting approval/resources) → `RUNNING` → `DONE` | `FAILED` | `ABANDONED`.
- Fill **Result / Metrics** only from `results.json` or logs of a finished run. Never from memory or expectation.
- GPU jobs run on DAS-6 only, after access + output directory are provided and the job is approved (plan §10).
- One entry per run. Re-runs get a suffix (`E4a-r2`). Superseded entries stay, with a pointer to the newer one.
- Record the exact commit. Uncommitted code is not a valid run.

---

## Index

| ID | Title | Status | Depends on | Where | Est. GPU-h | Last update |
|---|---|---|---|---|---|---|
| E0 | Env build + CPU audit of pruning metadata / rebuild path | DONE | I-0, I-1 | DAS-6 fatq (CPU) | 0 | 2026-10-08 |
| E1 | Reproduce Table 1 from published ckpts + nestedness audit | DONE (2026-10-13) | E0 | DAS-6 defq GPU | ≤1 | 2026-10-08 |
| E2 | Training-free fronts: pruning vs rank, DP, r_max, additive error | DONE (2026-10-13) | I-2, I-3, E1 | DAS-6 defq GPU | 3–5 | 2026-10-08 |
| E3 | B=1 kernel microbenchmark | DONE (2026-10-13) | I-0 | DAS-6 defq GPU | ≤0.5 | 2026-10-08 |
| E4a | Frozen-prefix vs joint nested sampling (pilot) | DONE (2026-10-14): J beats F at CR 0.5/0.8 | E0, I-4, I-5, I-6 | DAS-6 defq GPU | ~7 runs × 2–4 | 2026-10-08 |
| E4b | Frozen-prefix vs joint nested sampling (full ImageNet) | PLANNED | E4a | DAS-6 | 40–60 | 2026-10-06 |
| E5 | DP per-layer ratio search, pruning axis | DONE (2026-10-14): fill works; training-free test uninformative | E2, I-7, E4a | DAS-6 defq GPU | 3–6 | 2026-10-08 |
| E6 | Rank-axis ViT, joint FlexRank training, capped r_max | DONE (L2-L4); L1 infeasible | E2, E3, E4a, I-8 | DAS-6 defq GPU | 3 × 3–5 | 2026-10-08 |
| E7 | Axis fork on Jetson (measured latency) | PLANNED | E4–E6, I-9 | Jetson | 0 (device) | 2026-10-06 |
| E8 | FlexRank LM reproduction: GPT-2 → Llama-3.2-1B | PLANNED | I-0(b), I-10 | DAS-6 | 3 → 120 | 2026-10-06 |
| E9 | LM diagnostics: additive error, TTFT/TPOT, KV reuse | PLANNED | E8 | DAS-6 | 3–6 | 2026-10-06 |
| E10 | Scalarization / non-convexity probe (RQ1 gate) | PLANNED | E8 | DAS-6 | 10–20 | 2026-10-06 |
| S0 | Spectral diagnostics: SVD vs DCT / Haar / KLT at equal bits, no training | DONE (2026-11-15): DCT gate failed; KLT upper bound positive | — | hipster capacity (CPU) + performance (1 GPU) | ≤4 | 2026-11-13 |
| S0b | Spectral diagnostics, shared absorbable residual rotation, held-out error | DONE (2026-11-17): rule not met (GPT-2 9/24, TinyLlama 22/42); width alone loses, shared rank wins at low budget | S0 | hipster capacity, 1 x L4 | ≤2 | 2026-12-03 |
| S0c | One global residual width + rank allocated across layers (fixes S0b's per-layer rho and capped grid) | DONE (2026-12-03): gate FAIL; residual narrowing adds nothing once ranks are allocated globally | S0b | hipster capacity, 1 x L4 | ≤1 | 2026-12-03 |
| F1 | Final ViT fronts | PLANNED | E4b, E5, E6 | DAS-6 | TBD | 2026-10-06 |
| F2 | Final edge deployment | PLANNED | E7 | Jetson | 0 | 2026-10-06 |
| F3 | Final LM fronts | PLANNED | E8–E10 | DAS-6 | TBD | 2026-10-06 |
| F4 | Final serving properties (switch, KV reuse, memory) | PLANNED | E9 | DAS-6 / Jetson | TBD | 2026-10-06 |

## Decision log

| Date | Decision | Based on | By |
|---|---|---|---|
| 2026-10-06 | Brainstorm's geometric per-round schedule is replaced by the linear cumulative schedule (plan §1.4 C1) | code (main.py:404) + paper Table 1 FLOPs | analysis, to confirm in E0 |
| 2026-10-08 | Model is **DeiT-B** (`facebook/deit-base-patch16-224`); ViT-B (google) dropped. Resolves plan C6 | user | user |
| 2026-10-08 | Schedule is **linear** (C1 confirmed on real DeiT-B): embed/FFN cumulative pruned fraction within 0.1% of CR·(i+1)/N, geometric off by up to 15% | E0 | analysis |
| 2026-10-08 | Head **count is 12 at every level**; head *size* varies (CR0.8: 12/23/33/43/53/64). Virtual slicing therefore needs a per-level head size, not per-head index sets | E0 | analysis |
| 2026-10-08 | Local env = `elastoformer` (option C); DAS-6 env = shared `/var/scratch/skalra/prune_llm` (already has the pins). Extra pkgs go to `/var/scratch/skalra/elastoSLM/pylibs`, never into the shared env | user + E0 | user |
| 2026-10-08 | GPU nodes node205-208 fully held by another user's 4×15-day jobs (started ~2026-10-06, ~13 d left). Rule from user: GPU-needing jobs are never run on CPU nodes; queue behind and wait. Only CPU-only work (E0, downloads) runs on `fatq` | user | user |
| 2026-10-08 | **Finding C12:** `update_vit_weights_global` fills only shell×shell and core×core blocks of each rebuilt weight matrix. Off-diagonal blocks (shell rows × core cols and vice versa) keep random init (only 64-68% of a rebuilt FFN matrix equals the pretrained slice, tiny-model test). Joint training starts from the full pretrained matrices, so an unmodified F arm vs J would not be a fair init comparison. E4a therefore runs F-faithful (paper) AND F-corrected (all blocks, cls/pos from pretrained slice; `slice_state_dict`) | tests/test_sliced_equivalence.py | analysis |
| 2026-10-08 | I-5 done: `models/sliced_vit.py` (SlicedViT) equals physically sized models at every level (max logit diff < 6e-7, two configs, CPU) | tests/test_sliced_equivalence.py | analysis |
| 2026-10-09 | DAS-6 rule: one job owns a whole node (`#SBATCH --exclusive` in every batch script). Loader: persistent workers + prefetch 4; mixup moved to GPU; data-wait % logged per run (`data_wait_frac`). Workers raised to 32 for E4a/E6 on the exclusive node. Node probe 27711 (RAM vs SSD, NFS vs local speed) pending: local staging is NOT enabled until it reports | user + analysis | user |
| 2026-10-13 | GPU results count only after the cuda12.1 module + prune_llm env. Earlier runs that show device cpu are CPU runs and are not GPU results. | job logs | analysis |
| 2026-10-13 | No rank-vs-pruning claim until budgets are matched (E5 fix) and a matched E4a pruning arm exists. | E6 vs E1 comparison | analysis |
| 2026-10-13 | E6 level 1 (3.6 M) declared infeasible for the rank axis at fixed residual width: fixed parts use ~1.55 M and minimum widths still exceed the budget. | train_nested build_rank_levels (reached_total > target) | analysis |
| 2026-10-13 | DP budget fill (utils/budget.py) added to E5 and E6 profile construction; E5 rerun queued to verify on GPU. | E5 under-spend | analysis |
| 2026-10-13 | slice_state_dict moves index tensors to the weights' device (fixes corrected-init on GPU). Verify with the smoke test before the E4a arms count. | smoke 27750 traceback | analysis |
| 2026-10-14 | Smoke 27786 passed (both F arms and both joint arms, rc=0): the corrected-init device fix works on GPU. | job 27786 | analysis |
| 2026-10-14 | E4a pilot: joint nested training (J) beats the corrected frozen-prefix arm (Fc) by +9.5 pp mean at CR 0.8 and +12.9 pp at CR 0.5. The strict pre-registered criteria are NOT met: at CR 0.8 L1 is -1.0 pp (both at chance) and L4 is -0.5 pp; at CR 0.5 L4 is -1.2 pp vs Fc. The gain is concentrated at the small and middle levels; the top level is equal or slightly better for frozen-prefix. Report as supported, with that exception. | E4a results | analysis |
| 2026-10-14 | F-faithful is not a usable baseline: its top level reaches only 14.6% (CR 0.8) and 27.3% (CR 0.5) because off-diagonal blocks and cls/pos are random (C12). Use Fc as the baseline in all claims; report F-faithful only as the published pipeline. | E4a results | analysis |
| 2026-10-14 | KD (JKD) beats CE (J) at CR 0.8: +1.7 pp mean, +1.9 pp at the top level. KD costs 1.5x wall time (3.9 h vs 2.5 h) because of the teacher forward. | E4a results | analysis |
| 2026-10-14 | Rank vs pruning at similar budgets (E6 vs E4a JKD, both 10% subset, 40 level-epochs, KD, uniform sampler): rank leads by +30 to +37 pp at 19 M and +4.5 to +6.4 pp at 46 M. Both collapse at 3.6 M. Single seed; confirm identical hyper-parameters before using it in a paper. | E4a JKD vs E6 | analysis |
| 2026-10-14 | E5 rerun: budget fill closes the parameter gap (<0.01% at all 10 level/CR points). Training-free top-1 is at chance for levels 1-4 (0.1-0.4%), so DP vs uniform cannot be decided without training. DP lowers validation loss at all 10 points but wins top-1 only at level 5. The pre-registered rule (+1 pp at >=3 of the lowest 4 levels) is not met, and not testable. Next: train DP profiles (E5b). | E5 results | analysis |
| 2026-11-13 | Spectral track (S-experiments) runs on **hipster**, not DAS-6. Layout: `/home/skalra/elasticrank/{repo,runs,hf_cache}` (backed up); `/scratch/skalra/elasticrank/checkpoints` only for checkpoints (scratch is wiped every few weeks, not backed up), env `my_env`, no `--exclusive`, scripts in `slurm/hipster/`. Llama-3.2-1B is gated and not cached there, so S0 uses TinyLlama-1.1B as the Llama-architecture model | user + hipster probe | user |
| 2026-12-03 | Spectral idea A (rank × width / rank × bandwidth) stopped: S0 (DCT) and S0c (one shared residual width, global rank allocation) both fail their gates. Global rank allocation alone lowers DataSVD's layer error 28-41% (TinyLlama) vs uniform, so any new factorisation must be compared against DataSVD + allocation | S0, S0b, S0c | analysis (pre-registered rule) |
| — | Frozen baseline variant for E4: faithful / corrected / both. E0 shows cls/pos are NOT carried into rebuilt levels (F arm "faithful" inherits that) | E0 | user |

---

## Entry template (copy for every run)

```markdown
### <EXP-ID> — <short title>
- **Status:** PLANNED | READY | RUNNING | DONE | FAILED | ABANDONED
- **Date:** started YYYY-MM-DD · finished YYYY-MM-DD
- **Hypothesis:**
- **Code/config commit:** `<sha>` (branch `<branch>`), config file: `<path>`
- **Command:**
  ```bash
  <exact command / sbatch line>
  ```
- **Hardware:** <local CPU | DAS-6 node/partition, GPU type × count>, wall-clock: <h>, GPU-h: <measured>
- **Dataset:** <name, split, subset list file + hash, calib list file + hash>
- **Settings:** <model, CR, N, axis, sampler, loss, epochs/steps, LR, batch, seed(s), r_max, profiles>
- **Result:** <one-paragraph factual summary>
- **Metrics:**
  | Level / profile | Params | MACs | Top-1 / PPL | Notes |
  |---|---|---|---|---|
- **Logs/checkpoint paths:** `<REMOTE_ROOT>/elastorank/runs/<run-dir>/` (logs/, ckpt/, results.json), wandb: <url>
- **What worked:**
- **What failed:**
- **Interpretation:**
- **Decision:**
- **Next experiment:**
```

---

## Entries

### E0 — Env build + CPU audit of the pruning-metadata / rebuild path
- **Status:** DONE
- **Date:** 2026-10-08 (job 27676, ~4 min on node201)
- **Hypothesis:** H0.1 cumulative keep fraction per level is linear. H0.2 level keep sets are strictly nested. H0.3 head-dim
  pruning removes the same number of dims per head. H0.4 (expected to be rejected) rebuilt Level-2 carries pretrained
  `cls_token`/`position_embeddings`. Also: flexrank core imports/tests pass in the Elastoformer env (py3.10 + shim).
- **Code/config commit:** `beab276-dirty` (uncommitted: `Elastoformer/utils/nested_metadata.py`, `tools/audit_pruning.py`, `slurm/*`)
- **Command:** `sbatch slurm/e0_audit.sbatch` (pytest on FlexRank/flexrank/tests, then `tools/audit_pruning.py --model_name facebook/deit-base-patch16-224 --pruning_ratio {0.4,0.6,0.8} --pruning_steps 5`)
- **Hardware:** DAS-6 node201 (fatq, CPU only), 16 CPUs. Env `/var/scratch/skalra/prune_llm` (py3.10.18, torch 2.7.0+cu126, transformers 4.28.0, torch-pruning 1.6.x, timm 1.0.26)
- **Dataset:** none (L1 importance; random `example_inputs`)
- **Settings:** DeiT-B, CR {0.4, 0.6, 0.8}, N=5, L1, `prune_head_dims=True`, `round_to=1`
- **Result:** All four hypotheses answered. H0.1 true (linear). H0.2 true. H0.3 true. H0.4 rejected as predicted: not carried over.
- **Metrics:**
  | Check | CR 0.4 | CR 0.6 | CR 0.8 |
  |---|---|---|---|
  | H0.1 max abs err vs linear (embed / qkv / ffn) | 0.001 / 0.014 / 0.0003 | 0.001 / 0.015 / 0.0003 | 0.0008 / 0.0125 / 0.0003 |
  | H0.1 max abs err vs geometric (embed / qkv / ffn) | 0.025 / 0.014 / 0.025 | 0.066 / 0.057 / 0.067 | 0.154 / 0.147 / 0.154 |
  | H0.2 nested / disjoint violations | 0 / 0 | 0 / 0 | 0 / 0 |
  | H0.3 per-head uniform, Q=K=V indices | yes | yes | yes |
  | Head count at every level | 12 | 12 | 12 |
  | Head size, Level 1 (core) → Level 6 | 38,43,48,53,58,64 | 25,33,40,48,56,64 | 12,23,33,43,53,64 |
  | Core dims Level-1 (embed/qkv/ffn) | 460/456/1843 | 307/300/1228 | 153/144/614 |
  | H0.4 rebuilt Level-2 `cls_token` cosine vs pretrained slice | 0.10 | 0.05 | 0.12 |
  | H0.4 rebuilt Level-2 `position_embeddings` cosine | ≈0.003 | 0.0016 | −0.0003 |
  | Rebuilt patch-proj & classifier vs pretrained slice | identical | identical | identical |
  | Metadata MB: pruned weight values / int64 indices | 12.7 / 6.0 | 26.9 / 5.4 | 46.3 / 4.8 |
  flexrank core tests under py3.10 + StrEnum shim: **44 passed, 1 skipped** (perf test, needs `RUN_PERF_TESTS=1`).
- **Logs/checkpoint paths:** `/var/scratch/skalra/elastoSLM/runs/E0_20261008_beab276-dirty/` (audit_*.json, logs/)
- **What worked:** audit script and pytest in the shared env; all outputs reproducible from the run dir.
- **What failed:** first submission (27675) died on `set -u` with an unset `PYTHONPATH`; fixed in `slurm/common.sh`.
- **Interpretation:** (1) Brainstorm's geometric schedule is wrong for the code; linear it is. (2) Nestedness holds by
  construction, so virtual slicing is valid. (3) Constant head count + uniform per-head pruning means level k only needs
  `head_size_k`. (4) `cls_token`/`position_embeddings` are fresh random tensors in every rebuilt level (max abs diff ≈ 6.2,
  larger than the pretrained values' scale), so the frozen-prefix ladder is NOT a weight-sharing slice for these tensors.
  (5) Pruned-weight metadata is 5–46 MB per CR, not ~1 MB.
  Unverified: whether *trained* published checkpoints later learned usable pos/cls (E1 checks this directly).
- **Decision:** I-5 uses per-level `head_size` slicing. E4 F-arm: needs the user's call on faithful vs corrected (A11).
- **Next experiment:** E1 (running).

### E1 — Reproduce Elastoformer Table 1 from published checkpoints + nestedness audit
- **Status:** DONE (2026-10-13)
- **Date:** queued 2026-10-08 as job 27682 (defq, 1 GPU, 4 h limit, all three CRs sequentially). CPU jobs 27678-27680 were cancelled after ~52 min on the user's rule that GPU-needing work is never run on CPU nodes; their partial output is not used.
- **Hypothesis:** Published Level-1…6 checkpoints reproduce Table 1 Top-1 within ±0.3 pp (CR=0.8 targets: 51.19 /
  64.14 / 69.97 / 72.46 / 73.61 / 74.65; CR=0.6: 72.45 / 74.22 / 75.26 / 75.79 / 76.09 / 76.41; CR=0.4: 79.95 / 80.13 /
  80.24 / 80.35 / 80.20 / 80.13; base 81.74). Encoder Linear/LN weights are exactly nested across levels. Classifier
  (and probably pos/cls) are not.
- **Code/config commit:** `beab276-dirty` (`Elastoformer/tools/eval_checkpoints.py`, `slurm/e1_eval.sbatch`)
- **Command:** `sbatch slurm/e1_gpu.sbatch`
- **Hardware:** DAS-6 defq, 1 GPU (A40/A10, whichever frees first); node205-208 currently held by another user's jobs
- **Dataset:** ImageNet-1k val (50k)
- **Settings:** DeiT-B, checkpoints from the SURFdrive release downloaded to `/var/scratch/skalra/elastoSLM/checkpoints/deitb_cr{0.4,0.6,0.8}` (job 27674, 18 files, SHA256SUMS.txt); eval transform resize 256 / crop 224, bicubic
- **Result:** All 18 levels reproduce Table 1 within 0.30 pp, all slightly below the paper (median -0.2 pp). FLOPs match exactly. Passes the +/-0.3 pp criterion; worst case CR 0.8 L2 63.84 vs 64.14. Source: E1_20261012_c600c2f-dirty_112151/results.json (complete). The untagged E1_20261012_c600c2f-dirty folder is an incomplete copy (CR 0.8 L6 missing). Nestedness by value containment: patch-embed, Q and FFN weights = 1.00 across levels; cls_token = 0.00 and position embeddings ~0.00, so they are not carried across levels (confirms C3 on the published checkpoints). Eval throughput ~200 img/s.
- **Metrics:** Top-1/Top-5, params, MACs per level; per-tensor nestedness deltas
- **Logs/checkpoint paths:** —
- **What worked:** Eval pipeline reproduces the published numbers and the FLOPs exactly. Checkpoints load strictly into the rebuilt architecture.
- **What failed:** First attempt (job 27712) failed: CUDA not visible inside the job (fixed by the cuda12.1 module, see slurm/common.sh).
- **Interpretation:** The released checkpoints match Table 1 with a small, consistent negative offset of about 0.2 pp, most likely an eval-transform detail (not verified). Encoder weights are nested by value; the position/cls embedding is not.
- **Decision:** Accept E1 as the reference reproduction within tolerance. Report the ~0.2 pp offset in any paper comparison.
- **Next experiment:** E2 (done), E4a frozen-arm reference.

### E2 — Training-free Pareto fronts: pruning vs rank, uniform vs DP, r_max, additive error
- **Status:** DONE (2026-10-13)
- **Date:** queued 2026-10-08
- **Hypothesis:** Full-rank SVD/DataSVD reproduces base accuracy (S1). DataSVD ≥ SVD and DP ≥ uniform at matched params.
  Additive-error Spearman ρ at ViT-B is reported (no prior expectation beyond FlexRank's 4-layer MNIST check).
- **Code/config commit:** `beab276-dirty` (`Elastoformer/eval_fronts.py`, `utils/flexrank_bridge.py`, `utils/nested_metadata.py`, `slurm/e2_run.sbatch`). CPU-tested on a tiny ViT: S1 full-rank DataSVD == base (max logit diff 1.2e-6), analytic params == actual.
- **Command:** `sbatch slurm/e2_run.sbatch` → `python eval_fronts.py --out $RD --crs 0.4 0.6 0.8 --N 5 --calib_n 4096 --probe_n 1024 --val_n 10000 --prune_full_val --decomps svd datasvd --caps 1.0 0.5 0.3 --profiles uniform dp --dp_cuts 12 --dp_min_p 0.02 --n_random 30`
- **Hardware:** DAS-6 defq, 1 GPU
- **Dataset:** ImageNet-1k train (4,096 random-image calib set, seed 0, index list saved next to the cached fp16 tensor in `/var/scratch/skalra/elastoSLM/data_lists/`; first 1,024 used for DP probing and the additive check) + val (fixed class-balanced 10k subset for the rank arm; full 50k for the pruning ladders)
- **Settings:** prune: L1, CR {0.4,0.6,0.8}, N=5, no FT. Rank: 72 encoder Linears, {SVD, DataSVD} × {uniform, DP} ×
  r_max/min(m,n) {1.0, 0.5, 0.3}; 30 random profiles for the additive-error check
- **Result:** Job 27748 completed on GPU. Untrained pruning ladders: top-1 0.1-7% at every level below the full model (81.73%). Untrained rank, capped, DataSVD: cap 1.0 81.5% at 73.0 M; cap 0.5 79.6% at 54.7 M; cap 0.3 66.4% at 36.1 M (SVD at cap 0.3: 54.4%). S1: top-1 81.74 = base, but max abs logit diff 0.0099 (planned threshold 1e-3 not met; top-1 identical, likely TF32 on GPU, not verified). S4: analytic params 86,567,656 = actual. Additive-error check (30 random profiles, 1,024 probe images): Spearman 0.09, Kendall 0.07.
- **Metrics:** Top-1 vs params/MACs/storage; calib loss; ρ, τ
- **Logs/checkpoint paths:** —
- **What worked:** Clean no-consolidation baseline for both axes. DataSVD beats SVD at every capped budget (+12 pp at cap 0.3).
- **What failed:** Additive-error assumption not supported at ViT-B scale (rho ~0.1). The S1 logit-difference check misses its 1e-3 threshold.
- **Interpretation:** Without training, pruning collapses below ~70% of parameters, while DataSVD low-rank degrades gracefully down to cap ~0.5. DP and uniform allocation show no consistent advantage here. The additive check is noisy (probe losses differ by small amounts), so treat rho as indicative only.
- **Decision:** Keep DataSVD as the rank decomposition. Treat the DP allocation as unvalidated (RQ5 open). Re-run S1 with TF32 disabled before paper numbers. Increase probe size for the additive check.
- **Next experiment:** E6 (trained rank, done). E9 additive re-check with more probe images.

### E3 — B=1 kernel microbenchmark (datacenter proxy)
- **Status:** DONE (2026-10-13)
- **Date:** queued 2026-10-08
- **Hypothesis:** For ViT-B prefill shapes, two-GEMM low-rank beats matched-param dense-pruned only below
  r/min ≈ 0.3–0.4. For LM decode shapes, latency tracks bytes read.
- **Code/config commit:** `beab276-dirty` (`Elastoformer/tools/bench_kernels.py`, `slurm/e3_bench.sbatch`); CPU-checked that ODLinear SLICED/GAR constructions work and GAR == masked forward (8e-6)
- **Command:** `sbatch slurm/e3_bench.sbatch`
- **Hardware:** DAS-6 defq, 1 GPU (A40 or A10; record which: it changes the crossover)
- **Dataset:** synthetic tensors
- **Settings:** shapes per plan §5 E3; dense / dense-pruned / sliced / GAR / materialised; fp16, bf16; CUDA graphs on/off
- **Result:** Job 27747, A40, fp16, CUDA graphs on/off. Single token (M=1, CUDA graphs): two-GEMM low-rank is faster than dense for ranks up to ~0.5 on large shapes. 2048x8192: dense 79.9 us; low-rank r=0.3 42.0 us, r=0.5 54.3 us, full rank 103.4 us. 8192x2048: dense 75.8 us; low-rank 41.0 / 60.4 / 108.5 us. Parameter-matched dense pruning equals low-rank (2048x8192 r=0.3: 41.0 vs 42.0 us). GAR beats the two-GEMM at full rank (90-93 vs 103-108 us). Prefill (M=197, no graphs): low-rank is 1.2-1.5x slower than dense at r=0.3-0.5 for 768x3072. Small 2048x512 is launch-bound (~20 us floor).
- **Metrics:** median/p90 latency, crossover rank
- **Logs/checkpoint paths:** —
- **What worked:** Single-token low-rank beats dense for large shapes at ranks up to ~0.5, the bandwidth-bound regime that the brainstorm expected to favour low rank.
- **What failed:** Not measured on Jetson (edge). One run per cell, noise ~2-3 us. Small shapes are dominated by launch overhead.
- **Interpretation:** Contrary to the brainstorm's B=1 concern, low rank helps decode on A40 at moderate ranks. But parameter-matched dense pruning is as fast, so on speed alone the rank axis does not beat structured pruning here.
- **Decision:** Use the CUDA-graph rows for kernel comparisons. Edge claims need the Jetson measurement (E7).
- **Next experiment:** E7 on Jetson before any edge claim.

### E4a — Frozen-prefix vs joint nested sampling (pilot, pruning axis)
- **Status:** DONE (2026-10-14). Smoke 27786 passed; all 7 arms (27787-27793) finished.
- **Date:** queued 2026-10-08; run 2026-10-13/14
- **Hypothesis:** At matched compute, joint nested sampling (J) beats frozen-prefix growth (F). At CR=0.8: ≥ +2.0 pp
  mean Top-1 over levels and no level worse than −0.5 pp. At CR=0.5: J ≥ F − 0.3 pp everywhere. KD ≥ CE.
- **Code/config commit:** `4713f65-dirty` (run dirs carry this SHA). Code: `Elastoformer/train_nested.py`, `models/sliced_vit.py`, `main.py` flags `--train_subset/--corrected_init/--eval_every/--results_dir`, `slurm/e4_smoke.sbatch`, `slurm/e4a_run.sbatch`, `slurm/submit_e4a.sh`
- **Command:** `slurm/submit_e4a.sh` (smoke 27786, then arms 27787-27793 afterok). F/Fc: `main.py … --pruning_steps 3 --core_epochs 10 --epochs 10 --train_subset 0.1` (Fc adds `--corrected_init`). J/JKD: `train_nested.py … --sampler uniform --loss ce|kd --total_level_epochs 40 --batch_size 128 --warmup_epochs 1`
- **Hardware:** DAS-6, exclusive nodes. J/JKD on 2×A40 (J 559 img/s, JKD 367 img/s); F arms on A10 nodes.
- **Dataset:** 10% class-balanced ImageNet-1k train subset (seed 0, list saved), full 50k val
- **Settings:** 7 runs: F-faithful, F-corrected (Fc, C12) and J at CR 0.5 and 0.8, plus JKD at CR 0.8. N=3 (4 levels); 1 seed; pretrained DeiT-B init; same L1 index sets; AdamW lr 5e-5, fp16 AMP, mixup/cutmix; hyper-parameters copied from the README recipe, not tuned for either arm.
- **Result (val top-1 %, 50k; levels L1 / L2 / L3 / L4):**

| CR | Level params (M) | F (faithful) | Fc (corrected) | J (CE) | JKD (KD) |
|---|---|---|---|---|---|
| 0.8 | 3.64 / 19.05 / 46.54 / 86.57 | 1.52 / 6.10 / 10.76 / 14.58 (mean 8.24) | 1.50 / 8.42 / 55.16 / 80.21 (mean 36.32) | 0.47 / 30.99 / 71.93 / 79.71 (mean 45.78) | 0.74 / 33.67 / 73.82 / 81.59 (mean 47.46) |
| 0.5 | 22.05 / 38.64 / 60.22 / 86.57 | 16.31 / 19.85 / 23.81 / 27.32 (mean 21.82) | 16.54 / 50.62 / 75.10 / 80.80 (mean 55.77) | 49.75 / 69.31 / 76.16 / 79.57 (mean 68.70) | not run |

  J − Fc, CR 0.8: −1.03 / +22.57 / +16.77 / −0.50 (mean +9.46). JKD − Fc, CR 0.8: −0.76 / +25.25 / +18.66 / +1.38 (mean +11.14). J − Fc, CR 0.5: +33.21 / +18.69 / +1.06 / −1.23 (mean +12.93). JKD − J, CR 0.8: +0.27 / +2.68 / +1.89 / +1.88 (mean +1.68). Base DeiT-B 81.80. Sampler coverage is uniform (about 10,000 steps per level).
  Wall time: J 2.5 h (CR 0.8) and 2.6 h (CR 0.5); JKD 3.9 h; F arms about 5.3 h.
- **Metrics:** Top-1 per level, mean over levels, img/s, data wait (3.6-5.4%, so GPU-bound), sampler coverage.
- **Logs/checkpoint paths:** `/var/scratch/skalra/elastoSLM/runs/E4a_{F,Fc,J}_cr{0.5,0.8}_20261013_4713f65-dirty`, `…/E4a_JKD_cr0.8_…`; Slurm logs `runs/E4a_27787..27793.out`. Checkpoints in each `ckpt/`.
- **What worked:** The whole pipeline ran end to end. Joint training learns levels that frozen-prefix cannot: at CR 0.8, L2 is 31-34% (J/JKD) against 8.4% (Fc), and at CR 0.5, L1 is 49.8% against 16.5%. KD adds +1.7 pp mean.
- **What failed:** (1) The strict pre-registered criteria are not met (see Decision log): L1 at CR 0.8 and L4 at CR 0.5 miss. (2) L1 at CR 0.8 (3.6 M) does not train in any arm (J loss stays near 6.85, close to ln 1000; top-1 0.5-1.5%). (3) F-faithful is crippled at the top level (14.6% / 27.3%).
- **Interpretation:** Frozen-prefix growth trains each shell once and then never revisits the shared core, so smaller levels are stuck with what was learned early; joint sampling keeps every level adapting. The cost is a small drop at the full model (−0.5 to −1.2 pp vs Fc), plausibly because J spends only a quarter of its steps on L4 while Fc's last stage trains L4 alone (not tested). At CR 0.5 the L3 gap is small (+1.1 pp), so the advantage shrinks when levels are close in size. Caveats: one seed, 10% data, hyper-parameters not tuned for either arm, F arms use a different pipeline (`main.py`) and A10 GPUs, so "matched compute" is by epochs, not measured FLOPs.
- **Decision:** Treat J ≫ Fc as supported on the pruning axis, with the top-level exception noted. Do not run E4b yet (needs approval): first decide how to fix the L4 gap and the L1 collapse, since those change the E4b recipe. Use Fc, not F-faithful, as the baseline everywhere.
- **Next experiment:** E4a follow-up: weighted or sandwich sampler (more steps on L4), a higher-lr or longer L1 test, JKD at CR 0.5; then E4b.

### E4b — Frozen-prefix vs joint nested sampling (full ImageNet-1k)
- **Status:** PLANNED
- **Date:** —
- **Hypothesis:** E4a's ordering holds at full scale with N=5.
- **Code/config commit:** —
- **Command:** as E4a without `--train_subset`, `--pruning_steps 5 --core_epochs 5 --epochs 5`
- **Hardware:** DAS-6, multi-GPU
- **Dataset:** ImageNet-1k full train/val
- **Settings:** CR {0.5, 0.8} (+0.4 if budget allows); arms F, best-of-{J, J+KD}; 2 seeds at CR 0.8
- **Result:** —
- **Metrics:** as E4a, plus comparison to the published 50-epochs/stage ladder (E1)
- **Logs/checkpoint paths:** —
- **What worked:** —
- **What failed:** —
- **Interpretation:** —
- **Decision:** —
- **Next experiment:** E5, E6

### E5 — DP per-layer ratio search for the pruning axis
- **Status:** DONE (2026-10-14), rerun 27785 with budget fill. The 2026-10-12 run (27749) stays as the record of the unfixed version.
- **Date:** queued 2026-10-08; rerun 2026-10-13
- **Hypothesis:** DP-allocated internal-dim ratios beat the uniform linear schedule at matched params (≥ +1.0 pp
  training-free at ≥3 of the lowest 4 levels; ≥ +0.5 pp after training). Activation-aware importance ≥ L1.
- **Code/config commit:** `4713f65-dirty` (`Elastoformer/eval_prune_dp.py`, `utils/budget.py`, `slurm/e5_run.sbatch`). FlexRank's DP is reused unchanged by wrapping each prunable width group as an `ODLayer` (24 groups: 12 FFN + 12 attention head-dim widths; residual width E fixed per ladder level).
- **Command:** `sbatch slurm/e5_run.sbatch` → `python eval_prune_dp.py --crs 0.8 0.6 --N 5 --calib_n 4096 --probe_n 1024 --val_n 10000 --dp_cuts 12 --dp_min_p 0.05`. Importance is group-L1 only; the activation-aware variant (A4) is not implemented.
- **Hardware:** DAS-6, A10. Profiling took 7.5 min per CR.
- **Dataset:** calibration 4,096, probe 1,024, evaluation 10,000 images
- **Settings:** CR 0.8 and 0.6, N=5 targets (5 levels); residual width per ladder level; internal dims (FFN intermediate, QKV head-dims) per layer
- **Result (training-free top-1 %, 10k val; uniform and DP use the same per-layer ranking; tp-ladder is the published schedule):**

| CR | Level | Budget = DP params (M) | Uniform | DP | tp-ladder | Loss uniform → DP |
|---|---|---|---|---|---|---|
| 0.8 | 1 | 3.64 | 0.10 | 0.10 | 0.10 | 6.946 → 6.943 |
| 0.8 | 2 | 11.56 | 0.10 | 0.10 | 0.10 | 7.020 → 6.931 |
| 0.8 | 3 | 23.73 | 0.10 | 0.12 | 0.09 | 6.982 → 6.932 |
| 0.8 | 4 | 40.20 | 0.24 | 0.10 | 0.32 | 7.055 → 6.979 |
| 0.8 | 5 | 61.00 | 0.65 | 1.52 | 0.85 | 6.941 → 6.585 |
| 0.6 | 1 | 14.12 | 0.09 | 0.10 | 0.09 | 6.994 → 6.936 |
| 0.6 | 2 | 23.73 | 0.10 | 0.12 | 0.09 | 6.982 → 6.932 |
| 0.6 | 3 | 35.52 | 0.15 | 0.11 | 0.14 | 7.020 → 6.951 |
| 0.6 | 4 | 50.02 | 0.27 | 0.15 | 0.38 | 7.146 → 7.080 |
| 0.6 | 5 | 67.00 | 1.15 | 2.88 | 1.40 | 6.837 → 6.468 |

- **Metrics:** Top-1 and loss per level at matched params (untrained). Trained comparison not run.
- **Logs/checkpoint paths:** `runs/E5_20261013_4713f65-dirty/results_e5.json`, Slurm log `runs/E5_27785.out`
- **What worked:** Budget fill closes the gap: DP params differ from the budget by <0.01% at all 10 points (before: 37 M of 61 M). Uniform and tp-ladder agree within noise (sanity check holds).
- **What failed:** Nothing crashed. The test is uninformative: untrained pruning is at chance for levels 1-4 (0.1-0.4%; chance is 0.1%), so top-1 cannot rank allocations there. Only level 5 is above chance, and DP is better there (1.52 vs 0.65, 2.88 vs 1.15), but both are still ≤3%.
- **Interpretation:** DP lowers the validation loss at all 10 points, which suggests a less damaging allocation, but all losses are near ln 1000 (6.91), so this is weak evidence. DP profiles are extreme: some layers keep full FFN width (3072) while others are cut to width 1 (CR 0.8 L1: eight of twelve FFN widths at 1). Such profiles may be harder to train than the uniform ladder, so training-free loss is not a safe proxy.
- **Decision:** Hypothesis not supported and not testable training-free. Run the trained test (E5b): DP profiles trained with the E4a JKD recipe against JKD uniform. Needs approval.
- **Next experiment:** E5b (see Next steps).

### E6 — Rank-axis ViT with joint FlexRank training and capped r_max
- **Status:** DONE for L2-L4 (full runs 2026-10-12/13); L1 declared INFEASIBLE at fixed residual width (2026-10-13 decision)
- **Date:** queued 2026-10-08
- **Hypothesis:** At matched params, nested low-rank (DataSVD + DP + KD, joint) beats the best pruning-axis joint
  model at ≥4/6 levels, with stored params ≤ 1.0× dense at r_max=0.5.
- **Code/config commit:** `beab276-dirty` (`train_nested.py --axis rank`, `utils/flexrank_bridge.py`, `slurm/e6_run.sbatch`); CPU smoke on tiny ViT passes for both axes
- **Command:** `torchrun … train_nested.py --axis rank --decomp datasvd --r_max <0.5|1.0> --profiles dp --loss kd …`
- **Hardware:** DAS-6
- **Dataset:** as E4a
- **Settings:** r_cap {1.0, 0.5, 0.3} of min(in,out); DataSVD (4,096 calib images, Gram matrices); DP over 72 encoder Linears (12 cuts, min_p 0.02, 1,024 probe images); uniform sampler; KD from the frozen dense DeiT-B (kl=1). Params follow FlexRank's GAR accounting; stored params are reported separately. With r_cap<1 the top mode cannot reproduce the dense model
- **Result:** Wall time 6.2-10.0 h per run (within 14 h limits); data wait 3-4%, so GPU-bound. Top-1 per level (val 50k), params M: r_cap 1.0: L1 10.96 (3.56), L2 64.11 (18.8), L3 78.29 (45.1), L4 81.17 (86.6; base 81.74). r_cap 0.5: L1 11.38 (3.63), L2 68.65 (18.7), L3 80.19 (46.4), L4 80.77 (54.7). r_cap 0.3: L1 12.55 (3.61), L2 70.65 (19.0), L3 78.76 (36.1), L4 78.76 (36.1). Top mode at r_cap 0.3 equals L3 because the cap limits the model to 36.1 M.
- **Metrics:** Top-1 per level; stored MB; params; MACs; predicted latency (E3)
- **Logs/checkpoint paths:** —
- **What worked:** Joint nested low-rank training works. The full capped rank keeps 81.2% (base 81.7%). At 45 M it reaches 78-80%, against ~72% for the E1 pruning ladder at 39-59 M. Training adds about +12 pp over untrained rank at cap 0.3 (66.4% at 36 M in E2 -> 78.8% trained).
- **What failed:** Smallest level (3.6 M) collapses to 11-13%. Cause: the rank model keeps residual width 768, so its fixed parts (classifier 0.77 M, patch embedding ~0.6 M, layer norms) use ~1.55 M of the 3.6 M budget; with every width at its minimum it is still over budget (train_nested now reports reached_total > target_total). At cap 0.3 the top mode duplicates L3 (both 36.1 M).
- **Interpretation:** Rank training is strong at mid and large budgets. L1 is not a fair point for the rank axis; it compares a fixed-width model against a pruning ladder that also shrinks the residual width. Comparison with E1 is not like-for-like (training budget, data, KD).
- **Decision:** Do not rerun E6 for L2-L4: the budget gaps there were <= 2% and the budget fill changes little. Drop L1 from rank-axis comparisons, or compare at >= 10 M. Do not claim rank beats pruning until the matched E4a pruning arm exists.
- **Next experiment:** Matched E4a J arm (pruning, same recipe) as the like-for-like baseline for E6 at 19 M and 45 M.

### E7 — Axis fork on Jetson (measured latency)
- **Status:** PLANNED
- **Date:** —
- **Hypothesis:** Permuted contiguous pruning gives the lower B=1 latency per level. Rank/GAR is competitive only at
  aggressive levels. Both switch in ≈0 ms vs the paper's 50.4 ms.
- **Code/config commit:** — (needs I-9)
- **Command:** `python tools/bench_latency.py --ckpt <…> --device orin --trials 50 --warmup 10`
- **Hardware:** Jetson Orin / Nano (access TBD, not DAS-6)
- **Dataset:** synthetic inputs (latency); accuracy taken from E4–E6
- **Settings:** fp16, B=1; candidates: permuted pruning, rank-GAR, hybrid
- **Result:** —
- **Metrics:** per-level latency (median/p90), switch latency, peak memory, storage
- **Logs/checkpoint paths:** —
- **What worked:** —
- **What failed:** —
- **Interpretation:** —
- **Decision:** —
- **Next experiment:** F1/F2

### E8 — FlexRank LM reproduction: GPT-2 → Llama-3.2-1B
- **Status:** PLANNED
- **Date:** —
- **Hypothesis:** The released `flextrain` pipeline reproduces FlexRank's published LM front within ±3% PPL per budget
  (record the target numbers from `related papers/FlexRank.pdf` here **before** running).
- **Code/config commit:** — (FlexRank as-is; I-10 scripts for DAS-6)
- **Command:** `bash scripts/flexrank_nlp.sh model=gpt2 dataset=finewebedu_10bt_gpt2 steps=1000 …` (BASE_DIR → run dir)
- **Hardware:** DAS-6, multi-GPU
- **Dataset:** FineWeb-Edu sample-10BT (streaming), seq len 1024
- **Settings:** DataSVD, DP, ce=0/kl=1, PredefinedModels sampler, lm_head excluded; pilot 1000 steps → full 6000 → Llama-1B
- **Result:** —
- **Metrics:** PPL per profile; lm-eval commonsense; params with and without lm_head
- **Logs/checkpoint paths:** —
- **What worked:** —
- **What failed:** —
- **Interpretation:** —
- **Decision:** —
- **Next experiment:** E9, E10

### E9 — LM diagnostics: additive error at 1B, TTFT/TPOT, KV-cache reuse
- **Status:** PLANNED
- **Date:** —
- **Hypothesis:** Additive-error ρ is lower at 1B than at ViT-B. TPOT scales with active params, TTFT with FLOPs.
  A KV cache built at profile A is reusable at an adjacent profile B with < 1% ΔPPL.
- **Code/config commit:** —
- **Command:** TBD (eval scripts on E8 checkpoints)
- **Hardware:** DAS-6, 1 GPU
- **Dataset:** FineWeb-Edu held-out
- **Settings:** 30 random profiles (ρ); B=1 generate (TTFT/TPOT); A→B cache reuse for adjacent and distant profiles
- **Result:** —
- **Metrics:** ρ, τ; TTFT, TPOT, peak memory; ΔPPL
- **Logs/checkpoint paths:** —
- **What worked:** —
- **What failed:** —
- **Interpretation:** —
- **Decision:** —
- **Next experiment:** A10 / F3 / F4

### E10 — Scalarization / non-convexity probe (thesis RQ1 gate)
- **Status:** PLANNED
- **Date:** —
- **Hypothesis:** Open. Either the per-budget front under weighted-sum training shows a non-convex region at aggressive
  budgets (Stage B justified), or it is convex (pivot to RQ3/RQ4).
- **Code/config commit:** —
- **Command:** 4–5 × `flexrank_nlp.sh … steps=1000` with different per-budget sampling weights (mechanism TBD in I-10)
- **Hardware:** DAS-6
- **Dataset:** FineWeb-Edu
- **Settings:** GPT-2; α ∈ {uniform, small-heavy, large-heavy, 2 mixed}
- **Result:** —
- **Metrics:** per-budget PPL; hypervolume; convex-hull gap
- **Logs/checkpoint paths:** —
- **What worked:** —
- **What failed:** —
- **Interpretation:** —
- **Decision:** —
- **Next experiment:** thesis Stage B or pivot

### S0 — Spectral diagnostics: can a fixed transform beat SVD / DataSVD at equal bits?
- **Status:** DONE (2026-11-15): gate failed for DCT / Haar; KLT upper bound positive
- **Date:** submitted 2026-11-13
- **Hypothesis:** H0/H1 of [spectral/paper_plan.md](spectral/paper_plan.md) §6. After alignment (seriation or KLT), a transform-domain representation has lower Gram-weighted error than DataSVD at equal stored bits, and beats the Gaussian null. Expected for the raw DCT: no.
- **Code/config commit:** `ccf4de9` (branch `main`), script `spectral/diagnostics.py`
- **Command:**
  ```bash
  slurm/hipster/sync.sh        # local, Git Bash
  # on hipster, in /home/skalra/elasticrank/repo
  sbatch slurm/hipster/s0_diag_cpu.sbatch gpt2                                              # job 391354
  sbatch slurm/hipster/s0_diag_gpu.sbatch TinyLlama/TinyLlama-1.1B-Chat-v1.0 --layer-stride 2   # job 391355
  ```
- **Hardware:** hipster. 391354: capacity, 16 CPUs, 48 GB, no GPU, limit 4 h. 391355: performance, 1 × RTX 6000 Ada, 32 CPUs, limit 8 h.
- **Dataset:** wikitext-2-raw-v1 train, first 128 × 512 tokens, for the input Gram matrices.
- **Settings:** budgets 0.05–0.7 of dense fp16 bits (index bits counted); bases spatial, dct, dct_perm, haar_perm, klt; methods block, geom, topk, topk_data, rankband (kappa 0.4–1.0), plus SVD, DataSVD and a Gaussian null. GPT-2: all 48 linear layers. TinyLlama: every second block (11 blocks × 7 layers).
- **Result (2026-11-15, both jobs COMPLETED, 8.5 min CPU and 7.9 min GPU):** the gate fails for every fixed transform: 0 of 30 cells (GPT-2) and 0 of 48 (TinyLlama) beat DataSVD. The per-layer KLT basis beats DataSVD everywhere, but its rotations are not counted in the budget.
- **Metrics (mean relative Gram-weighted error over layers; lower is better):**
  | Method | GPT-2 b=0.10 | GPT-2 b=0.30 | TinyLlama b=0.10 | TinyLlama b=0.30 |
  |---|---|---|---|---|
  | SVD | 0.410 | 0.250 | 0.460 | 0.288 |
  | DataSVD | 0.244 | 0.124 | 0.276 | 0.138 |
  | DCT low-frequency block (raw / after seriation) | 0.873 / 0.859 | 0.670 / 0.655 | 0.878 / 0.877 | 0.664 / 0.668 |
  | DCT rank × bandwidth, best kappa | 0.410 (kappa = 1, i.e. SVD) | 0.246 | 0.453 | 0.283 |
  | KLT block (dense slice in the rotated basis; basis not counted) | 0.152 | 0.076 | 0.139 | 0.066 |
  | KLT rank × bandwidth, best kappa (basis not counted) | 0.168 | 0.080 | 0.167 | 0.074 |
- **What worked:** pipeline, self-test, offline run on both partitions. Sanity checks hold on real weights: SVD is identical in every orthonormal basis; KLT rank-band at kappa = 1 equals DataSVD.
- **What failed:** H0 and H1 for the DCT. Plain error of a DCT block equals 1 − budget on every layer (max deviation 0.025), the same as a Gaussian matrix; DCT top-k equals the Gaussian null (0.743 vs 0.749 at b=0.10, GPT-2). Seriation changes nothing. In 749 of 750 (layer, budget) cases the best DCT bandwidth is the full one.
- **Interpretation:** pretrained weights have no DCT or Haar compaction, with or without re-ordering, so the DCT framing is dropped (the plan's kill test). The useful structure is in the activations: in the data basis, a dense slice roughly halves DataSVD's error, and it beats rank-within-band, so width is the stronger axis there. This is an upper bound: per-layer rotations cost m² + n² parameters unless shared or absorbed, and FFN hidden units cannot be rotated at all.
- **Limits:** error measured on the same 65k tokens used for the Gram matrices (in-sample); one calibration set; TinyLlama at every second block; reconstruction error only, no perplexity; kappa grid stops at 0.4, where the optimum sits at low budgets.
- **Logs/checkpoint paths:** `/home/skalra/elasticrank/runs/s0_diag_{cpu,gpu}-<jobid>.out`; run dirs `/home/skalra/elasticrank/runs/S0_<model>_<date>_ccf4de9/` (`records.jsonl`, `summary.md`, `config.json`).
- **What worked:** synthetic self-test on the hipster login node (transform orthonormality, SVD invariance under change of basis, DataSVD optimality) passes; models and data prefetched.
- **Decision:** no-go for the DCT variant of idea A. Do not build Phase 1 as written. Next is S0b: the same diagnostic with a shared residual rotation, honest basis cost and held-out error.
- **Next experiment:** S0b (shared-basis, held-out), then S1 perplexity fronts for the surviving variant.

### S0b — Spectral diagnostics with a shared residual rotation and held-out error
- **Status:** DONE (job 394793 COMPLETED 2026-11-17 09:20, 7.6 min on hipster-cn013, rc 0). Analysed 2026-12-03.
- **Date:** submitted 2026-11-16 · finished 2026-11-17
- **Hypothesis:** S0 found that per-layer data-basis slices halve DataSVD's error but charged nothing for the rotations. If ONE pooled rotation of the residual stream (absorbable for RMSNorm models) plus unit selection on the free sides (MLP hidden units, head dims) plus least-squares compensation of dropped inputs still beats DataSVD on HELD-OUT tokens at equal stored parameters, the rank × width direction is alive. If not, it is dead.
- **Code/config commit:** `2a0a69b` (branch `main`), script `spectral/diagnostics_shared.py`, job `slurm/hipster/s0b_gpu.sbatch`
- **Command:**
  ```bash
  slurm/hipster/sync.sh                                     # local, Git Bash
  # on hipster, from /home/skalra/elasticrank/repo
  sbatch slurm/hipster/s0b_gpu.sbatch                       # job 394793: GPT-2, then TinyLlama-1.1B (every 2nd block)
  ```
- **Hardware:** hipster `capacity`, 1 × L4 24 GB, 16 CPUs, limit 4 h (2x a 2 h pessimistic estimate), no `--mem`, no `--exclusive`; CUDA module `cuda/12.9.1`.
- **Dataset:** fit on wikitext-2-raw train (128 × 512 tokens), held-out on wikitext-2-raw validation (64 × 512 tokens).
- **Settings:** budgets 0.05–0.7 of dense parameters; residual-side kept fraction 0.05–1.0 (10 values), free-side kept fraction 0.1–1.0 (6 values); transforms: shared (pooled PCA of readers' inputs and writers' outputs), native (coordinates ranked by variance, no rotation), own (per-layer PCA, upper bound); rank variants at residual fraction 0.4 and 0.7. Candidate chosen by TRAIN error, TEST error reported.
- **Result:** the pre-registered rule is not met as written. Cells where a shared (absorbable) method beats DataSVD on held-out error: GPT-2 9 of 24, TinyLlama 22 of 42. The pattern is the same in both models: wins at budgets ≤ 0.10-0.20, losses at ≥ 0.30. The winner is almost always `shared_rank` (narrow the residual side, then Gram-weighted rank), not width.
- **Metrics (mean relative held-out error over layers, ALL types):**
  | Method | GPT-2 b=0.05 | b=0.10 | b=0.30 | b=0.70 | TinyLlama b=0.05 | b=0.10 | b=0.30 | b=0.70 |
  |---|---|---|---|---|---|---|---|---|
  | DataSVD | 0.314 | 0.255 | 0.135 | 0.028 | 0.372 | 0.299 | 0.159 | 0.037 |
  | shared_rank | 0.306 | 0.251 | 0.142 | 0.068 | 0.345 | 0.275 | 0.153 | 0.071 |
  | shared_sel (width × units) | 0.336 | 0.299 | 0.178 | 0.072 | 0.369 | 0.340 | 0.183 | 0.090 |
  | shared_slice (width only) | 0.368 | 0.368 | 0.199 | 0.126 | 0.417 | 0.417 | 0.215 | 0.133 |
  | own_sel (per-layer PCA, not absorbable) | 0.276 | 0.239 | 0.107 | 0.046 | 0.296 | 0.270 | 0.121 | 0.062 |
  - Per layer (records.jsonl, analysed 2026-12-03): median shared_rank / DataSVD error ratio is 0.96-0.98 at b ≤ 0.10 (a 2-4% gain), about 1.0 at 0.20, 1.02-1.05 at 0.30. The TinyLlama mean gain of best-of(shared_rank, DataSVD) is 12-13% at b ≤ 0.20, driven by the GQA `k_proj`/`v_proj` (256 × 2048): v_proj wins 11/11 layers at every budget up to 0.5 (e.g. 0.287 vs 0.421 at b = 0.20), k_proj wins up to 0.5. Writers (`o_proj`, `down_proj`, GPT-2 `c_proj`) lose from b = 0.20.
  - Held-out is not an issue: train/test gaps are 0.01-0.03 for all methods, and the sign of shared_rank vs DataSVD agrees between train and test in 273/288 (GPT-2) and 435/462 (TinyLlama) cases.
- **Interpretation:**
  1. **Width alone is dead.** With one shared rotation, slicing (with or without unit selection and compensation) loses to DataSVD at every budget in aggregate. The S0 result "a data-basis slice halves DataSVD's error" came from the free per-layer rotations (`own_*` still wins, but cannot be absorbed).
  2. **The losses of shared_rank at b ≥ 0.30 are partly a grid artifact.** `RANK_RHO = [0.4, 0.7]` ([diagnostics_shared.py:47](spectral/diagnostics_shared.py#L47)), and from b = 0.20 on almost every layer picks the largest ρ = 0.7, so the error floor is set by the 30% of residual directions that are always dropped. With ρ = 1.0 in the grid, shared_rank contains DataSVD (rotation-invariant), so it can only tie or win on train.
  3. **It is also optimistic in one way.** ρ is picked per layer (0.4 for some layers, 0.7 for others at the same budget), but a real network has ONE residual width. Per-layer errors also compound.
  4. What remains is a small, consistent low-budget gain from narrowing the residual before the rank factorisation, and a large gain on GQA k/v projections.
- **Logs/checkpoint paths:** `/home/skalra/elasticrank/repo/jobs/s0b_shared-394793.out`; run dirs `/home/skalra/elasticrank/runs/S0b_<model>_<date>_2a0a69b/` (`records.jsonl`, `summary.md`, `config.json`).
- **What worked:** self-test on the login node (rotation invariance of the Gram-weighted rank error, per-row error decomposition equals the direct trace formula, compensation never hurts on the fitting split, cumulative-sum formula for writers).
- **Decision rule:** continue to S1 (perplexity of the composed model, untrained) only if a shared-basis method beats DataSVD on held-out error in most (layer type, budget) cells and in most layers; otherwise stop the rank × width direction and fall back to idea B.
- **Decision (proposed, 2026-12-03, awaiting user):** stop the width variant (slice/selection) of the rank × width direction. Do not stop residual narrowing combined with rank yet: run S0c (fixed grid, one global ρ per model) before committing to S1.
- **Limits to keep in mind:** error is per layer and independent (residual width is really one number for the whole network, and errors compound); no perplexity; attention head structure and RoPE are ignored for q/k selection; GPT-2 uses LayerNorm, so its rotation is not free without the mean-removal rewrite (TinyLlama is the clean case).

### S0c — One global residual width, rank allocated across layers
- **Status:** DONE. Smoke 409507 COMPLETED (4 min); 409508 COMPLETED 2026-12-03 11:28 (17 min on hipster-cn011, rc 0).
- **Date:** submitted 2026-12-03 · finished 2026-12-03
- **Hypothesis:** narrowing the residual stream to ONE width ρd < d for the whole network (shared pooled-PCA rotation, absorbable for RMSNorm models), then a Gram-weighted rank factorisation, has lower held-out error than DataSVD (ρ = 1) at the same TOTAL parameter budget. S0b suggested a 2-4% per-layer gain at low budgets (more on GQA k/v), but let each layer pick its own ρ from {0.4, 0.7} only.
- **Code/config commit:** `6d0befc` (branch `main`), script `spectral/diagnostics_global.py`, jobs `slurm/hipster/s0c_smoke_cpu.sbatch`, `slurm/hipster/s0c_gpu.sbatch`
- **Command:**
  ```bash
  slurm/hipster/sync.sh                                                   # local, Git Bash
  # on hipster, from /home/skalra/elasticrank/repo
  sbatch slurm/hipster/s0c_smoke_cpu.sbatch                               # 409507: self-test + GPT-2, 8 layers, CPU
  sbatch --dependency=afterok:409507 slurm/hipster/s0c_gpu.sbatch          # 409508: GPT-2 (48 layers), TinyLlama (all 154 layers)
  ```
- **Hardware:** smoke: `capacity`, 4 CPUs, no GPU, limit 40 min. Main: `capacity`, 1 × L4 24 GB, 16 CPUs, limit 3 h (2x a 1.5 h pessimistic estimate); CUDA module `cuda/12.9.1`; no `--mem`, no `--exclusive`. TF32 off.
- **Dataset:** as S0b: fit on wikitext-2-raw train (128 × 512 tokens), held-out on validation (64 × 512).
- **Settings:** global ρ ∈ {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0}; per layer, ranks on a grid of 23 cost fractions (0.005-1.0 of m·n); total budgets 0.05-0.7. Two allocations at each (ρ, budget): **uniform** (every layer at budget × m·n) and **global** (minimise the sum of per-layer relative train errors under the total budget: Lagrangian sweep + greedy fill, never worse than uniform on train). Also a per-layer-ρ oracle (S0b-like, not realisable) to show how optimistic S0b was. ρ = 1 is checked against an independent DataSVD.
- **Decision rule (pre-registered):** GO to S1 (perplexity of the composed model, untrained) if, for TinyLlama under the global allocation, the best ρ < 1 (chosen by TRAIN error) lowers mean held-out error by ≥ 3% relative to ρ = 1 at EACH of budgets 0.05, 0.10, 0.20. Otherwise stop the rank × width direction and go to idea B. GPT-2 is reported but does not decide (LayerNorm: rotation not free).
- **Result:** gate **FAIL** for both models. With ONE residual width and ranks allocated globally, the best ρ < 1 is within ±1.6% of DataSVD at budgets ≤ 0.20 and worse above. The check ρ = 1 vs independent DataSVD passes (max diff 9e-8 GPT-2, 1e-6 TinyLlama).
- **Metrics (mean relative held-out error over all layers; TinyLlama 154 layers, GPT-2 48):**
  | | TinyLlama b=0.05 | b=0.10 | b=0.20 | b=0.30 | GPT-2 b=0.05 | b=0.10 | b=0.20 |
  |---|---|---|---|---|---|---|---|
  | DataSVD, uniform allocation (FlexRank-uniform, S0b baseline) | 0.380 | 0.307 | 0.220 | 0.163 | 0.314 | 0.255 | 0.183 |
  | best ρ < 1, uniform allocation | 0.361 (ρ 0.3) | 0.296 (ρ 0.5) | 0.217 (ρ 0.8) | 0.162 | 0.308 | 0.252 | 0.183 |
  | per-layer ρ oracle (S0b-like, not realisable) | 0.347 | 0.276 | 0.196 | 0.146 | 0.305 | 0.249 | 0.181 |
  | **DataSVD, global allocation** | **0.274** | **0.208** | **0.139** | **0.096** | **0.271** | **0.202** | **0.125** |
  | best ρ < 1 (by train), global allocation | 0.274 (ρ 0.85, +0.1%) | 0.209 (ρ 0.95, −0.4%) | 0.142 (ρ 0.95, −1.6%) | 0.100 (−3.5%) | 0.270 (+0.5%) | 0.203 (−0.1%) | 0.127 (−1.5%) |
- **Interpretation:**
  1. **Residual narrowing is dead as a compression axis.** Its S0b gain was a budget-reallocation effect: narrowing frees parameters in the layers that need them least. A global rank allocation does the same thing better, and then narrowing only adds the error of the dropped residual directions. This holds for both models and every budget.
  2. **The GQA k/v "win" of S0b disappears.** k_proj/v_proj are small (256 × 2048), so the global allocation gives them nearly full rank cheaply (DataSVD v_proj error 0.007 → 0.0001), while narrowing leaves a floor (0.009) it cannot remove.
  3. **The big effect in this data is allocation, not the basis.** Global allocation lowers DataSVD's mean error by 28% (b = 0.05), 32% (0.10), 37% (0.20), 41% (0.30) on TinyLlama vs the uniform per-layer budget, and by 14-32% on GPT-2. FlexRank already has a DP allocator (`core/profiles/dp.py`), so this is not new, but it sets the bar for any new factorisation: compare against DataSVD + allocation, never against uniform.
  4. Caveat for (3): the objective is the mean of per-layer relative errors, which favours cheap layers; whether this transfers to perplexity is untested.
- **Decision (pre-registered rule):** stop the rank × width direction of idea A (both the DCT variant, S0, and the residual-rotation variant, S0b/S0c). Do not build Phases 1-5 of `spectral/implementation_plan.md`. Next: idea B (spectral patches on a trained FlexRank checkpoint), or end the spectral track; decision with the user.
- **Logs/paths:** `/home/skalra/elasticrank/repo/jobs/s0c_smoke-409507.out`, `s0c_global-409508.out`; run dirs `/home/skalra/elasticrank/runs/S0c_{smoke,gpt2,TinyLlama-1.1B-Chat-v1.0}_20261203_6d0befc/`. Each holds `curves.jsonl`, `alloc.jsonl` (per-layer ranks for every allocation, ρ and budget), `summary.md`, `config.json`.
- **Limits:** still per-layer reconstruction error (no compounding, no perplexity); the objective is the mean of relative errors, which weights every layer equally; q/k narrowing ignores RoPE; GPT-2 uses LayerNorm.

### F1 — Final ViT fronts
- **Status:** PLANNED — scope fixed after E4b/E5/E6 (plan §8).

### F2 — Final edge deployment
- **Status:** PLANNED — scope fixed after E7 (plan §8).

### F3 — Final LM fronts
- **Status:** PLANNED — scope fixed after E8–E10 (plan §8).

### F4 — Final serving properties
- **Status:** PLANNED — scope fixed after E9 (plan §8).

---

## Next steps

Updated 2026-10-14. Each item says what to do, what to check, and what result changes the plan. Nothing below has been submitted; every GPU item waits for a go-ahead. The full analysis is in [INSIGHTS-AND-ANALYSIS.md](INSIGHTS-AND-ANALYSIS.md).

Done since 2026-10-13: smoke 27786 passed; the 7 E4a arms finished; the E5 rerun finished (see entries).

1. **E5b: trained DP profiles (pruning axis).** Build DP profiles at the E4a budgets (CR 0.8: 3.64 / 19.05 / 46.54 / 86.57 M, with budget fill) and train them with the JKD recipe. Compare with JKD uniform (mean 47.46; L2 33.67, L3 73.82). Success: DP ≥ +0.5 pp mean with no level worse than −0.5 pp. About 4 h on 2 A40. If DP loses, drop it from the pruning axis and keep it only for rank. Needs a code change to feed explicit per-layer widths into `train_nested.py`.
2. **E4a follow-up on the top level and L1 (2-3 runs of 2.5-4 h).** J loses 0.5-1.2 pp at L4 against Fc, and L1 at CR 0.8 never trains. Test: (a) weighted or sandwich sampler with more steps on L4; (b) L1 with a higher lr or longer schedule; (c) JKD at CR 0.5 to complete the KD comparison. If (a) closes the L4 gap without hurting L2-L3, use it as the E4b recipe.
3. **E4b (full ImageNet, N=5, 40-60 GPU-h).** Only after item 2 picks the recipe. Needs approval. Use Fc as the baseline. Add a second seed at CR 0.8, since the pilot is one seed.
4. **Confirm the rank-vs-pruning comparison.** JKD CR 0.8 gives pruning points at 19.05 M and 46.54 M under the E6 recipe. First diff the two runs' `config.json` files to confirm identical hyper-parameters (no GPU needed). Then report rank minus pruning (+30 to +37 pp at 19 M, +4.5 to +6.4 pp at 46 M). Add a second seed to both before it goes in the thesis.
5. **S1 TF32 check (E2).** Rerun the full-rank DataSVD logit comparison with TF32 disabled. Expect max logit diff < 1e-3. Short job.
6. **Additive-error re-check (E2/E9).** Repeat the 30-profile additive check with 5,000 probe images to see whether rho stays near 0.
7. **Smallest level on the rank axis.** Allow a narrower residual width in the rank model so a 3.6 M level is feasible, or drop L1 from rank comparisons permanently. Decide after item 2.
8. **Node storage (data staging).** Waiting for the user's instruction. Facts: /local is not writable by users; /dev/shm is 63 GB of RAM on GPU nodes.
9. **Jetson measurement (E7).** Needs device access. Required before any edge claim.
10. **LM track (E8-E10).** Not started. The vision results are enough to start the GPT-2 pilot (E8) in parallel if an early LM claim is wanted.
11. **Commit and push** after every result update (this journal, INSIGHTS-AND-ANALYSIS.md, and any code change).
