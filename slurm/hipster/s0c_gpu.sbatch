#!/usr/bin/env bash
#SBATCH --job-name=s0c_global
#SBATCH --partition=capacity
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=jobs/%x-%j.out
# S0c: one global residual width + rank allocated across layers (see EXP-JOURNAL.md, S0c).
# GPT-2 (all 48 layers) then TinyLlama-1.1B (ALL 22 blocks = 154 layers, not every 2nd: the global
# allocation needs the whole network). capacity, 1 x L4 24 GB: Grams stay on the CPU and the residual
# rotation is accumulated one layer at a time, so GPU memory stays below ~12 GB.
# CUDA: torch 2.8.0+cu128 -> module cuda/12.9.1 (closest available), see common.sh. No --mem, no --exclusive.
# Estimate: S0b took 0.7 min (GPT-2) + 6 min (TinyLlama, 77 layers). S0c: 2x the layers, ~2-4x the work
# per layer (10 rho x ~23 ranks) -> 30-45 min; pessimistic 1.5 h, limit = 2x = 3 h.
#   sbatch --dependency=afterok:<smoke job> slurm/hipster/s0c_gpu.sbatch     (from /home/skalra/elasticrank/repo)
source /home/$USER/elasticrank/repo/slurm/hipster/common.sh gpu
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # gpt2, TinyLlama and wikitext-2 are already in hf_cache
python spectral/diagnostics_global.py --selftest
for MODEL in gpt2 TinyLlama/TinyLlama-1.1B-Chat-v1.0; do
  RD=$(run_dir "S0c_$(basename "$MODEL")"); echo "[s0c] run dir: $RD"
  python spectral/diagnostics_global.py --model "$MODEL" --out "$RD" --device cuda
done
echo "[s0c] done"
