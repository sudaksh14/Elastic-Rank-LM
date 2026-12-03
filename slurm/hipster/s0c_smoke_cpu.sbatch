#!/usr/bin/env bash
#SBATCH --job-name=s0c_smoke
#SBATCH --partition=capacity
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=jobs/%x-%j.out
# S0c smoke test, CPU only (no GPU requested): synthetic self-test, then GPT-2 on its first 8 layers with
# a small calibration set. The GPU job s0c_gpu.sbatch is submitted with --dependency=afterok on this job.
# Estimate: self-test < 1 min, GPT-2 forward on 24 x 512 tokens + 8 layers x 10 rho on 4 CPUs ~ 10 min;
# limit = 2x pessimistic 20 min. No --mem, no --exclusive.
#   sbatch slurm/hipster/s0c_smoke_cpu.sbatch       (run from /home/skalra/elasticrank/repo)
source /home/$USER/elasticrank/repo/slurm/hipster/common.sh cpu
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python spectral/diagnostics_global.py --selftest
RD=$(run_dir "S0c_smoke"); echo "[s0c] run dir: $RD"
python spectral/diagnostics_global.py --model gpt2 --out "$RD" --device cpu --max-layers 8 --n-seq 16 --n-seq-test 8
echo "[s0c] smoke done"
