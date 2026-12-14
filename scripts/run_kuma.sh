#!/bin/bash
# From repository root: mkdir -p logs; sbatch scripts/run_kuma.sh
#SBATCH --job-name=hatewatch
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
module load gcc python
source ~/venvs/hatewatch/bin/activate
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python -m src.datasets.prepare_combined
# Use a separate tag to avoid modifying the published results.
for s in 1 2 3; do
    python train.py -cn evaluation trainer.seed="$s" trainer.max_batch=1 trainer.tag="repro_all_s$s"
    python train.py -cn evaluation trainer.seed="$s" trainer.max_batch=0 trainer.tag="repro_no_AL_s$s"
done
python -m src.metrics.report_combined --runs all=repro_all_s1,repro_all_s2,repro_all_s3 no_AL=repro_no_AL_s1,repro_no_AL_s2,repro_no_AL_s3 --output-dir results/reproduction
