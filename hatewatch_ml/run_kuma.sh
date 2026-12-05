#!/bin/bash
# Run all GPU steps on the EPFL Kuma cluster:   sbatch run_kuma.sh
#
# ONE-TIME SETUP on the Kuma login node (it has internet; compute nodes may not):
#   module load gcc python            # check names with: module avail python
#   python -m venv ~/venvs/hatewatch && source ~/venvs/hatewatch/bin/activate
#   pip install -r requirements.txt
#   python -c "from transformers import AutoTokenizer as T, AutoModelForSequenceClassification as M
#   for m in ['UBC-NLP/MARBERTv2','youssefreda9/HAYAA','amitca71/marbertv2-levantine-incitement-detector']:
#       T.from_pretrained(m); M.from_pretrained(m)"          # pre-downloads the models
#
# PRIVACY: keep this folder in your HOME, not in /work/cs-433 - that space is shared with
# every student of the course, and this data is restricted internal use.
#
#SBATCH --job-name=hatewatch
#SBATCH --partition=l40s          # mandatory on Kuma (l40s or h100); l40s is plenty for BERT-size
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# #SBATCH --account=XXX           # only if you have several accounts

set -euo pipefail
mkdir -p logs
module load gcc python
source ~/venvs/hatewatch/bin/activate
export HF_HUB_OFFLINE=1           # use the models downloaded during setup

nvidia-smi -L
python -m hwml.baselines tfidf
python -m hwml.baselines tfidf --scheme 3class
python -m hwml.zero_shot hayaa
python -m hwml.zero_shot levantine
python -m hwml.finetune
python -m hwml.finetune --init levantine --tag lev
python -m hwml.finetune --context --tag ctx
python -m hwml.finetune --scheme 3class
python -m hwml.evaluate
python -m hwml.evaluate --scheme 3class
echo "done - see results/report_binary.md"
