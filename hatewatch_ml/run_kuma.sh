#!/bin/bash
# Run all GPU steps on the EPFL Kuma cluster:   sbatch run_kuma.sh
#
# ONE-TIME SETUP on the Kuma login node (it has internet; compute nodes may not):
#   module load gcc python            # check names with: module avail python
#   python -m venv ~/venvs/hatewatch && source ~/venvs/hatewatch/bin/activate
#   pip install -r requirements.txt
#   python -c "from transformers import AutoTokenizer as T, AutoModelForSequenceClassification as M
#   for m in ['UBC-NLP/MARBERTv2','youssefreda9/HAYAA']:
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
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# #SBATCH --account=XXX           # only if you have several accounts

set -euo pipefail
mkdir -p logs
module load gcc python
source ~/venvs/hatewatch/bin/activate
export HF_HUB_OFFLINE=1           # use the models downloaded during setup

nvidia-smi -L
PY=python
$PY -m hwml.baselines majority
$PY -m hwml.baselines tfidf
$PY -m hwml.baselines tfidf --train-source human
$PY -m hwml.baselines tfidf --train-source ai
$PY -m hwml.baselines tfidf --train-source enriched
$PY -m hwml.baselines tfidf --scheme 3class
$PY -m hwml.zero_shot hayaa
$PY -m hwml.finetune
$PY -m hwml.finetune --train-source human
$PY -m hwml.finetune --train-source enriched
$PY -m hwml.finetune --train-source ai
$PY -m hwml.finetune --context --tag ctx
$PY -m hwml.evaluate
$PY -m hwml.evaluate --scheme 3class
echo "done - see results/report_binary.md"
