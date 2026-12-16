# HateWatch Syria: hate speech classifier for Syrian Arabic

Fine-tunes Arabic BERT models (HAYAA, MARBERTv2) to detect hate speech in Syrian social-media messages
(Facebook and X), evaluated by **5-fold cross-validation on human-labelled messages**. The goal is a
triage tool: rank new messages so that a human reviewer sees the most likely hate first, and track
where hateful content concentrates.

> The dataset contains publicly available social media posts collected
> through Phoenix. Usernames and location metadata have been removed
> to protect users' privacy. As the original messages may contain
> sensitive or offensive content, the data should be handled responsibly.
> Do not commit personal information, non-anonymized data, credentials
> or model weights.

## 1. Installation — Step by step

These steps are required only once. You do not need to train a model to use the demo.

### Step 1 — Install Python and Git

Before getting started, make sure you have the following installed on your computer:

- [Python](https://www.python.org/downloads/) (Python 3.11 recommended)
- [Git](https://git-scm.com/downloads)

On Windows, make sure to select **Add Python to PATH** during the Python installation.

### Step 2 — Clone the GitHub repository

Open a terminal on your computer (Command Prompt or PowerShell on Windows, Terminal on macOS or Linux).

On the GitHub repository page, click **Code → HTTPS** and copy the repository URL.

Navigate to the location where you want to download the project and run:

```bash
git clone <REPOSITORY_URL>
cd EPFL-Machine-Learning-Course-CS-433-Project-2
```

Replace `<REPOSITORY_URL>` with the copied URL. If the cloned folder has a different name, use that name in the `cd` command. All the following commands must be run from the repository root (the folder containing `requirements.txt`).

### Step 3 — Create a Python environment (recommended)

To avoid conflicts with other Python projects, we recommend creating a virtual environment:

```bash
python -m venv .venv
```

Activate the environment according to your operating system:

**Windows (Command Prompt):**

```bash
.venv\Scripts\activate.bat
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

If you already have a Python environment, you can use it instead.

On some systems, you may need to use `python3` instead of `python`.

### Step 4 — Install the required packages

Run the following command to install all the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Install JupyterLab and register the Python environment as a Jupyter kernel:

```bash
python -m pip install jupyterlab ipykernel
python -m ipykernel install --user --name hatewatch --display-name "Python (hatewatch)"
```

The demo can run on a standard computer using the CPU. A GPU is recommended for training but is not required for inference.

If using an existing GPU-specific PyTorch environment (especially Intel XPU), check the requirements before installing to avoid replacing a working PyTorch installation.

## 2. Run the demo (no training required)

### Step 1 — Download the trained model

Download **[models.zip](https://drive.google.com/file/d/1hdvcFzKwRRKTgEBoe3f-QfvEhxn1x7lD/view?usp=sharing)** (≈ 600 MB, Google Drive; not on GitHub). Extract it **directly into the
repository root**. The archive is expected to create the following directory:

```text
models/
  final/
    hayaa/
      config.json
      meta.json
      ... tokenizer files ...
      model.safetensors (or other Hugging Face weight file)
```

Do not extract into `models/` a second time: avoid `models/models/final/hayaa`. If the archive has an
extra parent directory, move its contained `models/` directory to the repo root. Keep the original archive as a backup.
All model weights, checkpoints and ZIPs are ignored by Git. Do not upload them to GitHub.

### Step 2 — Open the notebook

From the repository root, with your environment activated, run:

```bash
jupyter lab
```

Open `notebooks/HateWatch_demo.ipynb` and select **Python (hatewatch)** as the kernel (or your existing environment's kernel).

### Step 3 — Classify messages

- Run the notebook cells in order to load the model.
- For individual messages, edit the message list and run the prediction cell.
- For a CSV or Excel file, place it in `demo_data/` (create the folder if needed), set the file path in the notebook and run the file-prediction cells. The default text column is `text`; change it if your file uses another column name.

The single HAYAA deployment checkpoint is produced by `train_final` using the labelled pool and an internal
validation split. It **is not** the exact three-seed out-of-fold model behind the 0.670 result in Section 8; check
`meta.json` for its training settings. Demo on fresh messages only. The binary checkpoint cannot distinguish
normal from offensive non-hate messages. Scores are model probabilities, not guarantees or independently
calibrated measures of confidence. Human review is required, especially for ambiguous or high-risk content.

### Alternative — Command-line inference

The CS-433 template entry point uses a Hydra config in `src/configs/inference.yaml`:

```bash
python inference.py 'inferencer.texts=["الله يحمي سوريا","هذا رأيي"]'
python inference.py inferencer.input_file=demo_data/messages.csv
python inference.py inferencer.input_file=demo_data/messages.xlsx inferencer.text_column=message inferencer.device=cpu
```

Alternatively use the original argparse-style command, adapted to the new package:

```bash
python -m src.model.predict "الله يحمي سوريا"
python -m src.model.predict --file demo_data/messages.csv
```

## 3. Fine-tune with newly labelled data

Use this workflow when new human annotations become available. Unlabelled messages can be scored with the demo, but cannot directly be used for supervised fine-tuning.

### Step 1 — Prepare the new annotations

Keep a backup of the original datasets. Use the existing Phoenix annotation files in `annotation/` and source files in `data/` as examples of the expected schema. Preserve message IDs, parent-post context and thread identifiers where available. Use the same label definitions: hate = 1, normal/offensive = 0; exclude unsure and unusable examples. Do not add private data to GitHub.

### Step 2 — Integrate the new data

For new Phoenix batches, follow `notebooks/HateWatch_active_learning.ipynb` and inspect `src/datasets/prepare_combined.py` to identify the expected input paths and columns. Adapt the loader if the new batch uses a different schema or is not already registered. Simply copying a CSV into `data/` does not guarantee that it will be included.

Once the new inputs are connected, rebuild the processed dataset:

```bash
python -m src.datasets.prepare_combined
```

Check the processed row counts, class balance and inclusion of the new IDs before training. Keep an independent human-labelled test set; do not let duplicate messages or threads cross splits. Keep uncertainty-selected active-learning examples out of the representative test set.

### Step 3 — Fine-tune a model

Back up `models/final/hayaa/` first. To retrain using the HAYAA initialisation and the updated dataset, use the existing training entry point:

```bash
python train.py -cn final trainer.init=hayaa
```

Inspect the final Hydra configuration in `src/configs/` and the training implementation in `src/trainer/` to confirm which processed data and active-learning batches are included. The command above starts from the configured HAYAA initialisation; it is not a documented command for continuing from our saved deployment checkpoint.

If you specifically want to continue fine-tuning our saved weights, adapt the model-loading configuration or implementation to initialise both the model and tokenizer from the local `models/final/hayaa/` directory. Keep the binary label mapping unchanged and save the new checkpoint to a different directory. This warm-start workflow requires a code/configuration check and is not currently documented as a supported command-line option.

### Step 4 — Evaluate and deploy

Compare the new model with the original on the same untouched test set using hate precision, recall, F1, false-alarm rate and PR-AUC. Check performance across relevant communities and platforms. If the new model is suitable, point the demo at its checkpoint (or replace the default checkpoint after backing it up) and follow Section 2. Do not assume the original threshold of 0.5 remains optimal; validate any change on separate validation data.

## 4. Adapt the pipeline to another language

Although this project focuses on Syrian Arabic, the machine learning
pipeline can be adapted to other languages and hate-speech detection tasks.

### Step 1 — Choose a model

Select a pretrained model from [Hugging Face](https://huggingface.co/models)
that supports the target language. Update the model and tokenizer
configuration in `src/model/` and `src/configs/`.

### Step 2 — Prepare the dataset

Collect and label messages in the target language. Adapt the data
preparation scripts in `src/datasets/` to the new dataset and adjust
the language-specific preprocessing in `src/transforms/` and `src/utils/`.

### Step 3 — Train and evaluate

Adapt the training configuration in `src/configs/` and reuse the
existing training and evaluation pipeline. The cross-validation
methodology and classification metrics can be retained.

Evaluate the model on human-labelled messages in the target language
before using it on new data.

### Step 4 — Use the new model

Save the trained model and update the checkpoint path in
`notebooks/HateWatch_demo.ipynb` to classify new messages.

The repository provides a starting point for these adaptations.
Some code modifications are required depending on the chosen
language, model and dataset.

## 5. Reproduce the reported results

All commands run from the repository root. Use **new tags** so the published results in
`results/thresholds/` are not overwritten. Runtime: each fine-tuning takes about 1–1.5 minutes on one
CUDA GPU; the 60 trainings behind the final numbers (2 models × 5 folds × 3 seeds, with and without
the active-learning batch) took about 80 minutes of training in total.

### Step 1 — Prepare the dataset

```bash
python -m src.datasets.prepare_combined
```

Writes `data/processed/dataset_combined.csv` and prints the row counts (352 Phoenix evaluation rows).

### Step 2 — Cross-validation (report Tables II, VI, VII)

```bash
for s in 1 2 3; do
  python train.py -cn evaluation trainer.seed=$s trainer.max_batch=0 trainer.tag=repro_no_AL_s$s   # without the AL batch
  python train.py -cn evaluation trainer.seed=$s trainer.max_batch=1 trainer.tag=repro_all_s$s     # with the AL batch
done
```

The published runs are `final_v2_upto0_s1..3` (without AL) and `final_v2_s1..3` (with AL).
`scripts/run_kuma.sh` runs Steps 1–3 as one cluster job.

### Step 3 — Final report (Table II, Fig. 2, Tables VIII–IX)

```bash
python -m src.metrics.report_combined \
  --runs no_AL=repro_no_AL_s1,repro_no_AL_s2,repro_no_AL_s3 all=repro_all_s1,repro_all_s2,repro_all_s3 \
  --output-dir results/reproduction
```

The published version, made from the `final_v2_*` tags, is `results/final/report.md`.

### Step 4 — Baselines and model selection checks

```bash
python -m src.model.baselines_final --max-batch 0      # TF-IDF + LR and majority, same folds (Table II)
python -m src.model.zero_shot hayaa                    # HAYAA used as-is, 336 original messages (Table IV)
python -m src.metrics.select_on_validation --tags final_v2_upto0_s1 final_v2_upto0_s2 final_v2_upto0_s3
```

`select_on_validation` chooses the model in each fold on validation data only, so the result
involves no choice made on test messages (see Section 7).

### Step 5 — Controlled experiments (Figs. 1, 4, 5; Tables V–VI)

```bash
python -m src.trainer.consolidate_experiments --stage all   # writes results/controlled/controlled_v2/
```

Stage A trains on Phoenix only, stage B repeats the combined runs with seeds 2 and 3, and stage C
trains the flat and hierarchical classifiers. All stages reuse the folds of `final_v1`.

### Step 6 — Figures and tables of the report

Open `notebooks/HateWatch_report_figures.ipynb` and run all cells. It reads the CSV files above and
writes `results/report_figures/`. Full end-to-end workflow:
[notebooks/HateWatch_final_run.ipynb](notebooks/HateWatch_final_run.ipynb).

### Optional — Active learning

Active-learning loop ([notebooks/HateWatch_active_learning.ipynb](notebooks/HateWatch_active_learning.ipynb)):
`src.trainer.train_final` → `src.model.score_pool` → `src.datasets.select_batch` → human annotation
in `annotation/active/` → `src.datasets.prepare_combined`.

## 6. Data

| source | messages | labels | used for |
|---|---|---|---|
| **Phoenix** (our Facebook + X extraction, keyword searches for 5 groups: Alawites, Druze, Kurds, Bedouins/Tribes, Sunnis; comments come with their parent post) | 400 | human (one annotator), 5 categories + target group + incitement level 0–3 | training **and** testing |
| **Active-learning batch 1** (new Phoenix extraction, 283 messages; 80 picked, 79 usable) | 79 | human | 16 random rows → test; 63 hard rows → training only |
| **L-HSAB** (public Lebanese tweets, Levantine dialect, human-labelled) | 5,846 | normal / abusive / hate | training only |

Labels: hate → 1; offensive and normal → 0; unsure and not usable are dropped.
Per fold the model trains on ~1,050 messages (~215 Phoenix + ~835 L-HSAB; L-HSAB non-hate is
undersampled so that training is ~50% hate, 25% offensive, 25% normal), is validated on ~55 Phoenix
messages and is tested on ~70 Phoenix messages.

## 7. Evaluation protocol

- **Test set = human-labelled Phoenix messages only.** L-HSAB and active-learning rows picked
  because the model was unsure are never tested on.
- **5-fold cross-validation grouped by thread** (a post and its comments are always in the same fold;
  duplicates and parent texts are blocked across folds). Every test message is predicted once, by a
  model that never saw it.
- Validation (early stopping) = ~54 human-labelled Phoenix messages per fold, outside the test fold.
- **Threshold fixed at 0.5**: thresholds tuned on the small validation sets were unstable (0.05–0.95
  across folds) and never beat 0.5.
- **Hyperparameters were not tuned**: standard BERT fine-tuning settings (AdamW, lr 2e-5, 10% warm-up,
  weight decay 0.01, effective batch 16, at most 6 epochs, 128 tokens, class-weighted loss). Each setting
  costs 30 trainings and validation folds hold only ~16 hateful messages. Only the checkpoint (early
  stopping on validation macro-F1) and the threshold comparison use validation data.
- **Model choice**: HAYAA-init was chosen in controlled experiments that share 336 of the 352 test
  messages. As a check, `src.metrics.select_on_validation` picks the model on validation in each fold
  (HAYAA-init in 4 folds, the ensemble in 1) and reaches hate-F1 0.687 [0.61, 0.76], so the choice
  does not inflate the reported 0.670.
- 3 seeds; probabilities averaged; 95% bootstrap CIs on hate-F1 (overlapping CIs = no demonstrated
  difference); breakdowns by platform, post/comment, searched group, annotated target and incitement level.

### Evaluation metrics

We selected the following metrics based on the objectives of HateWatch:

- **Hate-F1:** primary metric, balancing precision and recall.
- **Precision:** measures how reliable hate-speech predictions are.
- **Recall:** measures how much actual hate speech is detected.
- **False-alarm rate:** measures the proportion of non-hateful messages incorrectly classified as hate.
- **PR-AUC:** evaluates model performance across classification thresholds.

Both false positives and false negatives are important in this project.
However, particular attention is given to false positives, as they could
create artificial spikes in hate-speech monitoring and trigger unnecessary
alerts. Conversely, false negatives could lead to missed emerging threats.

Our objective is therefore to balance precision and recall while limiting
false alarms.

## 8. Results

**HAYAA-init (no AL)** (HAYAA weights fine-tuned on the original training data without the active-learning batch), hate vs not hate, threshold 0.5, 3 seeds averaged:

| model | precision | recall | hate-F1 | 95% CI | false-alarm rate | PR-AUC |
|---|---|---|---|---|---|---|
| **HAYAA-init** | 0.670 | 0.670 | **0.670** | [0.58, 0.74] | 0.131 | 0.661 |
| HAYAA-init + MARBERT (average) | 0.684 | 0.650 | 0.667 | [0.58, 0.74] | 0.119 | 0.644 |
| MARBERTv2 | 0.577 | 0.560 | 0.569 | [0.48, 0.65] | 0.163 | 0.583 |
| TF-IDF + logistic regression (same folds) | 0.484 | 0.450 | 0.466 | [0.38, 0.55] | 0.190 | 0.490 |
| Majority ("never hate") | 0 | 0 | 0 | – | 0 | 0.284 |
| *Earlier reference (336 original messages, `src.model.zero_shot hayaa`):* | | | | | | |
| HAYAA used as-is (no fine-tuning) | 0.519 | 0.808 | 0.632 | [0.56, 0.69] | 0.312 | 0.634 |

Test set: 352 human-labelled messages (100 hate). Full report: `results/final/report.md`.

**In one sentence:** fine-tuning clearly beats the baselines and halves the false alarms of the
off-the-shelf model, but with ~300 Syrian training examples the model mostly detects insult vocabulary
and identity words rather than who is targeted and the author's stance, so it needs a human reviewer.

### Experiments and findings

| question | experiment | result |
|---|---|---|
| Which base model? | `controlled_v2`, 3 seeds, 336 messages | HAYAA-init 0.677 ± 0.010 > ensemble 0.646 > MARBERT 0.597 |
| Does Lebanese data help? | Phoenix only vs Phoenix + L-HSAB, seed 1, same folds | yes: 0.618 → 0.666 (extra volume; AI labels gave a similar gain earlier) |
| Tune the threshold? | 5 tuning objectives vs fixed 0.5 | no gain (0.663–0.674 vs 0.677) |
| Also separate offensive from normal? | flat 3-class, hate-first, normal-first | hate-first = binary on hate; flat worse (0.607); offensive F1 ~0.35 |
| Does active learning help? | `final_v2` with vs without batch 1, same test set | no measurable gain after one batch (0.670 → 0.635, CIs overlap); slightly more conservative |

**Ethics: false-alarm rate by community** (share of non-hate messages flagged as hate, HAYAA-init):

| Alawites | Sunnis | Druze | Kurds | Bedouins / Tribes |
|---|---|---|---|---|
| 0.31 | 0.23 | 0.16 | 0.06 | 0.03 |

Normal posts about Alawites are flagged 5–8× more often than posts about Kurds or Bedouins, in every
model and run, while hate *targeting* Alawites has the lowest recall (0.50): the model reacts to the
identity term, not to the attack. Comments (false alarms 0.28) and Facebook (0.20) are harder than
posts (0.09) and X (0.07).

**Error analysis** (`results/final/errors_hayaa_no_AL.csv`, 33 false alarms, 33 misses):
false alarms are mostly insults at individuals, reports or condemnations of violence against a
community, and community members discussing their own group; misses are mostly derogatory terms in
neutral news-like phrasing ("Nusayri"), tribal mobilisation hashtags, collective treason framing
without slurs, dehumanising metaphors, and hate in religious discourse.

### Limitations

- One annotator (~5% self-disagreement on revisited rows); no inter-annotator agreement yet.
- Small data: ~100 hate test messages, few per community (e.g. 6 Bedouin, 8 Kurdish targets), wide CIs.
- The sample was searched with group keywords and is enriched in hate (~28%), so precision and
  false alarms on a real feed will be worse.
- Hyperparameters not tuned; inputs truncated to 128 tokens.
- One active-learning batch only.

## 9. Project structure

Adapted from the Hugging Face variant of the [CS-433 PyTorch project template](https://github.com/Blinorot/pytorch_project_template/tree/hf_main).
The existing Hugging Face Trainer implementation, rather than dummy template modules, is used directly.

```text
README.md
requirements.txt
train.py                        Hydra training entry point
inference.py                    Hydra inference entry point
src/
  configs/                      final, evaluation, inference YAML configurations
  datasets/                     data preparation, annotation, grouped CV, balancing, encoding
  model/                        model identifiers, TF-IDF baseline, zero-shot, inference, AL scoring
  trainer/                      CV + thresholds (threshold_optimization), controlled experiments
                                (consolidate_experiments), hierarchy, deployment model (train_final)
  metrics/                      final report (report_combined), nested selection, summaries
  loss/                         original class-weighted cross entropy
  transforms/                   original Arabic text normalisation
  utils/                        shared paths, cleaning, label and model-loading helpers
notebooks/
  HateWatch_demo.ipynb           inference-only stakeholder demo
  HateWatch_final_run.ipynb      final experiment workflow
  HateWatch_active_learning.ipynb
scripts/                        cluster launch script
data/                           raw and processed datasets (restricted)
annotation/                     human annotations (restricted)
models/                         external downloaded weights (not tracked)
preds/                          saved predictions (restricted)
results/                        original experimental outputs and reports
docs/                           experiment log (chronological notes)
logs/                           run logs
tests/                          path and inference checks
```

Which script writes which results folder:

| folder | script |
|---|---|
| `results/thresholds/<tag>/` | `src.trainer.threshold_optimization` (via `train.py -cn evaluation`) |
| `results/thresholds/baselines_final/` | `src.model.baselines_final` |
| `results/final/` | `src.metrics.report_combined`, `src.metrics.select_on_validation` |
| `results/controlled/controlled_v2/` | `src.trainer.consolidate_experiments` |
| `results/hierarchy/` | `src.trainer.hierarchy` |
| `results/combined/`, `preds/combined/` | `src.trainer.finetune_combined` (active-learning notebook) |
| `results/summary/` | `src.metrics.summarize_results` |
| `results/report_figures/` | `notebooks/HateWatch_report_figures.ipynb` |

Files directly in `results/` (`*_trainlog.json`, `comparison_binary.csv`, `report_binary.md`,
`by_group_binary.csv`) are early runs recorded in `docs/experiment_log.md`; the scripts that produced
them relied on an earlier dataset and are no longer part of the pipeline.

## 10. Tests

Run `python -m unittest discover -s tests` after installation. The inference smoke test uses a tiny,
synthetic local checkpoint and does not require the project weights or an internet connection.

## 11. Attribution

Structure adapted from Blinorot's [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template)
(Hugging Face variant), the recommended template for EPFL CS-433. Existing project code and results are
preserved; the template's illustrative example datasets and models are not used.
