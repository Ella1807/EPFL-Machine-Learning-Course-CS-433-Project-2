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

Download **models.zip** from the authorised team drive (not GitHub). Extract it **directly into the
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

## 5. Reproduce the original experiments (optional)


### Step 1 — Prepare the dataset

This writes processed data from the existing source files:

```bash
python -m src.datasets.prepare_combined
```

### Step 2 — Train a deployment model (optional)

Train a separate demo model using the template-compatible entry point:

```bash
python train.py -cn final trainer.init=hayaa
```

This writes to `models/final/hayaa/`, so **back up an existing checkpoint before retraining**.
The Hydra YAML controls the original training settings.

### Step 3 — Reproduce cross-validation

For grouped cross-validation, use a new tag
to preserve the published results:

```bash
python train.py -cn evaluation trainer.seed=1 trainer.max_batch=0 trainer.tag=repro_no_AL_s1
```

Repeat for seeds 1, 2 and 3 and for `trainer.max_batch=1` (active learning), using distinct tags.
The original implementation and options also remain available via
`python -m src.trainer.threshold_optimization --help`. The previous reference `final_v1` omits
`--max-batch` and uses the original collection only.

Full reproduction workflow: [notebooks/HateWatch_final_run.ipynb](notebooks/HateWatch_final_run.ipynb).

### Optional — Active learning

Active-learning loop ([notebooks/HateWatch_active_learning.ipynb](notebooks/HateWatch_active_learning.ipynb)):
`src.trainer.train_final` → `src.model.score_pool` → `src.datasets.select_batch` → human annotation
in `annotation/active/` → `src.datasets.prepare_combined`.

## 6. Data

| source | messages | labels | used for |
|---|---|---|---|
| **Phoenix** (our Facebook + X extraction, keyword searches for 5 groups: Alawites, Druze, Kurds, Bedouins/Tribes, Sunnis; comments come with their parent post) | 400 | human (one annotator), 5 categories + target group + incitement level 0–3 | training **and** testing |
| **Active-learning batch 1** (new Phoenix extraction, 283 messages; 80 picked and labelled) | 80 | human | 16 random rows → test; 64 hard rows → training only |
| **L-HSAB** (public Lebanese tweets, Levantine dialect, human-labelled) | 5,846 | normal / abusive / hate | training only |

Labels: hate → 1; offensive and normal → 0; unsure and not usable are dropped.
Per fold the model trains on ~1,100 messages (~290 Phoenix + ~840 L-HSAB, L-HSAB non-hate undersampled
so hate is about half of training) and is tested on ~70 Phoenix messages.

## 7. Evaluation protocol

- **Test set = human-labelled Phoenix messages only.** L-HSAB and active-learning rows picked
  because the model was unsure are never tested on.
- **5-fold cross-validation grouped by thread** (a post and its comments are always in the same fold;
  duplicates and parent texts are blocked across folds). Every test message is predicted once, by a
  model that never saw it.
- Validation (early stopping) = ~54 human-labelled Phoenix messages per fold, outside the test fold.
- **Threshold fixed at 0.5**: thresholds tuned on the small validation sets were unstable (0.05–0.95
  across folds) and never beat 0.5.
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
| *Earlier references (Run 4, 336 messages):* | | | | | | |
| HAYAA used as-is (no fine-tuning) | 0.519 | 0.808 | 0.632 | [0.56, 0.69] | 0.312 | 0.634 |
| TF-IDF + logistic regression | 0.652 | 0.434 | 0.521 | [0.42, 0.61] | 0.097 | 0.603 |
| Majority ("never hate") | 0 | 0 | 0 | – | 0 | – |

Test set: 352 human-labelled messages (100 hate). Full report: `results/final/report.md`.

**In one sentence:** fine-tuning clearly beats the baselines and halves the false alarms of the
off-the-shelf model, but with ~300 Syrian training examples the model mostly detects insult vocabulary
and identity words rather than who is targeted and the author's stance, so it needs a human reviewer.

### Experiments and findings

| question | experiment | result |
|---|---|---|
| Which base model? | `controlled_v2`, 3 seeds, 336 messages | HAYAA-init 0.677 ± 0.010 > ensemble 0.646 > MARBERT 0.597 |
| Does Lebanese data help? | Phoenix only vs Phoenix + L-HSAB | yes: 0.618 → 0.677 (extra volume; AI labels gave a similar gain earlier) |
| Tune the threshold? | 5 tuning objectives vs fixed 0.5 | no gain (0.663–0.674 vs 0.677) |
| Also separate offensive from normal? | flat 3-class, hate-first, normal-first | hate-first = binary on hate; flat worse (0.607); offensive F1 ~0.35 |
| Does active learning help? | `final_v2` with vs without batch 1, same test set | no measurable gain after one batch (0.670 → 0.635, CIs overlap); slightly more conservative |

**Ethics: false-alarm rate by community** (share of non-hate messages flagged as hate, HAYAA-init):

| Alawites | Sunnis | Druze | Kurds | Bedouins / Tribes |
|---|---|---|---|---|
| 0.31 | 0.23 | 0.16 | 0.06 | 0.04 |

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
  model/                        model identifiers, baselines, inference, active-learning scoring
  trainer/                      weighted Trainer, final training, CV, threshold, hierarchy
  metrics/                      classification metrics, reports and figures
  loss/                         original class-weighted cross entropy
  transforms/                   original Arabic text normalisation
  utils/                        shared paths, cleaning, label and model-loading helpers
notebooks/
  HateWatch_demo.ipynb           inference-only stakeholder demo
  HateWatch_final_run.ipynb      final experiment workflow
  HateWatch_active_learning.ipynb
  legacy/                       historical notebook
scripts/                        cluster launch script
data/                           raw and processed datasets (restricted)
annotation/                     human annotations (restricted)
models/                         external downloaded weights (not tracked)
preds/                          saved predictions (restricted)
results/                        original experimental outputs and reports
docs/                           historical experiment logs
legacy/                         earlier pipeline, retained for reference
logs/                           run logs
tests/                          path and inference checks
```

Results: `results/thresholds/final_v1/` (reference run), `results/controlled/controlled_v2/` (model
selection), `results/thresholds/final_v2_*/` and `results/final/` (final numbers),
`results/summary/` (figures and tables). Historical Run 1–4 scripts in `legacy/` rely on old datasets
not shipped with the current pipeline; they are retained for reference rather than supported current runs.

## 10. Tests

Run `python -m unittest discover -s tests` after installation. The inference smoke test uses a tiny,
synthetic local checkpoint and does not require the project weights or an internet connection.

## 11. Attribution

Structure adapted from Blinorot's [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template)
(Hugging Face variant), the recommended template for EPFL CS-433. Existing project code and results are
preserved; the template's illustrative example datasets and models are not used.
