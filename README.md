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

## Final result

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

## Data

| source | messages | labels | used for |
|---|---|---|---|
| **Phoenix** (our Facebook + X extraction, keyword searches for 5 groups: Alawites, Druze, Kurds, Bedouins/Tribes, Sunnis; comments come with their parent post) | 400 | human (one annotator), 5 categories + target group + incitement level 0–3 | training **and** testing |
| **Active-learning batch 1** (new Phoenix extraction, 283 messages; 80 picked and labelled) | 80 | human | 16 random rows → test; 64 hard rows → training only |
| **L-HSAB** (public Lebanese tweets, Levantine dialect, human-labelled) | 5,846 | normal / abusive / hate | training only |

Labels: hate → 1; offensive and normal → 0; unsure and not usable are dropped.
Per fold the model trains on ~1,100 messages (~290 Phoenix + ~840 L-HSAB, L-HSAB non-hate undersampled
so hate is about half of training) and is tested on ~70 Phoenix messages.

## Evaluation protocol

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

## Experiments and findings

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

## Limitations

- One annotator (~5% self-disagreement on revisited rows); no inter-annotator agreement yet.
- Small data: ~100 hate test messages, few per community (e.g. 6 Bedouin, 8 Kurdish targets), wide CIs.
- The sample was searched with group keywords and is enriched in hate (~28%), so precision and
  false alarms on a real feed will be worse.
- One active-learning batch only.

## Quick start — demo (no training)

Use a local Python environment. From the **repository root**:

```bash
pip install -r requirements.txt
```

If using an existing Conda environment, install into that environment; do not replace a working GPU-specific
PyTorch installation (especially on Intel XPU). The original final CV run records torch 2.9.1+cu128
and transformers 5.24.1 in `results/thresholds/final_v2_s1/config.json`. Training on other versions may
differ. CPU inference is supported.

### Install the trained weights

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
extra parent directory, move its contained `models/` directory to the repo root. If migrating an old
checkout, move your existing `hatewatch_ml/models/` to the new root. Keep the original archive as a backup.
All model weights, checkpoints and ZIPs are ignored by Git. Do not upload them to GitHub.

### Jupyter notebook

From the root, run `jupyter lab` and open [notebooks/HateWatch_demo.ipynb](notebooks/HateWatch_demo.ipynb).
Select the Python kernel where the dependencies are installed. Run the load-model cell once, then edit the
message list and rerun the prediction cell. You can also score an entire CSV/XLSX file (default text column
`text`). Put it in the ignored `demo_data/` folder.

The single HAYAA deployment checkpoint is produced by `train_final` using the labelled pool and an internal
validation split. It **is not** the exact three-seed out-of-fold model behind the 0.670 result above; check
`meta.json` for its training settings. Demo on fresh messages only. The binary checkpoint cannot distinguish
normal from offensive non-hate messages. Scores are model probabilities, not guarantees or independently
calibrated measures of confidence. Human review is required, especially for ambiguous or high-risk content.

### Command-line inference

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

## Training and reproducing the experiments

Prepare the dataset (writes processed data from the existing source files; training is optional):

```bash
python -m src.datasets.prepare_combined
```

Train a separate deployment/demo model using the template-compatible entry point:

```bash
python train.py -cn final trainer.init=hayaa
```

This writes to `models/final/hayaa/`, so **back up an existing checkpoint before retraining**.
The Hydra YAML controls the original training settings. For grouped cross-validation, use a new tag
to preserve the published results:

```bash
python train.py -cn evaluation trainer.seed=1 trainer.max_batch=0 trainer.tag=repro_no_AL_s1
```

Repeat for seeds 1, 2 and 3 and for `trainer.max_batch=1` (active learning), using distinct tags.
The original implementation and options also remain available via
`python -m src.trainer.threshold_optimization --help`. The previous reference `final_v1` omits
`--max-batch` and uses the original collection only.

Full reproduction workflow: [notebooks/HateWatch_final_run.ipynb](notebooks/HateWatch_final_run.ipynb).

To regenerate the figures and LaTeX tables for the report, open
[notebooks/HateWatch_report_figures.ipynb](notebooks/HateWatch_report_figures.ipynb).
It reads the existing experiment outputs and writes to `results/report_figures/`; no model retraining is required.
Set `GENERATE_APPENDIX = True` in the first code cell to include the optional appendix figures.
On Kuma, pre-download the Hugging Face base models on the login node, then submit
`mkdir -p logs; sbatch scripts/run_kuma.sh` from the root (Linux). The cluster script assumes your
existing `~/venvs/hatewatch` environment and writes a separate reproduction report.
The original results are under `results/final/`.

Active-learning loop ([notebooks/HateWatch_active_learning.ipynb](notebooks/HateWatch_active_learning.ipynb)):
`src.trainer.train_final` → `src.model.score_pool` → `src.datasets.select_batch` → human annotation
in `annotation/active/` → `src.datasets.prepare_combined`.

## Project structure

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
  HateWatch_report_figures.ipynb  report plots and LaTeX tables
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

## Tests

Run `python -m unittest discover -s tests` after installation. The inference smoke test uses a tiny,
synthetic local checkpoint and does not require the project weights or an internet connection.

## Attribution

Structure adapted from Blinorot's [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template)
(Hugging Face variant), the recommended template for EPFL CS-433. Existing project code and results are
preserved; the template's illustrative example datasets and models are not used.
