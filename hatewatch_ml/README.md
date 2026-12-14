# HateWatch Syria: hate speech classifier for Syrian Arabic

Fine-tunes Arabic BERT models (HAYAA, MARBERTv2) to detect hate speech in Syrian social-media messages
(Facebook and X), evaluated by **5-fold cross-validation on human-labelled messages**. The goal is a
triage tool: rank new messages so that a human reviewer sees the most likely hate first, and track
where hateful content concentrates.

> The data contains real posts (names may remain). Handle `data/`, `annotation/` and
> `results/**/errors_*.csv` with care.

## Final result

**HAYAA-init** (HAYAA weights fine-tuned on our data), hate vs not hate, threshold 0.5, 3 seeds averaged:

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

## How to run

Environment: `pip install -r requirements.txt` (GPU needed for training; tested on gnoto/CUDA and
Intel XPU). Everything below is in `HateWatch_final_run.ipynb`.

```bash
python -m hwml.prepare_combined                     # build data/processed/dataset_combined.csv
for s in 1 2 3; do                                  # final cross-validated runs (~2 h on one GPU)
  python -m hwml.threshold_optimization --max-batch 1 --seed $s --tag final_v2_s$s
  python -m hwml.threshold_optimization --max-batch 0 --seed $s --tag final_v2_upto0_s$s
done
python -m hwml.report_combined --runs all=final_v2_s1,final_v2_s2,final_v2_s3 \
                                      no_AL=final_v2_upto0_s1,final_v2_upto0_s2,final_v2_upto0_s3
python -m hwml.train_final --init hayaa             # one model on all labelled data (demo)
python -m hwml.predict "message 1" "message 2"      # or --file messages.csv
```

**Demo model** (HAYAA-init trained on all labelled data, ~620 MB, not in the repo): download
`models.zip` from the team drive and unzip it inside `hatewatch_ml/` (it creates `models/final/hayaa/`).
Or retrain it with `python -m hwml.train_final --init hayaa` (a few minutes on a GPU).
It has seen every labelled message, so demonstrate it on new or unlabelled messages only.

`threshold_optimization` without `--max-batch` reproduces the reference run `final_v1` (original 400
only), on which `consolidate_experiments` (controlled_v2) depends.

Active-learning loop (`HateWatch_active_learning.ipynb`): `train_final` → `score_pool` →
`select_batch` (20% random, rest committee disagreement / smallest margin, equal quota per group)
→ annotator labels `annotation/active/al_batch<k>_blind.xlsx`, saves it as `al_batch<k>_filled.xlsx`
→ `prepare_combined`.

## Files

```
hwml/prepare_combined.py         Phoenix + active-learning batches + L-HSAB -> dataset_combined.csv
hwml/cv_combined.py              grouped 5-fold CV, Phoenix-only validation/test, balancing per fold
hwml/balance_data.py             L-HSAB undersampling (training partition only)
hwml/threshold_optimization.py   final training runs (final_v1, final_v2): MARBERT, HAYAA-init, ensemble
hwml/consolidate_experiments.py  controlled_v2: extra seeds, Phoenix-only, hierarchy on final_v1 folds
hwml/hierarchy.py                flat / hate-first / normal-first classifiers
hwml/report_combined.py          final report: CIs, per-group false alarms, errors
hwml/summarize_results.py        figures and LaTeX tables for final_v1 / controlled_v2
hwml/finetune_combined.py        fine-tuning helpers (Enc, WeightedTrainer) used by the scripts above
hwml/train_final.py              one model on all labelled data (active learning, demo)
hwml/score_pool.py, select_batch.py   active learning
hwml/predict.py                  demo: score new messages
hwml/make_annotation_sheet.py, merge_gold.py   annotation workbooks, label import
hwml/zero_shot.py                HAYAA used as-is (baseline; also a committee member in score_pool)
hwml/baselines.py, cv.py         majority / TF-IDF baselines and the CV of the earlier pipeline
                                 (kept in hwml/: zero_shot and score_pool import them)
hwml/common.py                   paths, Arabic text cleaning, label mapping, model loading
legacy/                          earlier pipeline (Runs 1-4, AI labels, gold.csv): prepare_data,
                                 finetune, evaluate, ensemble, hybrid. Kept for the record; not
                                 runnable from there. Results in docs/experiment_log.md.
```

Results: `results/thresholds/final_v1/` (reference run), `results/controlled/controlled_v2/` (model
selection), `results/thresholds/final_v2_*/` and `results/final/` (final numbers),
`results/summary/` (figures and tables).
