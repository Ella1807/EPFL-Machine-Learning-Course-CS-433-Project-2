# HateWatch Syria: hate speech classifier (MARBERTv2)

Fine-tunes MARBERTv2 on our Phoenix exports and compares it with existing Arabic models.
Everything already runs **before** the human labels exist (using AI labels as provisional stand-ins).
When the annotations come back, you rerun three commands and get real numbers.

> **Restricted internal data.** `data/` and `annotation/` contain real posts (names may remain).
> Don't push them to a public repo or to the Hugging Face Hub.

## The data

| Source | Rows | Labels |
|---|---|---|
| `HateWatch_Facebook_X_annotations.xlsx` (first workbook) | 767 | old AI labels |
| `HateWatch_5classes_400.xlsx` (teammate's review) | 400 (358 from the workbook + 42 new Facebook posts) | newer AI labels, 5 categories |
| `HateWatch_5classes_200.xlsx` | 200, a subset of the 400 | same |

All labels use the same **5 categories**: hate / offensive / normal / unsure / not usable.
Models are trained on one of two schemes derived from them:

| 5 categories | binary (main task) | 3class (side experiment) |
|---|---|---|
| hate | 1 | 2 |
| offensive | 0 | 1 |
| normal | 0 | 0 |
| unsure, not usable | dropped | dropped |

For each row, the label used is: **human label > teammate's 5-class AI label > old AI label**.

## The split

| Part | Rows | Used for |
|---|---|---|
| **test** = the teammate's 200 | 200 | grading every model; human-labelled first |
| **extra** = the other 200 of the 400 | 200 | training; human labels replace AI ones when done |
| rest of the workbook | ~370 | training with AI labels |
| excluded | 37 | unusable text or duplicates |

## Pipeline

| Step | Command | GPU |
|---|---|---|
| 1. Merge + clean + split | `python -m hwml.prepare_data data/raw/HateWatch_Facebook_X_annotations.xlsx --review400 data/raw/HateWatch_5classes_400.xlsx --review200 data/raw/HateWatch_5classes_200.xlsx` | no |
| 2. Annotation sheets | `python -m hwml.make_annotation_sheet` | no |
| 3. Human labels in | `python -m hwml.merge_gold filled_400.xlsx [filled_200_second_person.xlsx]` | no |
| 4a. TF-IDF baseline | `python -m hwml.baselines tfidf [--scheme 3class]` | no |
| 4b. Lexicon baseline | `python -m hwml.baselines lexicon --repo ../hatewatch --score-fn src.keywords:<fn>` | no |
| 4c. Existing models | `python -m hwml.zero_shot hayaa` / `levantine` | yes (Colab) |
| 5. Fine-tune | `python -m hwml.finetune` (variants below) | yes (Colab) |
| 6. Compare | `python -m hwml.evaluate [--scheme 3class]` | no |

Steps 1, 2 and 4a are already done in this folder. To run the GPU steps, either:
- open `HateWatch_MARBERT.ipynb` on **gnoto** (EPFL) or Colab and run top to bottom, or
- on the **Kuma** cluster: one-time setup at the top of `run_kuma.sh`, then `sbatch run_kuma.sh`.
Prefer EPFL machines (gnoto, Kuma): the data is restricted. On Kuma keep it in your home, not in the
shared `/work/cs-433`.

## Annotation sheets (`annotation/`)

- `HateWatch_annotation_400.xlsx`: for the main annotator. **Rows 1–200 are the test set**; if she
  stops there, the test set is complete. Rows 201–400 become human training labels.
- `HateWatch_annotation_200.xlsx`: the same first 200 rows. Give it to a *second* Syrian Arabic speaker
  so `merge_gold` can measure agreement (Cohen's kappa). Low agreement means fixing the codebook.
- AI labels are hidden (blind review); they live in `provisional_labels_5class.csv`. The partial English
  translations are left out because they exist almost only for hateful rows and would hint at the answer.
- The codebook uses the teammate's 5 definitions.

## Key design decisions

- **Test set = the teammate's 200**: it's the set a human checks first, and it's balanced (~100 hate).
  Because it's ~half hate, **precision on real data will be lower** than in the report; recall and the
  ranking of models carry over.
- **Leakage**: identical / near-identical texts never sit in both train and test. Other comments from the
  same Facebook thread *may* (every thread has comments in the test set; excluding whole threads would
  cost ~124 training rows). Small, known optimism on Facebook comments.
- **Light text cleaning only** (masks → `USER`/`URL`, strip tatweel/diacritics, cap repeated letters):
  MARBERT was pre-trained on raw tweets.
- **Class imbalance** in training (~14% hate) → weighted loss; binary threshold chosen on a validation
  split taken from training.
- **3 seeds per run** + their average, and **bootstrap 95% CIs**: with this little data, single runs and
  small differences are noise.

## Fine-tuning variants worth comparing

```bash
python -m hwml.finetune                                  # MARBERTv2, binary
python -m hwml.finetune --init levantine --tag lev       # start from the Levantine incitement model
python -m hwml.finetune --context --tag ctx              # parent post / topic as 2nd input
python -m hwml.finetune --scheme 3class                  # normal / offensive / hate
```

## After the human labels come back

```bash
python -m hwml.merge_gold annotation/filled_400.xlsx annotation/filled_200.xlsx
# then rerun baselines + finetune (they now train on the human labels too) and:
python -m hwml.evaluate
```

`merge_gold` also prints a table of **AI label vs human label**. That tells you whether the AI-labelled
training rows can be trusted.

## Known data gap: no Facebook hate in training

All 18 Facebook messages labelled hate are in the test set (the teammate's 200), so training has
**zero** Facebook hate examples. That's why TF-IDF finds 3 of 18 Facebook hate messages (F1 ≈ 0.3)
vs F1 ≈ 0.84 on X. Fix: label more Facebook data from Phoenix (or move half of the 18 to training).

## Files

```
hwml/common.py                 paths, cleaning, 5-category label mapping, human-over-AI training labels
hwml/prepare_data.py           step 1
hwml/make_annotation_sheet.py  step 2 (sheet layout: Instructions, Codebook, Annotate, Progress)
hwml/merge_gold.py             step 3
hwml/baselines.py              TF-IDF + wrapper for the repo's lexicon scorer
hwml/zero_shot.py              HAYAA, Levantine incitement detector (prints label names: check them)
hwml/finetune.py               MARBERTv2 fine-tuning
hwml/evaluate.py               comparison table, CIs, per-platform scores, confusion matrix, error file
data/processed/dataset.csv     merged + cleaned data with the split (raw files go in data/raw/)
```
