# HateWatch Syria: hate speech classifier (MARBERTv2)

Fine-tunes MARBERTv2 on Syrian social media messages and compares it with simpler baselines,
using **5-fold cross-validation on human-labelled messages**.

> **Restricted internal data.** `data/`, `annotation/` and `results/errors_*.csv` contain real posts
> (names may remain). `.gitignore` keeps them out of GitHub; share only code, IDs and labels.

## The data

| Source (`source` column) | Rows | Labels |
|---|---|---|
| `workbook`: first export (Facebook + X) | 767 | AI labels |
| `review400`: 42 new Facebook posts + newer AI labels for 358 workbook rows | 400 | AI labels, 5 categories |
| `enriched`: 400 messages across 5 searched groups (Alawites, Druze, Kurds, Bedouins/Tribes, Sunnis); comments come with their parent post | 400 | AI labels for 255; **human labels from the annotator** |

All labels use 5 categories: **hate / offensive / normal / unsure / not usable**. Models use:

| 5 categories | binary (main task) | 3class |
|---|---|---|
| hate | 1 | 2 |
| offensive | 0 | 1 |
| normal | 0 | 0 |
| unsure, not usable | not used | not used |

A **human label always wins** over an AI label for the same message.

## How evaluation works

- **Test set = every human-labelled message** with a usable label (currently 177, of which 60 are hate).
- **5-fold cross-validation** (`hwml/cv.py`). The human-labelled messages are split into 5 folds with
  the same share of hate in each, and a post and its comments always in the same fold. For each fold, a model is
  trained on everything else (the other human labels + all AI-labelled messages, minus duplicates
  and messages from the tested posts) and predicts the held-out fold. So every human-labelled message
  is predicted exactly once, by a model that never saw it.
- **Ablation, "do cheap AI labels help when human labels are scarce?":** `--train-source human` / `ai` trains on only one kind of label; `enriched` keeps the human labels + the AI labels of the enriched extraction, dropping the Alawite-focused first extraction.
- **Validation** inside each fold (early stopping, decision threshold) uses 20% of the human-labelled
  training posts.
- **3 seeds per fold** for MARBERT; report the mean ± std, never the best seed.
- **95% bootstrap CIs** on hate-F1, plus breakdowns by platform, searched group, annotated target and
  incitement level, and the **false-alarm rate per community** (ethics check).

## Pipeline

| Step | Command | GPU |
|---|---|---|
| 1. Merge + clean | `python -m hwml.prepare_data data/raw/HateWatch_Facebook_X_annotations.xlsx --review400 data/raw/HateWatch_5classes_400.xlsx --review200 data/raw/HateWatch_5classes_200.xlsx --enriched data/raw/HateWatch_400_hate_enriched_review.xlsx` | no |
| 2. Annotation sheets | `python -m hwml.make_annotation_sheet --enriched <blind.xlsx> <review.xlsx>` | no |
| 3. Human labels | `python -m hwml.merge_gold annotation/HateWatch_enriched_400_Marlene_2.xlsx --name Marlene` | no |
| 4a. Baselines | `python -m hwml.baselines majority` · `tfidf [--train-source human\|ai] [--scheme 3class]` | no |
| 4b. Lexicon (hackathon prototype) | `python -m hwml.baselines lexicon --repo ../hatewatch --score-fn src.keywords:<fn>` | no |
| 4c. Existing model as-is | `python -m hwml.zero_shot hayaa` | yes |
| 5. Fine-tune | `python -m hwml.finetune [--train-source human\|ai] [--context --tag ctx] [--scheme 3class]` | yes |
| 6. Compare | `python -m hwml.evaluate [--scheme 3class]` | no |

Steps 1–3 and the TF-IDF baselines are already done in this folder. For the GPU steps use
`HateWatch_MARBERT.ipynb` on gnoto (kernel **Python (hatewatch)**), or `sbatch run_kuma.sh` on Kuma
(one-time setup instructions are at the top of the script). On Kuma keep the data in your home, not in
`/work/cs-433`.

**When more messages are labelled,** rerun step 3 and then steps 4–6. The folds and training sets update
automatically.

## Fine-tuning settings (`hwml/finetune.py`)

MARBERTv2 (`UBC-NLP/MARBERTv2`), max 128 tokens, AdamW, learning rate 2e-5 with 10% linear warmup then
linear decay, weight decay 0.01, batch 16, up to 6 epochs with early stopping (patience 2, on validation
macro-F1), class-weighted cross-entropy (weight = n / (k · n_class)), binary threshold tuned on
validation (grid 0.05–0.95), fp16 on GPU, seeds 1/2/3.

## Known limitations

- One annotator so far: no inter-annotator agreement yet (`merge_gold` computes kappa once a second
  person labels the same rows).
- The enriched sample over-represents likely hate (~34% hate), so precision and false-alarm rates on
  real data will be worse than reported.
- Few hate examples per community (e.g. 4 targeting Kurds): per-group scores are indicative only.
- The Levantine incitement model on Hugging Face uses a custom, undocumented format and is not used.

## Files

```
hwml/common.py                 paths, Arabic cleaning, label mapping, model loading
hwml/prepare_data.py           step 1
hwml/make_annotation_sheet.py  step 2 (Instructions, Codebook incl. incitement scale, Annotate, Progress)
hwml/merge_gold.py             step 3 (+ AI vs human agreement, kappa between annotators)
hwml/cv.py                     cross-validation folds shared by all models
hwml/baselines.py              majority, TF-IDF + logistic regression, wrapper for the lexicon
hwml/zero_shot.py              existing models used without training (HAYAA)
hwml/finetune.py               MARBERTv2 fine-tuning
hwml/evaluate.py               comparison, CIs, per-group breakdowns, error file
```
