# HateWatch ML - experiment log

Chronological record of runs and decisions. Newest last.

---

## Run 1 - 2026-11-30 - provisional, scored against AI labels

**Setup**
- Data: first workbook (767 rows) + 5-class review (42 new FB posts, newer AI labels). 1,209 → usable after cleaning.
- Test set: the teammate's 200-row review sample (fixed split); 163 rows with a usable AI label (90 hate).
- **Test labels were AI labels**, not human: numbers measure agreement with the AI annotator.
- Training: ~314 rows (45 hate) after validation split; validation 65 rows (7 hate).
- Models: TF-IDF + logistic regression, HAYAA (used as-is), MARBERTv2 fine-tuned (3 seeds), run on gnoto.

**Results (binary, test = 163 rows, 90 hate, AI labels)**

| model | precision | recall | hate-F1 | 95% CI | macro-F1 | PR-AUC | F1 X | F1 Facebook | flag rate |
|---|---|---|---|---|---|---|---|---|---|
| MARBERT seed 1 | 0.792 | 0.889 | 0.838 | [0.78, 0.89] | 0.804 | 0.829 | 0.866 | 0.706 | 0.62 |
| HAYAA (as-is) | 0.741 | 0.956 | 0.835 | [0.78, 0.89] | 0.776 | 0.852 | 0.854 | 0.762 | 0.712 |
| TF-IDF 3-class (scored as binary) | 0.859 | 0.744 | 0.798 | [0.72, 0.86] | 0.791 | 0.881 | 0.863 | 0.364 | 0.479 |
| **MARBERT mean of 3 seeds** | 0.829 | 0.756 | **0.791** | [0.72, 0.85] | 0.778 | 0.826 | 0.822 | 0.615 | 0.503 |
| MARBERT seed 3 | 0.844 | 0.722 | 0.778 | [0.71, 0.84] | 0.773 | 0.811 | 0.831 | 0.48 | 0.472 |
| MARBERT seed 2 | 0.853 | 0.711 | 0.776 | [0.71, 0.84] | 0.773 | 0.825 | 0.823 | 0.50 | 0.46 |
| TF-IDF binary | 0.873 | 0.689 | 0.770 | [0.69, 0.84] | 0.773 | 0.875 | 0.843 | 0.286 | 0.436 |

MARBERT seed 1 confusion matrix: TN 52, FP 21, FN 10, TP 80. Chosen threshold 0.425.
3-class TF-IDF: only 1 of 23 "offensive" messages correct.

**Observations**
- All models within overlapping CIs overall → no demonstrated difference.
- Training contained **zero Facebook hate**; MARBERT (0.62) and HAYAA (0.76) generalised to Facebook far better than TF-IDF (0.29–0.36).
- HAYAA flags 71% of messages ("toxic" ≠ hate) → many false alarms on real data.
- Large seed variance (0.78–0.84): threshold tuned on only 7 validation hate examples.
- Levantine incitement model could not be loaded (custom, undocumented weight format) → dropped.

---

## Decision - 2026-12-02/05

- New enriched sample of 400 messages across 5 searched groups (Alawites, Druze, Kurds, Bedouins/Tribes, Sunnis), comments with parent posts.
- Annotation sheet: STANCE replaced by an INCITEMENT scale 0–3 (none / implicit-dehumanising / exclusion / violence).
- Evaluation switched from a fixed AI-labelled test set to **5-fold cross-validation on human-labelled messages** (grouped by post).

## Annotation - 2026-12-05 - Marlene, enriched 400 (217 of 400 labelled)

- 60 hate · 34 offensive · 83 normal · 11 unsure · 29 not usable → 177 usable (60 hate).
- Every hate row has a target and incitement level: incitement 0 = 17, 1 = 33, 2 = 9, 3 = 1.
- **AI vs human (112 comparable rows):** agreement 89%, kappa 0.74; AI precision 0.84, AI recall 0.79. AI mostly misses hate it called "offensive".

## Run 2 - 2026-12-05 - baselines, 5-fold CV on human labels (177 rows, 60 hate)

| model | precision | recall | hate-F1 | 95% CI | macro-F1 | PR-AUC | false-alarm rate |
|---|---|---|---|---|---|---|---|
| TF-IDF, human labels only | 0.625 | 0.417 | 0.500 | [0.37, 0.61] | 0.652 | 0.696 | 0.128 |
| TF-IDF 3-class (as binary) | 0.656 | 0.350 | 0.457 | [0.33, 0.57] | 0.633 | 0.633 | 0.094 |
| TF-IDF, human + AI labels | 0.720 | 0.300 | 0.424 | [0.29, 0.54] | 0.621 | 0.659 | 0.060 |
| TF-IDF, AI labels only | 0.846 | 0.183 | 0.301 | [0.16, 0.43] | 0.560 | 0.588 | 0.017 |
| majority ("not hate") | 0 | 0 | 0 | – | 0.398 | 0.339 | 0 |

**Observations**
- Against human labels TF-IDF drops from 0.77 (run 1, AI labels) to 0.42–0.50 → run-1 scores were inflated by agreement with the AI annotator.
- Training on AI labels only → recall 0.18; human labels only → best. Hint that AI labels hurt (CIs overlap).
- TF-IDF (human+AI) hate-F1 by searched group: Alawites 0.53, Sunnis 0.57, Druze 0.24, Bedouins 0.25, Kurds 0.
- False-alarm rate (human-only TF-IDF) highest for Sunnis 0.33 and Alawites 0.22 → ethics check.


## Data collection summary (for the report)

1. First extraction: Facebook + X, keyword searches focused on Alawites (mostly Alawite women). 767 messages, AI-labelled.
2. Second sample: AI-labelled into 5 categories, 400 messages (358 from extraction 1 + 42 new Facebook posts), selected ~50/50 hate vs non-hate.
3. Human annotation sheets prepared for this sample, then replaced by the sample of step 4.
4. Enriched extraction: keywords for 5 groups (Alawites, Druze, Kurds, Bedouins/Tribes, Sunnis). 400 messages (200 FB / 200 X; 300 posts, 100 comments with parent post), enriched in likely hate.
5. Human annotation: Marlene, blind version, 217/400 labelled (177 usable, 60 hate): class + target + incitement 0-3.
6. Final dataset: 1,209 messages; 44 excluded; 823 with a usable label (177 human: 60 hate / 117 not; 646 AI: 164 hate / 482 not); 342 without usable label (302 AI unsure/none, 40 human unsure/not usable).
   Per CV fold: test ~35 human rows (12 hate); train ~785 (~142 human + ~643 AI).

## Run 2b - 2026-12-05 - TF-IDF, training without the first (Alawite-focused) extraction

`--train-source enriched` = human labels + AI labels of the enriched extraction only (~248 training rows per fold).

| TF-IDF trained on | hate-F1 | 95% CI | recall | precision |
|---|---|---|---|---|
| human only | 0.500 | [0.37, 0.61] | 0.417 | 0.625 |
| human + enriched AI | 0.479 | [0.35, 0.59] | 0.383 | 0.639 |
| human + all AI | 0.424 | [0.29, 0.54] | 0.300 | 0.720 |
| AI only | 0.301 | [0.16, 0.43] | 0.183 | 0.846 |

Pattern: the more AI-labelled (and Alawite-biased) data, the lower the recall. CIs overlap -> confirm with MARBERT.

## Next
- Run 3 (gnoto): HAYAA; MARBERT with --train-source all / human / enriched / ai; optional --context.
