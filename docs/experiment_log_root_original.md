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


## Run 3 - 2026-12-05 - MARBERT + HAYAA, 5-fold CV on human labels (177 rows, 60 hate), gnoto

MARBERTv2, 3 seeds x 5 folds per variant; `_mean` = seed-averaged probabilities.

| model | precision | recall | hate-F1 | 95% CI | PR-AUC | false-alarm rate | flag rate |
|---|---|---|---|---|---|---|---|
| MARBERT, human + all AI labels | 0.678 | 0.667 | **0.672** | [0.57, 0.76] | 0.687 | 0.162 | 0.333 |
| HAYAA (as-is) | 0.568 | 0.767 | 0.652 | [0.55, 0.74] | 0.705 | 0.299 | 0.458 |
| MARBERT + parent post (--context) | 0.593 | 0.583 | 0.588 | [0.47, 0.68] | 0.712 | 0.205 | 0.333 |
| MARBERT, human + enriched AI | 0.506 | 0.683 | 0.582 | [0.47, 0.67] | 0.651 | 0.342 | 0.458 |
| MARBERT, human only | 0.422 | 0.767 | 0.544 | [0.45, 0.63] | 0.538 | 0.538 | 0.616 |
| TF-IDF, human only | 0.625 | 0.417 | 0.500 | [0.37, 0.61] | 0.696 | 0.128 | 0.226 |
| TF-IDF, human + all AI | 0.720 | 0.300 | 0.424 | [0.29, 0.54] | 0.659 | 0.060 | 0.141 |
| MARBERT, AI only | 0.667 | 0.233 | 0.346 | [0.20, 0.47] | 0.568 | 0.060 | 0.119 |
| TF-IDF, AI only | 0.846 | 0.183 | 0.301 | [0.16, 0.43] | 0.588 | 0.017 | 0.073 |
| majority | 0 | 0 | 0 | - | 0.339 | 0 | 0 |

Seed spread (hate-F1 mean +- std over 3 single-seed runs): all 0.663 +- 0.029; enriched 0.559 +- 0.018;
human 0.526 +- 0.023; ai 0.411 +- 0.024; context 0.611 +- 0.039.

**Findings**
1. MARBERT (all labels) is the best F1 and clearly beats TF-IDF trained the same way (CIs don't overlap with
   0.424). It ties with HAYAA used as-is, which flags far more (false-alarm 0.30 vs 0.16).
2. "Do cheap AI labels help?" - opposite answers per model: TF-IDF does best on human labels only, MARBERT
   does best with all AI labels added (0.67 vs 0.54 human-only). AI labels alone fail for both (recall
   0.18-0.23). -> AI labels help MARBERT as extra volume but cannot replace human labels. Human-only MARBERT
   (~142 rows/fold) over-flags (false-alarm 0.54): too little data. Dropping the Alawite-focused first
   extraction did not help (0.58 < 0.67), also on non-Alawite groups. CIs overlap -> indicative.
3. PR-AUC (threshold-free ranking) is similar for most models (0.65-0.71): much of the F1 gap is where the
   threshold lands. Thresholds tuned per fold on ~30 validation rows vary 0.05-0.95 -> unstable.
4. Context (parent post) hurt: 0.59 vs 0.67; on comments 0.41 vs 0.65 F1 (43 test comments). Likely
   truncation: 128 tokens shared between comment and parent post.
5. Per group (MARBERT all): hate-F1 Sunnis 0.81, Alawites 0.68, Druze 0.67, Kurds 0.44 (4 hate),
   Bedouins 0.40 (7 hate). False-alarm rate Alawites 0.28, Sunnis 0.28, Druze 0.20, Kurds 0.10,
   Bedouins 0.04 -> normal posts about Alawites/Sunnis are flagged ~7x more than about Bedouins (ethics).
6. Incitement recall (MARBERT all): level 0 0.76, level 1 0.70, level 2 (exclusion) 0.44 (n=9).

**Error analysis (MARBERT all, 39 errors: 19 false alarms, 20 missed)**
- False alarms: insults aimed at individuals / politicians (offensive, not identity-based); posts that mention
  or defend a community, report someone else's hate, or use a slur sarcastically (identity-term bias);
  a few borderline gold labels (attacks on "Hijri's Druze militias" labelled not hate).
- Missed: hate expressed through a political proxy (Hijri -> Druze, SDF/"Qasad" -> Kurds) or hashtags
  ("Faz'at al-Asha'ir"); generalising claims without slurs ("Kurds are intruders"); one explicit
  genocidal wish (HWE-216, nuclear bomb on Sunnis) missed by every model.

## Annotation complete - 2026-12-06 - Marlene, 400/400

- 101 hate · 50 offensive · 187 normal · 19 unsure · 43 not usable → 338 usable (101 hate).
  Test set after deduplication: **336 messages, 99 hate** (one hate post appeared 3x; one copy kept).
- She revised 10 of her first 217 labels (e.g. HWE-059, HWE-204, HWE-279 hate → normal; HWE-101 normal → hate):
  ~5% self-disagreement on borderline cases.
- Hate targets: several groups 30, Sunnis 21, Alawites 20, Druze 11, Kurds 8, Bedouins 4, Shia 3, Women 2.
  Incitement: 0 = 29, 1 = 56, 2 = 15, 3 = 1.
- AI vs human (212 comparable rows): agreement 92%, kappa 0.79; AI precision 0.87, recall 0.82.
- Per fold now: train ~805 (≈270 human + 537 AI), test ~67 (≈20 hate).
- `--train-source enriched` now equals `human` (all enriched rows are human-labelled) → dropped.
- Run 3 MARBERT predictions are invalid for the new test set → rerun needed.

## Run 4a - 2026-12-06 - TF-IDF baselines on 336 human labels

| model | precision | recall | hate-F1 | 95% CI | PR-AUC | false-alarm |
|---|---|---|---|---|---|---|
| TF-IDF, human only | 0.652 | 0.434 | 0.521 | [0.42, 0.61] | 0.603 | 0.097 |
| TF-IDF 3-class (as binary) | 0.630 | 0.343 | 0.444 | [0.35, 0.54] | 0.590 | 0.084 |
| TF-IDF, human + AI | 0.652 | 0.303 | 0.414 | [0.31, 0.50] | 0.590 | 0.068 |
| TF-IDF, AI only | 0.737 | 0.141 | 0.237 | [0.14, 0.34] | 0.552 | 0.021 |
| majority | 0 | 0 | 0 | - | 0.295 | 0 |

Same pattern as before for TF-IDF: human labels best, AI labels lower recall.

## Run 4b - 2026-12-06 - MARBERT + HAYAA on 336 human labels (99 hate), gnoto

5-fold CV grouped by post, 3 seeds, threshold tuned on validation. Seed-averaged probabilities (`_mean`).

| model | precision | recall | hate-F1 | 95% CI | PR-AUC | false-alarm |
|---|---|---|---|---|---|---|
| MARBERT init from HAYAA, human + AI | 0.640 | 0.646 | **0.643** | [0.56, 0.71] | **0.691** | 0.152 |
| MARBERT, human + AI | 0.604 | 0.677 | 0.638 | [0.56, 0.71] | 0.671 | 0.186 |
| HAYAA zero-shot | 0.519 | 0.808 | 0.632 | [0.56, 0.69] | 0.634 | 0.312 |
| MARBERT + context (256 tokens) | 0.534 | 0.707 | 0.609 | [0.53, 0.67] | 0.679 | 0.257 |
| MARBERT, human only | 0.528 | 0.667 | 0.589 | [0.51, 0.66] | 0.592 | 0.249 |
| TF-IDF, human only | 0.652 | 0.434 | 0.521 | [0.42, 0.61] | 0.603 | 0.097 |
| MARBERT, AI only | 0.667 | 0.384 | 0.487 | [0.39, 0.57] | 0.626 | 0.080 |

Seed std of hate-F1: 0.006-0.024 (stable). Comparison with Run 3 (0.672 on 177 rows): different, larger test set, CIs overlap; the 336-row numbers are the reference.

Findings:
- Top 4 (HAYAA-init, MARBERT, HAYAA zero-shot, context) have overlapping CIs: no demonstrated difference in hate-F1. All fine-tuned variants except AI-only beat TF-IDF human+AI and AI-only.
- Fine-tuning mainly buys precision: HAYAA zero-shot has the highest recall (0.81) but flags 31% of non-hate; HAYAA-init fine-tuned halves that (15%) at similar F1, and has the best PR-AUC.
- AI labels still help as extra volume (human+AI 0.638 > human only 0.589) but cannot replace human labels (AI only 0.487, high precision, low recall).
- Context at 256 tokens: F1 below no-context, but PR-AUC higher (0.679 vs 0.671): ranking is fine, the tuned threshold is worse. Not a clear gain.
- Posts vs comments: comments are harder (HAYAA-init hate-F1 0.51 on comments vs 0.69 on posts; false alarm 0.30 vs 0.11).
- Per group: HAYAA-init fixes Kurds (F1 0.67 vs 0.45, recall on Kurd-targeted hate 0.75 vs 0.12) but misses more Alawite-targeted hate (recall 0.45 vs 0.65). Bedouins/Tribes weak everywhere (6 hate rows, F1 0.2-0.36).
- Ethics (false-alarm by searched group, HAYAA-init): Alawites 0.29, Sunnis 0.26, Druze 0.18, Kurds 0.08, Bedouins 0.05. Human-only MARBERT flags 58% of non-hate Sunni messages. Normal posts about Alawites/Sunnis are flagged far more often.
- Incitement: implicit/dehumanising (level 1, n=56) is hardest for HAYAA-init (recall 0.59); level 3 has n=1, nothing can be concluded.
- Errors (HAYAA-init, 71): 36 false alarms (news reporting, criticism of armed forces/regime, sarcastic defence quoting a slur, multi-group posts), 35 misses (dehumanising metaphors such as "cancer", "terrorists", traitor/ally-of-Israel framing, HWE-216 nuke on Sunnis missed again, generalisation from one person to a whole group).
- Thresholds of HAYAA-init still swing 0.05-0.95 across folds: validation sets (~55 human rows) are too small to tune reliably.
- Technical note: with --train-source ai the training set is identical in every fold (no AI-only row is ever in test), so the 5 folds are 5 copies of the same model. Not a bug in the scores; could train once.

## Next
- Threshold stability: rerun best model with --no-threshold (0.5), or one global threshold from pooled validation predictions.
- Ensemble: average probabilities of HAYAA-init and MARBERT (different per-group strengths: Kurds vs Alawites).
- Two-stage or down-weighted AI rows (AI labels help as volume, hurt as truth).
- Second annotator on borderline cases (militia/political actor vs community, news reporting, quoted slurs) -> codebook rule + inter-annotator kappa.
- More human labels for Bedouins/Tribes and comments; learning curve.
