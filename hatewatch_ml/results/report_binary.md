# HateWatch model comparison (binary) - 2026-12-05

> Test set: **177 human-labelled messages** (60 hate), 5-fold cross-validation grouped by post - every message is predicted by a model that never saw it. Annotator: Marlene.
> The enriched sample over-represents likely hate: precision and false-alarm rates on real data will be worse; recall and the ranking of models carry over.
> 95% bootstrap CI for hate-F1: overlapping intervals = no demonstrated difference.

## Main comparison

| model                           |   n |   n_hate |   hate_precision |   hate_recall |   hate_f1 | hate_f1_ci   |   macro_f1 |   hate_pr_auc |   false_alarm_rate |   flag_rate |
|:--------------------------------|----:|---------:|-----------------:|--------------:|----------:|:-------------|-----------:|--------------:|-------------------:|------------:|
| marbert_v2_binary_mean          | 177 |       60 |            0.678 |         0.667 |     0.672 | [0.57, 0.76] |      0.753 |         0.687 |              0.162 |       0.333 |
| hayaa_binary                    | 177 |       60 |            0.568 |         0.767 |     0.652 | [0.55, 0.74] |      0.711 |         0.705 |              0.299 |       0.458 |
| marbert_ctx_binary_ctx_mean     | 177 |       60 |            0.593 |         0.583 |     0.588 | [0.47, 0.68] |      0.69  |         0.712 |              0.205 |       0.333 |
| marbert_v2_binary_enriched_mean | 177 |       60 |            0.506 |         0.683 |     0.582 | [0.47, 0.67] |      0.652 |         0.651 |              0.342 |       0.458 |
| marbert_v2_binary_human_mean    | 177 |       60 |            0.422 |         0.767 |     0.544 | [0.45, 0.63] |      0.564 |         0.538 |              0.538 |       0.616 |
| tfidf_binary_human              | 177 |       60 |            0.625 |         0.417 |     0.5   | [0.37, 0.61] |      0.652 |         0.696 |              0.128 |       0.226 |
| tfidf_binary_enriched           | 177 |       60 |            0.639 |         0.383 |     0.479 | [0.35, 0.59] |      0.643 |         0.696 |              0.111 |       0.203 |
| tfidf_3class                    | 177 |       60 |            0.656 |         0.35  |     0.457 | [0.33, 0.57] |      0.633 |         0.633 |              0.094 |       0.181 |
| tfidf_binary                    | 177 |       60 |            0.72  |         0.3   |     0.424 | [0.29, 0.54] |      0.621 |         0.659 |              0.06  |       0.141 |
| marbert_v2_binary_ai_mean       | 177 |       60 |            0.667 |         0.233 |     0.346 | [0.20, 0.47] |      0.576 |         0.568 |              0.06  |       0.119 |
| tfidf_binary_ai                 | 177 |       60 |            0.846 |         0.183 |     0.301 | [0.16, 0.43] |      0.56  |         0.588 |              0.017 |       0.073 |
| majority_binary                 | 177 |       60 |            0     |         0     |     0     | [0.00, 0.00] |      0.398 |         0.339 |              0     |       0     |

## MARBERT across seeds

| model                      |   seeds |   hate_f1_mean |   hate_f1_std |   macro_f1_mean |
|:---------------------------|--------:|---------------:|--------------:|----------------:|
| marbert_ctx_binary_ctx     |       3 |          0.611 |         0.039 |           0.704 |
| marbert_v2_binary          |       3 |          0.663 |         0.029 |           0.75  |
| marbert_v2_binary_ai       |       3 |          0.411 |         0.024 |           0.607 |
| marbert_v2_binary_enriched |       3 |          0.559 |         0.018 |           0.626 |
| marbert_v2_binary_human    |       3 |          0.526 |         0.023 |           0.546 |

## Hate-F1 by platform

| model                           |   facebook (n=77) |   x (n=100) |
|:--------------------------------|------------------:|------------:|
| marbert_v2_binary_mean          |              0.68 |        0.67 |
| hayaa_binary                    |              0.59 |        0.7  |
| marbert_ctx_binary_ctx_mean     |              0.53 |        0.62 |
| marbert_v2_binary_enriched_mean |              0.52 |        0.63 |
| marbert_v2_binary_human_mean    |              0.47 |        0.6  |
| tfidf_binary_human              |              0.49 |        0.51 |
| tfidf_binary_enriched           |              0.5  |        0.47 |
| tfidf_3class                    |              0.48 |        0.44 |
| tfidf_binary                    |              0.41 |        0.43 |
| marbert_v2_binary_ai_mean       |              0.34 |        0.35 |
| tfidf_binary_ai                 |              0.17 |        0.37 |
| majority_binary                 |              0    |        0    |

## Hate-F1 by searched group

| model                           |   Alawites (n=40) |   Bedouins / Tribes (n=32) |   Druze (n=38) |   Kurds (n=35) |   Sunnis (n=32) |
|:--------------------------------|------------------:|---------------------------:|---------------:|---------------:|----------------:|
| marbert_v2_binary_mean          |              0.68 |                       0.4  |           0.67 |           0.44 |            0.81 |
| hayaa_binary                    |              0.77 |                       0.24 |           0.65 |           0.5  |            0.76 |
| marbert_ctx_binary_ctx_mean     |              0.68 |                       0.31 |           0.59 |           0.44 |            0.62 |
| marbert_v2_binary_enriched_mean |              0.64 |                       0.29 |           0.71 |           0.25 |            0.67 |
| marbert_v2_binary_human_mean    |              0.62 |                       0.3  |           0.63 |           0.21 |            0.65 |
| tfidf_binary_human              |              0.67 |                       0    |           0.44 |           0    |            0.57 |
| tfidf_binary_enriched           |              0.65 |                       0    |           0.27 |           0    |            0.59 |
| tfidf_3class                    |              0.67 |                       0.25 |           0.22 |           0    |            0.45 |
| tfidf_binary                    |              0.53 |                       0.25 |           0.24 |           0    |            0.57 |
| marbert_v2_binary_ai_mean       |              0.38 |                       0.25 |           0.56 |           0    |            0.24 |
| tfidf_binary_ai                 |              0.47 |                       0.25 |           0.14 |           0    |            0.24 |
| majority_binary                 |              0    |                       0    |           0    |           0    |            0    |

## False-alarm rate by searched group (share of NON-hate messages flagged as hate)

Ethics check: a much higher rate for one community means normal posts about it get flagged.

| model                           |   Alawites (n=40) |   Bedouins / Tribes (n=32) |   Druze (n=38) |   Kurds (n=35) |   Sunnis (n=32) |
|:--------------------------------|------------------:|---------------------------:|---------------:|---------------:|----------------:|
| marbert_v2_binary_mean          |              0.28 |                       0.04 |           0.2  |           0.1  |            0.28 |
| hayaa_binary                    |              0.39 |                       0.32 |           0.32 |           0.16 |            0.39 |
| marbert_ctx_binary_ctx_mean     |              0.17 |                       0.16 |           0.24 |           0.1  |            0.44 |
| marbert_v2_binary_enriched_mean |              0.44 |                       0.2  |           0.2  |           0.32 |            0.67 |
| marbert_v2_binary_human_mean    |              0.78 |                       0.4  |           0.44 |           0.42 |            0.83 |
| tfidf_binary_human              |              0.22 |                       0.08 |           0.04 |           0.06 |            0.33 |
| tfidf_binary_enriched           |              0.28 |                       0.08 |           0    |           0.03 |            0.28 |
| tfidf_3class                    |              0.22 |                       0    |           0.12 |           0.03 |            0.17 |
| tfidf_binary                    |              0.17 |                       0    |           0.08 |           0.03 |            0.06 |
| marbert_v2_binary_ai_mean       |              0.22 |                       0    |           0    |           0.06 |            0.06 |
| tfidf_binary_ai                 |              0.06 |                       0    |           0    |           0    |            0.06 |
| majority_binary                 |              0    |                       0    |           0    |           0    |            0    |

## Recall by annotated target (hate messages only)

| model                           |   Alawites (n=14) |   Bedouins / Tribes (n=2) |   Christians (n=1) |   Druze (n=11) |   Kurds (n=4) |   Several groups (n=15) |   Shia (n=1) |   Sunnis (n=10) |   Women (n=2) |
|:--------------------------------|------------------:|--------------------------:|-------------------:|---------------:|--------------:|------------------------:|-------------:|----------------:|--------------:|
| marbert_v2_binary_mean          |              0.5  |                       0.5 |                  1 |           0.64 |          0.25 |                    0.8  |            0 |             0.9 |           1   |
| hayaa_binary                    |              0.71 |                       1   |                  1 |           0.64 |          0.75 |                    0.8  |            0 |             0.9 |           1   |
| marbert_ctx_binary_ctx_mean     |              0.5  |                       1   |                  1 |           0.36 |          0.25 |                    0.8  |            0 |             0.7 |           0.5 |
| marbert_v2_binary_enriched_mean |              0.5  |                       0.5 |                  1 |           0.64 |          0.25 |                    0.87 |            0 |             0.9 |           1   |
| marbert_v2_binary_human_mean    |              0.64 |                       0.5 |                  1 |           0.73 |          0.25 |                    0.93 |            0 |             1   |           1   |
| tfidf_binary_human              |              0.36 |                       0.5 |                  1 |           0.18 |          0    |                    0.67 |            0 |             0.5 |           0.5 |
| tfidf_binary_enriched           |              0.36 |                       0   |                  0 |           0.09 |          0    |                    0.67 |            0 |             0.6 |           0.5 |
| tfidf_3class                    |              0.5  |                       0   |                  0 |           0    |          0.25 |                    0.53 |            0 |             0.5 |           0   |
| tfidf_binary                    |              0.29 |                       0   |                  0 |           0    |          0.25 |                    0.6  |            0 |             0.4 |           0   |
| marbert_v2_binary_ai_mean       |              0.21 |                       0   |                  0 |           0.27 |          0.25 |                    0.4  |            0 |             0.1 |           0   |
| tfidf_binary_ai                 |              0.21 |                       0   |                  0 |           0    |          0.25 |                    0.4  |            0 |             0.1 |           0   |
| majority_binary                 |              0    |                       0   |                  0 |           0    |          0    |                    0    |            0 |             0   |           0   |

## Recall by incitement level (hate messages only)

| model                           |   0.0 (n=17) |   1.0 (n=33) |   2.0 (n=9) |   3.0 (n=1) |
|:--------------------------------|-------------:|-------------:|------------:|------------:|
| marbert_v2_binary_mean          |         0.76 |         0.7  |        0.44 |           0 |
| hayaa_binary                    |         0.82 |         0.7  |        0.89 |           1 |
| marbert_ctx_binary_ctx_mean     |         0.59 |         0.55 |        0.67 |           1 |
| marbert_v2_binary_enriched_mean |         0.65 |         0.67 |        0.89 |           0 |
| marbert_v2_binary_human_mean    |         0.76 |         0.7  |        1    |           1 |
| tfidf_binary_human              |         0.47 |         0.42 |        0.22 |           1 |
| tfidf_binary_enriched           |         0.53 |         0.33 |        0.22 |           1 |
| tfidf_3class                    |         0.35 |         0.36 |        0.33 |           0 |
| tfidf_binary                    |         0.41 |         0.27 |        0.22 |           0 |
| marbert_v2_binary_ai_mean       |         0.06 |         0.27 |        0.44 |           0 |
| tfidf_binary_ai                 |         0.18 |         0.18 |        0.22 |           0 |
| majority_binary                 |         0    |         0    |        0    |           0 |

## Confusion matrix - marbert_v2_binary_mean

|               |   pred not_hate |   pred hate |
|:--------------|----------------:|------------:|
| true not_hate |              98 |          19 |
| true hate     |              20 |          40 |

Misclassified messages with the annotator's notes: `results/errors_marbert_v2_binary_mean.csv` (39 rows).
