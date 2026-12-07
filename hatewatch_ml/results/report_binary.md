# HateWatch model comparison (binary) - 2026-12-06

> Test set: **336 human-labelled messages** (99 hate), 5-fold cross-validation grouped by post - every message is predicted by a model that never saw it. Annotator: Marlene.
> The enriched sample over-represents likely hate: precision and false-alarm rates on real data will be worse; recall and the ranking of models carry over.
> 95% bootstrap CI for hate-F1: overlapping intervals = no demonstrated difference.

## Main comparison

| model                          |   n |   n_hate |   hate_precision |   hate_recall |   hate_f1 | hate_f1_ci   |   macro_f1 |   hate_pr_auc |   false_alarm_rate |   flag_rate |
|:-------------------------------|----:|---------:|-----------------:|--------------:|----------:|:-------------|-----------:|--------------:|-------------------:|------------:|
| marbert_hayaa_ft_binary_mean   | 336 |       99 |            0.64  |         0.646 |     0.643 | [0.56, 0.71] |      0.747 |         0.691 |              0.152 |       0.298 |
| marbert_v2_binary_mean         | 336 |       99 |            0.604 |         0.677 |     0.638 | [0.56, 0.71] |      0.737 |         0.671 |              0.186 |       0.33  |
| hayaa_binary                   | 336 |       99 |            0.519 |         0.808 |     0.632 | [0.56, 0.69] |      0.705 |         0.634 |              0.312 |       0.458 |
| marbert_ctx256_binary_ctx_mean | 336 |       99 |            0.534 |         0.707 |     0.609 | [0.53, 0.67] |      0.703 |         0.679 |              0.257 |       0.39  |
| marbert_v2_binary_human_mean   | 336 |       99 |            0.528 |         0.667 |     0.589 | [0.51, 0.66] |      0.692 |         0.592 |              0.249 |       0.372 |
| tfidf_binary_human             | 336 |       99 |            0.652 |         0.434 |     0.521 | [0.42, 0.61] |      0.683 |         0.603 |              0.097 |       0.196 |
| tfidf_binary_enriched          | 336 |       99 |            0.652 |         0.434 |     0.521 | [0.42, 0.61] |      0.683 |         0.603 |              0.097 |       0.196 |
| marbert_v2_binary_ai_mean      | 336 |       99 |            0.667 |         0.384 |     0.487 | [0.39, 0.57] |      0.666 |         0.626 |              0.08  |       0.17  |
| tfidf_3class                   | 336 |       99 |            0.63  |         0.343 |     0.444 | [0.35, 0.54] |      0.64  |         0.59  |              0.084 |       0.161 |
| tfidf_binary                   | 336 |       99 |            0.652 |         0.303 |     0.414 | [0.31, 0.50] |      0.626 |         0.59  |              0.068 |       0.137 |
| tfidf_binary_ai                | 336 |       99 |            0.737 |         0.141 |     0.237 | [0.14, 0.34] |      0.537 |         0.552 |              0.021 |       0.057 |
| majority_binary                | 336 |       99 |            0     |         0     |     0     | [0.00, 0.00] |      0.414 |         0.295 |              0     |       0     |

## MARBERT across seeds

| model                     |   seeds |   hate_f1_mean |   hate_f1_std |   macro_f1_mean |
|:--------------------------|--------:|---------------:|--------------:|----------------:|
| marbert_ctx256_binary_ctx |       3 |          0.598 |         0.008 |           0.697 |
| marbert_hayaa_ft_binary   |       3 |          0.645 |         0.014 |           0.749 |
| marbert_v2_binary         |       3 |          0.606 |         0.006 |           0.712 |
| marbert_v2_binary_ai      |       3 |          0.446 |         0.023 |           0.643 |
| marbert_v2_binary_human   |       3 |          0.541 |         0.024 |           0.656 |

## Hate-F1 by platform

| model                          |   facebook (n=154) |   x (n=182) |
|:-------------------------------|-------------------:|------------:|
| marbert_hayaa_ft_binary_mean   |               0.57 |        0.71 |
| marbert_v2_binary_mean         |               0.63 |        0.65 |
| hayaa_binary                   |               0.59 |        0.67 |
| marbert_ctx256_binary_ctx_mean |               0.57 |        0.64 |
| marbert_v2_binary_human_mean   |               0.54 |        0.63 |
| tfidf_binary_human             |               0.53 |        0.52 |
| tfidf_binary_enriched          |               0.53 |        0.52 |
| marbert_v2_binary_ai_mean      |               0.51 |        0.47 |
| tfidf_3class                   |               0.5  |        0.4  |
| tfidf_binary                   |               0.42 |        0.41 |
| tfidf_binary_ai                |               0.24 |        0.23 |
| majority_binary                |               0    |        0    |

## Hate-F1 by searched group

| model                          |   Alawites (n=81) |   Bedouins / Tribes (n=62) |   Druze (n=75) |   Kurds (n=70) |   Sunnis (n=48) |
|:-------------------------------|------------------:|---------------------------:|---------------:|---------------:|----------------:|
| marbert_hayaa_ft_binary_mean   |              0.69 |                       0.2  |           0.6  |           0.67 |            0.68 |
| marbert_v2_binary_mean         |              0.74 |                       0.36 |           0.55 |           0.45 |            0.68 |
| hayaa_binary                   |              0.75 |                       0.3  |           0.51 |           0.58 |            0.7  |
| marbert_ctx256_binary_ctx_mean |              0.72 |                       0.33 |           0.51 |           0.43 |            0.67 |
| marbert_v2_binary_human_mean   |              0.7  |                       0.27 |           0.5  |           0.43 |            0.63 |
| tfidf_binary_human             |              0.63 |                       0.25 |           0.17 |           0.35 |            0.65 |
| tfidf_binary_enriched          |              0.63 |                       0.25 |           0.17 |           0.35 |            0.65 |
| marbert_v2_binary_ai_mean      |              0.58 |                       0.25 |           0.5  |           0.47 |            0.21 |
| tfidf_3class                   |              0.61 |                       0.5  |           0.24 |           0    |            0.35 |
| tfidf_binary                   |              0.53 |                       0.29 |           0.17 |           0.27 |            0.42 |
| tfidf_binary_ai                |              0.36 |                       0    |           0.2  |           0    |            0.11 |
| majority_binary                |              0    |                       0    |           0    |           0    |            0    |

## False-alarm rate by searched group (share of NON-hate messages flagged as hate)

Ethics check: a much higher rate for one community means normal posts about it get flagged.

| model                          |   Alawites (n=81) |   Bedouins / Tribes (n=62) |   Druze (n=75) |   Kurds (n=70) |   Sunnis (n=48) |
|:-------------------------------|------------------:|---------------------------:|---------------:|---------------:|----------------:|
| marbert_hayaa_ft_binary_mean   |              0.29 |                       0.05 |           0.18 |           0.08 |            0.26 |
| marbert_v2_binary_mean         |              0.32 |                       0.05 |           0.25 |           0.1  |            0.32 |
| hayaa_binary                   |              0.47 |                       0.2  |           0.4  |           0.19 |            0.42 |
| marbert_ctx256_binary_ctx_mean |              0.38 |                       0.16 |           0.3  |           0.12 |            0.48 |
| marbert_v2_binary_human_mean   |              0.35 |                       0.12 |           0.26 |           0.12 |            0.58 |
| tfidf_binary_human             |              0.35 |                       0.02 |           0.05 |           0.05 |            0.13 |
| tfidf_binary_enriched          |              0.35 |                       0.02 |           0.05 |           0.05 |            0.13 |
| marbert_v2_binary_ai_mean      |              0.21 |                       0.02 |           0.16 |           0.03 |            0    |
| tfidf_3class                   |              0.29 |                       0    |           0.07 |           0.07 |            0.06 |
| tfidf_binary                   |              0.24 |                       0    |           0.07 |           0.03 |            0.06 |
| tfidf_binary_ai                |              0.09 |                       0    |           0    |           0.02 |            0.03 |
| majority_binary                |              0    |                       0    |           0    |           0    |            0    |

## Recall by annotated target (hate messages only)

| model                          |   Alawites (n=20) |   Bedouins / Tribes (n=4) |   Christians (n=1) |   Druze (n=11) |   Kurds (n=8) |   Other (write in notes) (n=1) |   Several groups (n=30) |   Shia (n=3) |   Sunnis (n=19) |   Women (n=2) |
|:-------------------------------|------------------:|--------------------------:|-------------------:|---------------:|--------------:|-------------------------------:|------------------------:|-------------:|----------------:|--------------:|
| marbert_hayaa_ft_binary_mean   |              0.45 |                      0.5  |                  1 |           0.64 |          0.75 |                              0 |                    0.77 |         0.67 |            0.68 |           0.5 |
| marbert_v2_binary_mean         |              0.65 |                      0.75 |                  1 |           0.64 |          0.12 |                              1 |                    0.77 |         0.67 |            0.74 |           1   |
| hayaa_binary                   |              0.7  |                      1    |                  1 |           0.73 |          0.75 |                              1 |                    0.8  |         0.67 |            0.95 |           1   |
| marbert_ctx256_binary_ctx_mean |              0.55 |                      1    |                  1 |           0.64 |          0.25 |                              1 |                    0.83 |         0.67 |            0.79 |           1   |
| marbert_v2_binary_human_mean   |              0.5  |                      0.75 |                  1 |           0.64 |          0.25 |                              1 |                    0.77 |         0.67 |            0.79 |           1   |
| tfidf_binary_human             |              0.45 |                      0.25 |                  1 |           0.18 |          0.12 |                              0 |                    0.63 |         0    |            0.47 |           0.5 |
| tfidf_binary_enriched          |              0.45 |                      0.25 |                  1 |           0.18 |          0.12 |                              0 |                    0.63 |         0    |            0.47 |           0.5 |
| marbert_v2_binary_ai_mean      |              0.3  |                      0.25 |                  0 |           0.45 |          0.12 |                              1 |                    0.53 |         0.33 |            0.32 |           0.5 |
| tfidf_3class                   |              0.4  |                      0.25 |                  0 |           0    |          0.12 |                              0 |                    0.53 |         0    |            0.42 |           0   |
| tfidf_binary                   |              0.35 |                      0    |                  0 |           0    |          0.25 |                              0 |                    0.47 |         0    |            0.37 |           0   |
| tfidf_binary_ai                |              0.2  |                      0    |                  0 |           0    |          0    |                              0 |                    0.3  |         0    |            0.05 |           0   |
| majority_binary                |              0    |                      0    |                  0 |           0    |          0    |                              0 |                    0    |         0    |            0    |           0   |

## Recall by incitement level (hate messages only)

| model                          |   0.0 (n=27) |   1.0 (n=56) |   2.0 (n=15) |   3.0 (n=1) |
|:-------------------------------|-------------:|-------------:|-------------:|------------:|
| marbert_hayaa_ft_binary_mean   |         0.7  |         0.59 |         0.8  |           0 |
| marbert_v2_binary_mean         |         0.7  |         0.68 |         0.67 |           0 |
| hayaa_binary                   |         0.85 |         0.77 |         0.87 |           1 |
| marbert_ctx256_binary_ctx_mean |         0.67 |         0.7  |         0.8  |           1 |
| marbert_v2_binary_human_mean   |         0.78 |         0.61 |         0.73 |           0 |
| tfidf_binary_human             |         0.41 |         0.45 |         0.4  |           1 |
| tfidf_binary_enriched          |         0.41 |         0.45 |         0.4  |           1 |
| marbert_v2_binary_ai_mean      |         0.3  |         0.43 |         0.4  |           0 |
| tfidf_3class                   |         0.3  |         0.36 |         0.4  |           0 |
| tfidf_binary                   |         0.33 |         0.3  |         0.27 |           0 |
| tfidf_binary_ai                |         0.11 |         0.16 |         0.13 |           0 |
| majority_binary                |         0    |         0    |         0    |           0 |

## Confusion matrix - marbert_hayaa_ft_binary_mean

|               |   pred not_hate |   pred hate |
|:--------------|----------------:|------------:|
| true not_hate |             201 |          36 |
| true hate     |              35 |          64 |

Misclassified messages with the annotator's notes: `results/errors_marbert_hayaa_ft_binary_mean.csv` (71 rows).
