# HateWatch model comparison (binary) - 2026-11-30

> **PROVISIONAL** - test labels are the AI annotations, not human-verified. These numbers show agreement with the AI annotator, not real accuracy. Rerun after `merge_gold`.

> The test set (teammate's 200) was picked to be ~half hate, far more than in real data. Recall and the ranking of models carry over; **precision and flag rate will be lower on real data**.

Test rows with a label: 163, of which hate: 90. 95% bootstrap CI shown for hate-F1: overlapping intervals = no real difference.

| model        |   n |   n_hate |   hate_precision |   hate_recall |   hate_f1 | hate_f1_ci   |   macro_f1 |   hate_pr_auc |   hate_f1_x |   hate_f1_facebook |   flag_rate |
|:-------------|----:|---------:|-----------------:|--------------:|----------:|:-------------|-----------:|--------------:|------------:|-------------------:|------------:|
| tfidf_3class | 163 |       90 |            0.859 |         0.744 |     0.798 | [0.73, 0.86] |      0.791 |         0.881 |       0.863 |              0.364 |       0.479 |
| tfidf_binary | 163 |       90 |            0.873 |         0.689 |     0.77  | [0.69, 0.84] |      0.773 |         0.875 |       0.843 |              0.286 |       0.436 |

## Confusion matrix - tfidf_3class

|               |   pred not_hate |   pred hate |
|:--------------|----------------:|------------:|
| true not_hate |              62 |          11 |
| true hate     |              23 |          67 |

Misclassified texts for review: `results/errors_tfidf_3class.csv` (34 rows).
