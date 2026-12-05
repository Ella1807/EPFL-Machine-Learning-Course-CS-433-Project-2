# HateWatch model comparison (3class) - 2026-11-30

> **PROVISIONAL** - test labels are the AI annotations, not human-verified. These numbers show agreement with the AI annotator, not real accuracy. Rerun after `merge_gold`.

> The test set (teammate's 200) was picked to be ~half hate, far more than in real data. Recall and the ranking of models carry over; **precision and flag rate will be lower on real data**.

Test rows with a label: 163, of which hate: 90. 95% bootstrap CI shown for hate-F1: overlapping intervals = no real difference.

| model        |   n |   n_hate |   hate_precision |   hate_recall |   hate_f1 | hate_f1_ci   |   macro_f1 |   hate_pr_auc |   hate_f1_x |   hate_f1_facebook |   flag_rate |
|:-------------|----:|---------:|-----------------:|--------------:|----------:|:-------------|-----------:|--------------:|------------:|-------------------:|------------:|
| tfidf_3class | 163 |       90 |            0.859 |         0.744 |     0.798 | [0.73, 0.86] |      0.533 |         0.881 |       0.863 |              0.364 |       0.479 |

## Confusion matrix - tfidf_3class

|                |   pred normal |   pred offensive |   pred hate |
|:---------------|--------------:|-----------------:|------------:|
| true normal    |            48 |                1 |           1 |
| true offensive |            12 |                1 |          10 |
| true hate      |            23 |                0 |          67 |

Misclassified texts for review: `results/errors_tfidf_3class.csv` (47 rows).
