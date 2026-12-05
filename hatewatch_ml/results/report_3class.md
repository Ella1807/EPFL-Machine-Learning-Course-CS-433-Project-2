# HateWatch model comparison (3class) - 2026-12-05

> Test set: **177 human-labelled messages** (60 hate), 5-fold cross-validation grouped by post - every message is predicted by a model that never saw it. Annotator: Marlene.
> The enriched sample over-represents likely hate: precision and false-alarm rates on real data will be worse; recall and the ranking of models carry over.
> 95% bootstrap CI for hate-F1: overlapping intervals = no demonstrated difference.

## Main comparison

| model        |   n |   n_hate |   hate_precision |   hate_recall |   hate_f1 | hate_f1_ci   |   macro_f1 |   hate_pr_auc |   false_alarm_rate |   flag_rate |
|:-------------|----:|---------:|-----------------:|--------------:|----------:|:-------------|-----------:|--------------:|-------------------:|------------:|
| tfidf_3class | 177 |       60 |            0.656 |          0.35 |     0.457 | [0.33, 0.57] |      0.514 |         0.633 |              0.094 |       0.181 |

## Hate-F1 by platform

| model        |   facebook (n=77) |   x (n=100) |
|:-------------|------------------:|------------:|
| tfidf_3class |              0.48 |        0.44 |

## Hate-F1 by searched group

| model        |   Alawites (n=40) |   Bedouins / Tribes (n=32) |   Druze (n=38) |   Kurds (n=35) |   Sunnis (n=32) |
|:-------------|------------------:|---------------------------:|---------------:|---------------:|----------------:|
| tfidf_3class |              0.67 |                       0.25 |           0.22 |              0 |            0.45 |

## False-alarm rate by searched group (share of NON-hate messages flagged as hate)

Ethics check: a much higher rate for one community means normal posts about it get flagged.

| model        |   Alawites (n=40) |   Bedouins / Tribes (n=32) |   Druze (n=38) |   Kurds (n=35) |   Sunnis (n=32) |
|:-------------|------------------:|---------------------------:|---------------:|---------------:|----------------:|
| tfidf_3class |              0.22 |                          0 |           0.12 |           0.03 |            0.17 |

## Recall by annotated target (hate messages only)

| model        |   Alawites (n=14) |   Bedouins / Tribes (n=2) |   Christians (n=1) |   Druze (n=11) |   Kurds (n=4) |   Several groups (n=15) |   Shia (n=1) |   Sunnis (n=10) |   Women (n=2) |
|:-------------|------------------:|--------------------------:|-------------------:|---------------:|--------------:|------------------------:|-------------:|----------------:|--------------:|
| tfidf_3class |               0.5 |                         0 |                  0 |              0 |          0.25 |                    0.53 |            0 |             0.5 |             0 |

## Recall by incitement level (hate messages only)

| model        |   0.0 (n=17) |   1.0 (n=33) |   2.0 (n=9) |   3.0 (n=1) |
|:-------------|-------------:|-------------:|------------:|------------:|
| tfidf_3class |         0.35 |         0.36 |        0.33 |           0 |

## Confusion matrix - tfidf_3class

|                |   pred normal |   pred offensive |   pred hate |
|:---------------|--------------:|-----------------:|------------:|
| true normal    |            78 |                2 |           3 |
| true offensive |            17 |                9 |           8 |
| true hate      |            31 |                8 |          21 |

Misclassified messages with the annotator's notes: `results/errors_tfidf_3class.csv` (69 rows).
