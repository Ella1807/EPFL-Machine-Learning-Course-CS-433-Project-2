# HateWatch final comparison (combined pipeline)

> Test set: **352 human-labelled Phoenix messages** (100 hate): 336 from the original 400 + 16 random active-learning rows. 5 folds grouped by thread; threshold 0.5; P(hate) averaged over seeds (f1_seed_std = spread of single seeds). ensemble = mean of MARBERT and HAYAA-init.
> 95% bootstrap CI on hate-F1: overlapping intervals = no demonstrated difference.

## Main comparison

| model            |   n |   n_hate |   precision |   recall |   hate_f1 |   false_alarm |   pr_auc | f1_ci        |   f1_seed_std |   seeds |
|:-----------------|----:|---------:|------------:|---------:|----------:|--------------:|---------:|:-------------|--------------:|--------:|
| hayaa (no_AL)    | 352 |      100 |       0.67  |     0.67 |     0.67  |         0.131 |    0.661 | [0.58, 0.74] |         0.016 |       3 |
| ensemble (no_AL) | 352 |      100 |       0.684 |     0.65 |     0.667 |         0.119 |    0.644 | [0.58, 0.74] |         0.027 |       3 |
| hayaa (all)      | 352 |      100 |       0.663 |     0.61 |     0.635 |         0.123 |    0.64  | [0.54, 0.71] |         0.013 |       3 |
| ensemble (all)   | 352 |      100 |       0.678 |     0.59 |     0.631 |         0.111 |    0.623 | [0.54, 0.71] |         0.006 |       3 |
| marbert (all)    | 352 |      100 |       0.609 |     0.56 |     0.583 |         0.143 |    0.544 | [0.49, 0.66] |         0.032 |       3 |
| marbert (no_AL)  | 352 |      100 |       0.577 |     0.56 |     0.569 |         0.163 |    0.583 | [0.48, 0.65] |         0.008 |       3 |

## Hate-F1 on the original 400 vs the new random rows

| model            |   AL random rows (n=16) |   original 400 (n=336) |
|:-----------------|------------------------:|-----------------------:|
| hayaa (no_AL)    |                       1 |                   0.67 |
| ensemble (no_AL) |                       1 |                   0.66 |
| hayaa (all)      |                       1 |                   0.63 |
| ensemble (all)   |                       0 |                   0.63 |
| marbert (all)    |                       0 |                   0.59 |
| marbert (no_AL)  |                       0 |                   0.57 |

## Hate-F1 by searched group

| model            |   Alawites (n=83) |   Bedouins / Tribes (n=68) |   Druze (n=75) |   Kurds (n=78) |   Sunnis (n=48) |
|:-----------------|------------------:|---------------------------:|---------------:|---------------:|----------------:|
| hayaa (no_AL)    |              0.7  |                       0.22 |           0.65 |           0.72 |            0.7  |
| ensemble (no_AL) |              0.72 |                       0.29 |           0.65 |           0.64 |            0.65 |
| hayaa (all)      |              0.64 |                       0.22 |           0.67 |           0.7  |            0.67 |
| ensemble (all)   |              0.63 |                       0.29 |           0.71 |           0.5  |            0.69 |
| marbert (all)    |              0.67 |                       0.22 |           0.56 |           0.4  |            0.61 |
| marbert (no_AL)  |              0.65 |                       0.2  |           0.56 |           0.38 |            0.59 |

## False-alarm rate by searched group (ethics check)

| model            |   Alawites (n=83) |   Bedouins / Tribes (n=68) |   Druze (n=75) |   Kurds (n=78) |   Sunnis (n=48) |
|:-----------------|------------------:|---------------------------:|---------------:|---------------:|----------------:|
| hayaa (no_AL)    |              0.31 |                       0.03 |           0.16 |           0.06 |            0.23 |
| ensemble (no_AL) |              0.28 |                       0    |           0.19 |           0.05 |            0.19 |
| hayaa (all)      |              0.31 |                       0.03 |           0.14 |           0.05 |            0.23 |
| ensemble (all)   |              0.28 |                       0    |           0.16 |           0.05 |            0.19 |
| marbert (all)    |              0.25 |                       0.03 |           0.23 |           0.06 |            0.26 |
| marbert (no_AL)  |              0.31 |                       0.05 |           0.23 |           0.08 |            0.29 |

## Posts vs comments (hate-F1)

| model            |   comment (n=81) |   post (n=271) |
|:-----------------|-----------------:|---------------:|
| hayaa (no_AL)    |             0.62 |           0.69 |
| ensemble (no_AL) |             0.68 |           0.66 |
| hayaa (all)      |             0.62 |           0.64 |
| ensemble (all)   |             0.64 |           0.62 |
| marbert (all)    |             0.6  |           0.57 |
| marbert (no_AL)  |             0.62 |           0.54 |

## Recall by annotated target (hate rows)

| model            |   Alawites (n=20) |   Bedouins / Tribes (n=4) |   Christians (n=1) |   Druze (n=11) |   Kurds (n=8) |   Other (write in notes) (n=1) |   Several groups (n=31) |   Shia (n=3) |   Sunnis (n=19) |   Women (n=2) |
|:-----------------|------------------:|--------------------------:|-------------------:|---------------:|--------------:|-------------------------------:|------------------------:|-------------:|----------------:|--------------:|
| hayaa (no_AL)    |              0.5  |                      0.5  |                  1 |           0.64 |          0.75 |                              0 |                    0.68 |         1    |            0.79 |             1 |
| ensemble (no_AL) |              0.5  |                      0.5  |                  0 |           0.73 |          0.38 |                              0 |                    0.71 |         1    |            0.79 |             1 |
| hayaa (all)      |              0.35 |                      0.5  |                  0 |           0.64 |          0.5  |                              0 |                    0.68 |         0.67 |            0.84 |             1 |
| ensemble (all)   |              0.25 |                      0.5  |                  0 |           0.73 |          0.25 |                              0 |                    0.71 |         0.67 |            0.84 |             1 |
| marbert (all)    |              0.45 |                      0.25 |                  0 |           0.82 |          0.12 |                              0 |                    0.61 |         1    |            0.63 |             1 |
| marbert (no_AL)  |              0.4  |                      0.25 |                  0 |           0.82 |          0.12 |                              0 |                    0.58 |         0.67 |            0.79 |             1 |

## Recall by incitement level (hate rows)

| model            |   0.0 (n=27) |   1.0 (n=56) |   2.0 (n=15) |   3.0 (n=2) |
|:-----------------|-------------:|-------------:|-------------:|------------:|
| hayaa (no_AL)    |         0.7  |         0.64 |         0.73 |         0.5 |
| ensemble (no_AL) |         0.7  |         0.59 |         0.8  |         0.5 |
| hayaa (all)      |         0.67 |         0.57 |         0.67 |         0.5 |
| ensemble (all)   |         0.67 |         0.59 |         0.53 |         0   |
| marbert (all)    |         0.74 |         0.5  |         0.53 |         0   |
| marbert (no_AL)  |         0.78 |         0.48 |         0.53 |         0   |

Errors of the best run: `results/final/errors_hayaa_no_AL.csv` (66 rows).
