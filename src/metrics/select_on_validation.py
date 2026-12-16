"""Nested model selection: choose the model on validation in each fold, score it on that fold's test.

    python -m src.metrics.select_on_validation --tags final_v2_upto0_s1 final_v2_upto0_s2 final_v2_upto0_s3

The headline comparison (report Table II) picks the best model after looking at the test scores.
This script removes that choice from the test data. It reads the validation and test probabilities
that `threshold_optimization` already saved, averages P(hate) over the seeds, and, in each fold,
keeps the candidate (HAYAA-init, MARBERTv2 or their average) with the highest validation hate-F1
at threshold 0.5. Only that candidate's test predictions are pooled and scored, so the reported
number involves no choice made on test messages. No model is retrained.

Writes results/final/nested_selection.csv (one row per fold) and prints the pooled metrics.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.metrics.report_combined import ci
from src.utils.common import RESULTS

THRESHOLDS = RESULTS / "thresholds"
CANDIDATES = ("hayaa", "marbert", "ensemble")  # order breaks ties: the simpler single model first


def load_probabilities(tags):
    """Average P(hate) over seeds; return one row per (fold, split, sample_id) with one column per model."""
    seeds = []
    for tag in tags:
        d = pd.read_csv(THRESHOLDS / tag / "validation_and_test_probabilities.csv", dtype={"sample_id": str})
        seeds.append(d.pivot_table(index=["fold", "split", "sample_id", "y"], columns="model", values="p_hate"))
    keys = seeds[0].index
    if any(not s.index.equals(keys) for s in seeds):
        raise SystemExit("The seeds were not run on the same folds; check the tags.")
    probs = sum(seeds) / len(seeds)
    probs["ensemble"] = (probs["hayaa"] + probs["marbert"]) / 2
    return probs.reset_index()


def hate_f1(y, p):
    """Hate-class F1 at the fixed threshold 0.5."""
    return f1_score(y, p >= 0.5, zero_division=0)


def select_per_fold(probs):
    """Pick the best candidate on each fold's validation set; return its test rows and a fold summary."""
    chosen_rows, summary = [], []
    for fold, rows in probs.groupby("fold"):
        val, test = rows[rows.split == "val"], rows[rows.split == "test"]
        y_val = val.y.eq(2).to_numpy()
        val_f1 = {m: hate_f1(y_val, val[m].to_numpy()) for m in CANDIDATES}
        best = max(CANDIDATES, key=lambda m: val_f1[m])  # max keeps the first of equal scores
        chosen_rows.append(test.assign(chosen=best, p_hate=test[best]))
        summary.append({"fold": fold, "chosen": best, **{f"val_f1_{m}": round(v, 3) for m, v in val_f1.items()},
                        "test_f1_chosen": round(hate_f1(test.y.eq(2).to_numpy(), test[best].to_numpy()), 3)})
    return pd.concat(chosen_rows), pd.DataFrame(summary)


def main(args):
    probs = load_probabilities(args.tags)
    test, summary = select_per_fold(probs)
    y = test.y.eq(2).to_numpy()
    pred = test.p_hate.to_numpy() >= 0.5
    print(summary.to_string(index=False))
    print(f"\nNested selection on {len(y)} test messages ({int(y.sum())} hate), threshold 0.5:")
    print(f"  precision {precision_score(y, pred):.3f}  recall {recall_score(y, pred):.3f}  "
          f"hate-F1 {f1_score(y, pred):.3f} {ci(y, pred)}  "
          f"false-alarm rate {pred[~y].mean():.3f}  AP {average_precision_score(y, test.p_hate):.3f}")
    out = RESULTS / "final" / "nested_selection.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    print("Wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", required=True, help="threshold_optimization tags, one per seed")
    main(ap.parse_args())
