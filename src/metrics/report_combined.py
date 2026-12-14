"""Final report: HAYAA-init, MARBERT and their average, threshold 0.5, seeds averaged; CIs, per-group checks.

    python -m src.metrics.report_combined --runs all=final_v2_s1,final_v2_s2,final_v2_s3 \
                                          no_AL=final_v2_upto0_s1,final_v2_upto0_s2,final_v2_upto0_s3

Each --runs entry is label=comma-separated threshold_optimization tags (one per seed). Reads
results/thresholds/<tag>/predictions.csv (objective "fixed" = 0.5) and averages P(hate) over the seeds.
All runs must be scored on the current test set (run prepare_combined first, use --max-batch).
Writes results/final/: report.md, comparison.csv, by_group.csv, errors_<best>.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.utils.common import PROCESSED, ROOT
from src.datasets.cv_combined import load_dataset, test_rows

THRESHOLDS = ROOT / "results" / "thresholds"
OUT = ROOT / "results" / "final"
N_BOOT = 1000


def metrics(y, pred, prob=None):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    m = {"n": len(y), "n_hate": int(y.sum()),
         "precision": precision_score(y, pred, zero_division=0),
         "recall": recall_score(y, pred, zero_division=0),
         "hate_f1": f1_score(y, pred, zero_division=0),
         "false_alarm": pred[~y].mean() if (~y).any() else np.nan}
    if prob is not None and 0 < y.sum() < len(y):
        m["pr_auc"] = average_precision_score(y, prob)
    return m


def ci(y, pred):
    rng = np.random.default_rng(0)  # same resamples for every model
    idx = rng.integers(0, len(y), (N_BOOT, len(y)))
    f = [f1_score(y[i], pred[i], zero_division=0) for i in idx]
    return "[%.2f, %.2f]" % tuple(np.percentile(f, [2.5, 97.5]))


def load_runs(specs, test):
    """label=tag1,tag2,... -> {"<model> | <label>": frame(prob, pred, seed_f1_std)}"""
    runs = {}
    for spec in specs:
        label, tags = spec.split("=")
        seeds = []
        for tag in tags.split(","):
            p = pd.read_csv(THRESHOLDS / tag / "predictions.csv", dtype={"sample_id": str})
            p = p[p.objective.eq("fixed")]
            if p.fold.nunique() != 5:
                raise SystemExit(f"{tag}: not all 5 folds finished")
            seeds.append(p.pivot(index="sample_id", columns="model", values="p_hate"))
        for s in seeds:
            if set(s.index) != set(test.index):
                raise SystemExit(f"{label}: scored on a different test set - rerun with --max-batch")
        for m in seeds[0].columns:
            probs = pd.concat([s[m].reindex(test.index) for s in seeds], axis=1, ignore_index=True)
            f1s = [f1_score(test.y, probs[c] >= .5) for c in probs]
            runs[f"{m} ({label})"] = pd.DataFrame({"prob": probs.mean(axis=1), "pred": probs.mean(axis=1) >= .5},
                                                  index=test.index).assign(f1_seed_std=np.std(f1s), n_seeds=len(f1s))
    return runs


def breakdown(test, runs):
    rows = []
    hate = test.y.values
    for name, p in runs.items():
        pr = p.pred.values
        for dim in ("searched_group", "text_type", "platform", "subset"):
            for g, s in test.groupby(dim).indices.items():
                rows.append({"model": name, "by": dim, "group": g, **metrics(hate[s], pr[s])})
        for dim in ("target", "incitement"):
            for g, s in test[hate].groupby(dim).indices.items():
                s = np.flatnonzero(hate)[s]
                rows.append({"model": name, "by": dim + " (hate rows)", "group": g,
                             "n_hate": len(s), "recall": pr[s].mean()})
    return pd.DataFrame(rows)


def pivot(by, dim, val, order):
    t = by[by.by == dim].pivot_table(index="model", columns="group", values=val).reindex(order)
    n = by[(by.by == dim) & (by.model == order[0])].set_index("group")["n_hate" if "hate" in dim else "n"]
    t.columns = [f"{c} (n={int(n.get(c, 0))})" for c in t.columns]
    return t.round(2).to_markdown()


def main(specs, output_dir=OUT):
    out = Path(output_dir)
    ds = load_dataset()
    test = test_rows(ds, "binary").set_index("sample_id").sort_index()
    gold = pd.read_csv(PROCESSED / "gold_combined.csv", dtype={"sample_id": str}).drop_duplicates("sample_id")
    gold = gold.set_index("sample_id")
    test["y"] = test.label_binary.astype(int).astype(bool)
    test["target"] = gold.target.reindex(test.index)
    test["incitement"] = gold.incitement.reindex(test.index)
    test["subset"] = np.where(test.batch.fillna(0).eq(0), "original 400", "AL random rows")
    for c in ("searched_group", "text_type", "platform", "target", "incitement"):
        test[c] = test[c].fillna("(none)").astype(str)
    test["searched_group"] = test.searched_group.str.replace(r"\s*/\s*", " / ", regex=True)  # "Bedouins/Tribes" = "Bedouins / Tribes"

    runs = load_runs(specs, test)
    rows = []
    for name, p in runs.items():
        rows.append({"model": name, **metrics(test.y, p.pred, p.prob), "f1_ci": ci(test.y.values, p.pred.values),
                     "f1_seed_std": p.f1_seed_std.iloc[0], "seeds": p.n_seeds.iloc[0]})
    res = pd.DataFrame(rows).set_index("model").sort_values("hate_f1", ascending=False)
    by = breakdown(test, runs)
    order = list(res.index)

    out.mkdir(parents=True, exist_ok=True)
    res.round(3).to_csv(out / "comparison.csv")
    by.round(3).to_csv(out / "by_group.csv", index=False)
    best = order[0]
    fname = best.replace(" (", "_").rstrip(")")
    err = test.assign(pred=runs[best].pred, prob=runs[best].prob.round(3))
    err = err[err.y != err.pred].assign(error=lambda d: np.where(d.pred, "false alarm", "missed hate"))
    err[["error", "prob", "searched_group", "text_type", "target", "subset", "text", "context_post"]] \
        .sort_values("error").to_csv(out / f"errors_{fname}.csv")

    md = (f"# HateWatch final comparison (combined pipeline)\n\n"
          f"> Test set: **{len(test)} human-labelled Phoenix messages** ({int(test.y.sum())} hate): "
          f"{int(test.subset.eq('original 400').sum())} from the original 400 + "
          f"{int(test.subset.eq('AL random rows').sum())} random active-learning rows. 5 folds grouped by thread; "
          f"threshold 0.5; P(hate) averaged over seeds (f1_seed_std = spread of single seeds). "
          f"ensemble = mean of MARBERT and HAYAA-init.\n"
          f"> 95% bootstrap CI on hate-F1: overlapping intervals = no demonstrated difference.\n\n"
          f"## Main comparison\n\n{res.round(3).to_markdown()}\n\n")
    md += (f"## Hate-F1 on the original 400 vs the new random rows\n\n{pivot(by, 'subset', 'hate_f1', order)}\n\n"
           f"## Hate-F1 by searched group\n\n{pivot(by, 'searched_group', 'hate_f1', order)}\n\n"
           f"## False-alarm rate by searched group (ethics check)\n\n{pivot(by, 'searched_group', 'false_alarm', order)}\n\n"
           f"## Posts vs comments (hate-F1)\n\n{pivot(by, 'text_type', 'hate_f1', order)}\n\n"
           f"## Recall by annotated target (hate rows)\n\n{pivot(by, 'target (hate rows)', 'recall', order)}\n\n"
           f"## Recall by incitement level (hate rows)\n\n{pivot(by, 'incitement (hate rows)', 'recall', order)}\n\n"
           f"Errors of the best run: `{out.name}/errors_{fname}.csv` ({len(err)} rows).\n")
    (out / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, metavar="LABEL=TAG1,TAG2,...")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    a = ap.parse_args()
    main(a.runs, a.output_dir)
