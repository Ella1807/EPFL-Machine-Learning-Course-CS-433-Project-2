"""Step 6 - compare every model in preds/ on the same test rows.

    python -m hwml.evaluate [--labels auto|gold|ai] [--scheme binary]

Writes results/comparison.csv, results/report.md and results/errors_<best>.csv
(misclassified texts, for the Arabic reviewer). With --labels ai (or no gold.csv yet)
every number is PROVISIONAL: it measures agreement with the AI annotator, not truth.
"""
from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

from .common import PREDS, RESULTS, SCHEMES, load_dataset, test_labels

N_BOOT = 1000


def metrics(y, pred, prob, n_labels):
    hate = n_labels - 1
    yb, pb = (y == hate).astype(int), (pred == hate).astype(int)
    m = {
        "n": len(y), "n_hate": int(yb.sum()),
        "hate_precision": precision_score(yb, pb, zero_division=0),
        "hate_recall": recall_score(yb, pb, zero_division=0),
        "hate_f1": f1_score(yb, pb, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", labels=list(range(n_labels)), zero_division=0),
        "flag_rate": pb.mean(),
    }
    if prob is not None and not np.isnan(prob).all() and 0 < yb.sum() < len(yb):
        m["hate_pr_auc"] = average_precision_score(yb, prob)
    return m


def bootstrap_ci(y, pred, n_labels, key, rng):
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        vals.append(metrics(y[i], pred[i], None, n_labels)[key])
    return np.percentile(vals, [2.5, 97.5])


def main(label_source: str, scheme: str):
    ds = load_dataset().set_index("sample_id")
    y_all, source = test_labels(ds.reset_index(), scheme, label_source)
    n_labels = len(SCHEMES[scheme])
    files = sorted(p for p in PREDS.glob("*.csv"))
    rows, rng = [], np.random.default_rng(0)
    preds_cache = {}
    for f in files:
        p = pd.read_csv(f, dtype={"sample_id": str})
        if p.scheme.iloc[0] != scheme:
            # binary-only models can still be compared on a 3class run only via binary - skip
            if not (scheme == "binary" and p.scheme.iloc[0] == "3class"):
                continue
            p["pred"] = (p.pred == 2).astype(int)  # 3class model -> hate vs rest
        p = p.set_index("sample_id").reindex(y_all.index)
        ok = p.pred.notna()
        y, pr = y_all[ok].values, p.pred[ok].astype(int).values
        prob = p.prob[ok].values.astype(float)
        m = metrics(y, pr, prob, n_labels)
        lo, hi = bootstrap_ci(y, pr, n_labels, "hate_f1", rng)
        m.update(model=f.stem, hate_f1_ci=f"[{lo:.2f}, {hi:.2f}]")
        for plat in ("x", "facebook"):
            sel = (ds.loc[y_all[ok].index, "platform"] == plat).values
            if sel.sum() and (y[sel] == n_labels - 1).sum():
                m[f"hate_f1_{plat}"] = f1_score(y[sel] == n_labels - 1, pr[sel] == n_labels - 1, zero_division=0)
        rows.append(m)
        preds_cache[f.stem] = (y_all[ok].index, y, pr)

    if not rows:
        raise SystemExit("no prediction files in preds/ - run baselines / zero_shot / finetune first")
    res = pd.DataFrame(rows).set_index("model").sort_values("hate_f1", ascending=False)
    RESULTS.mkdir(exist_ok=True)
    res.round(3).to_csv(RESULTS / f"comparison_{scheme}.csv")

    best = res.index[0]
    idx, y, pr = preds_cache[best]
    err = ds.loc[idx, ["platform", "text_type", "text", "context_post"]].copy()
    err["true"], err["pred"] = y, pr
    err = err[err.true != err.pred]
    err["error_type"] = np.where(err.pred == n_labels - 1, "false alarm", "missed / wrong class")
    err.sort_values("error_type").to_csv(RESULTS / f"errors_{best}.csv")

    cm = confusion_matrix(y, pr, labels=list(range(n_labels)))
    cm = pd.DataFrame(cm, index=[f"true {l}" for l in SCHEMES[scheme]],
                      columns=[f"pred {l}" for l in SCHEMES[scheme]])
    warn = ("> **PROVISIONAL** - test labels are the AI annotations, not human-verified. These numbers show "
            "agreement with the AI annotator, not real accuracy. Rerun after `merge_gold`.\n\n"
            if source == "ai" else "> Test labels: human gold (`data/processed/gold.csv`).\n\n")
    cols = [c for c in ["n", "n_hate", "hate_precision", "hate_recall", "hate_f1", "hate_f1_ci", "macro_f1",
                        "hate_pr_auc", "hate_f1_x", "hate_f1_facebook", "flag_rate"] if c in res]
    warn += ("> The test set (teammate's 200) was picked to be ~half hate, far more than in real data. "
             "Recall and the ranking of models carry over; **precision and flag rate will be lower on real data**.\n\n")
    md = (f"# HateWatch model comparison ({scheme}) - {date.today()}\n\n{warn}"
          f"Test rows with a label: {int(res.n.max())}, of which hate: {int(res.n_hate.max())}. "
          f"95% bootstrap CI shown for hate-F1: overlapping intervals = no real difference.\n\n"
          f"{res[cols].round(3).to_markdown()}\n\n## Confusion matrix - {best}\n\n{cm.to_markdown()}\n\n"
          f"Misclassified texts for review: `results/errors_{best}.csv` ({len(err)} rows).\n")
    (RESULTS / f"report_{scheme}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="auto", choices=["auto", "gold", "ai"])
    ap.add_argument("--scheme", default="binary", choices=list(SCHEMES))
    a = ap.parse_args()
    main(a.labels, a.scheme)
