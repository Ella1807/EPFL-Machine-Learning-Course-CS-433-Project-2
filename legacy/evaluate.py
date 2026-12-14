"""Step 6 - compare every model in preds/ on the human-labelled messages.

    python -m legacy.evaluate [--scheme binary|3class]

All predictions are out-of-fold (each message predicted by a model that never saw it), so every
human-labelled message counts. Writes to results/:
    report_<scheme>.md      main table + breakdowns (paste into the report)
    comparison_<scheme>.csv main table
    by_group_<scheme>.csv   per platform / searched group / target / incitement level
    errors_<model>.csv      misclassified messages of the best model, with the annotator's notes
"""
from __future__ import annotations

import argparse
import re
from datetime import date

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

from src.utils.common import PREDS, RESULTS, SCHEMES, load_dataset
from src.datasets.cv import load_gold, test_rows

N_BOOT = 1000


def metrics(y, pred, prob, hate):
    yb, pb = (y == hate).astype(int), (pred == hate).astype(int)
    m = {"n": len(y), "n_hate": int(yb.sum()),
         "hate_precision": precision_score(yb, pb, zero_division=0),
         "hate_recall": recall_score(yb, pb, zero_division=0),
         "hate_f1": f1_score(yb, pb, zero_division=0),
         "macro_f1": f1_score(y, pred, average="macro", labels=list(range(hate + 1)), zero_division=0),
         "false_alarm_rate": pb[yb == 0].mean() if (yb == 0).any() else np.nan,
         "flag_rate": pb.mean()}
    if prob is not None and not np.isnan(prob).all() and 0 < yb.sum() < len(yb):
        m["hate_pr_auc"] = average_precision_score(yb, np.nan_to_num(prob))
    return m


def bootstrap_ci(y, pred, hate, rng):
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        vals.append(f1_score(y[i] == hate, pred[i] == hate, zero_division=0))
    return np.percentile(vals, [2.5, 97.5])


def load_preds(scheme, test):
    """model name -> DataFrame aligned to test (pred, prob). 3class files are also scored in binary."""
    out = {}
    for f in sorted(PREDS.glob("*.csv")):
        p = pd.read_csv(f, dtype={"sample_id": str})
        src = p.scheme.iloc[0]
        if src != scheme:
            if not (scheme == "binary" and src == "3class"):
                continue
            p["pred"] = (p.pred == 2).astype(int)   # 3class model scored as hate vs rest
        p = p.drop_duplicates("sample_id").set_index("sample_id").reindex(test.sample_id)
        if p.pred.isna().any():
            print(f"  skip {f.stem}: predictions missing for {p.pred.isna().sum()} test rows "
                  "(older run, or gold.csv changed - rerun it)")
            continue
        out[f.stem] = p
    return out


def breakdown(test, preds, hate):
    """Per-subgroup scores for every model -> long table."""
    rows = []
    dims = {"platform": test.platform, "searched group": test.searched_group.fillna("(earlier data)"),
            "type": test.text_type}
    for name, p in preds.items():
        pr = p.pred.astype(int).values
        for dim, col in dims.items():
            for g in col.dropna().unique():
                s = (col == g).values
                m = metrics(test.y.values[s], pr[s], None, hate)
                rows.append({"model": name, "by": dim, "group": g, **m})
        # recall among hate rows, by the annotated target / incitement level
        is_h = (test.y == hate).values
        for dim, col in {"target (hate rows)": test.target, "incitement (hate rows)": test.incitement}.items():
            for g in col[is_h].dropna().unique():
                s = is_h & (col == g).values
                rows.append({"model": name, "by": dim, "group": g, "n_hate": int(s.sum()),
                             "hate_recall": (pr[s] == hate).mean()})
    return pd.DataFrame(rows)


def main(scheme: str):
    ds = load_dataset()
    test = test_rows(ds, scheme).reset_index(drop=True)
    gold = load_gold()
    test["target"] = test.sample_id.map(gold.target)
    test["incitement"] = test.sample_id.map(gold.incitement)
    test["notes"] = test.sample_id.map(gold.notes)
    hate = len(SCHEMES[scheme]) - 1
    preds = load_preds(scheme, test)
    if not preds:
        raise SystemExit("no usable prediction files in preds/ - run baselines / zero_shot / finetune first")

    rows = []
    for name, p in preds.items():
        rng = np.random.default_rng(0)  # same resamples for every model -> CIs don't depend on which others exist
        y, pr, prob = test.y.values, p.pred.astype(int).values, p.prob.values.astype(float)
        m = metrics(y, pr, prob, hate)
        lo, hi = bootstrap_ci(y, pr, hate, rng)
        rows.append({"model": name, **m, "hate_f1_ci": f"[{lo:.2f}, {hi:.2f}]"})
    res = pd.DataFrame(rows).set_index("model").sort_values("hate_f1", ascending=False)

    # MARBERT seeds: mean +- std across seeds (never report only the best seed)
    seed_rows = []
    for tag in sorted({re.sub(r"_s\d+$", "", n) for n in res.index if re.search(r"_s\d+$", n)}):
        s = res.loc[[n for n in res.index if re.sub(r"_s\d+$", "", n) == tag]]
        seed_rows.append({"model": tag, "seeds": len(s), "hate_f1_mean": s.hate_f1.mean(),
                          "hate_f1_std": s.hate_f1.std(ddof=0), "macro_f1_mean": s.macro_f1.mean()})
    seeds = pd.DataFrame(seed_rows)

    by = breakdown(test, preds, hate)
    RESULTS.mkdir(exist_ok=True)
    res.round(3).to_csv(RESULTS / f"comparison_{scheme}.csv")
    by.round(3).to_csv(RESULTS / f"by_group_{scheme}.csv", index=False)

    # the main table hides single seeds when their average exists
    main_tab = res.loc[[n for n in res.index if not (re.search(r"_s\d+$", n)
                                                     and f"{re.sub(r'_s[0-9]+$', '', n)}_mean" in res.index)]]
    best = main_tab.index[0]
    p = preds[best]
    err = test.assign(pred=p.pred.astype(int).values)
    err = err[err.y != err.pred]
    err["error_type"] = np.where(err.pred == hate, "false alarm", "missed hate / wrong class")
    err[["sample_id", "error_type", "y", "pred", "platform", "searched_group", "text_type", "target",
         "notes", "text", "context_post"]].sort_values("error_type").to_csv(RESULTS / f"errors_{best}.csv",
                                                                             index=False)

    cm = pd.DataFrame(confusion_matrix(test.y, p.pred.astype(int), labels=list(range(hate + 1))),
                      index=[f"true {l}" for l in SCHEMES[scheme]], columns=[f"pred {l}" for l in SCHEMES[scheme]])
    cols = [c for c in ["n", "n_hate", "hate_precision", "hate_recall", "hate_f1", "hate_f1_ci", "macro_f1",
                        "hate_pr_auc", "false_alarm_rate", "flag_rate"] if c in main_tab]

    def pivot(dim, val):
        t = by[by.by == dim].pivot_table(index="model", columns="group", values=val)
        t = t.loc[[m for m in main_tab.index if m in t.index]]
        n = by[(by.by == dim) & (by.model == best)].set_index("group")["n_hate" if "hate" in dim or
                                                                           val == "hate_recall" else "n"]
        t.columns = [f"{c} (n={int(n.get(c, 0))})" for c in t.columns]
        return t.round(2).to_markdown()

    n_ai = int((test.sample_id.map(ds.set_index("sample_id").source) != "enriched").sum())
    md = (f"# HateWatch model comparison ({scheme}) - {date.today()}\n\n"
          f"> Test set: **{len(test)} human-labelled messages** ({int((test.y == hate).sum())} hate), "
          f"5-fold cross-validation grouped by post - every message is predicted by a model that never saw it. "
          f"Annotator: {', '.join(gold.annotator.dropna().unique()) if 'annotator' in gold else 'n/a'}.\n"
          f"> The enriched sample over-represents likely hate: precision and false-alarm rates on real data "
          f"will be worse; recall and the ranking of models carry over.\n"
          f"> 95% bootstrap CI for hate-F1: overlapping intervals = no demonstrated difference.\n\n"
          f"## Main comparison\n\n{main_tab[cols].round(3).to_markdown()}\n\n")
    if len(seeds):
        md += f"## MARBERT across seeds\n\n{seeds.round(3).to_markdown(index=False)}\n\n"
    md += (f"## Hate-F1 by platform\n\n{pivot('platform', 'hate_f1')}\n\n"
           f"## Hate-F1 by searched group\n\n{pivot('searched group', 'hate_f1')}\n\n"
           f"## False-alarm rate by searched group (share of NON-hate messages flagged as hate)\n\n"
           f"Ethics check: a much higher rate for one community means normal posts about it get flagged.\n\n"
           f"{pivot('searched group', 'false_alarm_rate')}\n\n"
           f"## Recall by annotated target (hate messages only)\n\n{pivot('target (hate rows)', 'hate_recall')}\n\n"
           f"## Recall by incitement level (hate messages only)\n\n"
           f"{pivot('incitement (hate rows)', 'hate_recall')}\n\n"
           f"## Confusion matrix - {best}\n\n{cm.to_markdown()}\n\n"
           f"Misclassified messages with the annotator's notes: `results/errors_{best}.csv` ({len(err)} rows).\n")
    (RESULTS / f"report_{scheme}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scheme", default="binary", choices=list(SCHEMES))
    main(ap.parse_args().scheme)
