"""Step 3 (after annotation) - turn the filled workbooks into gold labels.

    python -m hwml.merge_gold filled_400.xlsx [filled_200_by_second_annotator.xlsx]

Writes data/processed/gold.csv: one row per human-labelled message (label_binary, label_3class,
target, stance). Labelled TEST rows become the evaluation answers; labelled EXTRA rows replace
the AI label in training (common.train_labels).

If a second sheet is given (normally the 200 sheet, filled by a different person), prints
Cohen's kappa on the rows both labelled and writes annotation/disagreements.csv.
Gold = first annotator's label; fill `resolved_class` in disagreements.csv after discussing
and rerun - resolved values win.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .common import ANNOTATION, GOLD_CSV, human_label, load_dataset

COLS = {"sample_id": "sample_id", "CLASS": "class", "TARGET": "target",
        "STANCE (only if Hate/Offensive)": "stance", "notes": "notes"}


def read_sheet(path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Annotate", dtype={"sample_id": str})
    df = df.rename(columns=COLS)[list(COLS.values())]
    return df[df["class"].notna()]


def main(a_path, b_path=None):
    ds = load_dataset()
    review_ids = set(ds.loc[ds.review != "", "sample_id"]) if "review" in ds else set()
    split = ds.set_index("sample_id").split
    a = read_sheet(a_path)
    unknown = set(a.sample_id) - review_ids
    if unknown:
        raise SystemExit(f"{len(unknown)} sample_ids in the sheet are not review rows - "
                         "was prepare_data rerun with different files?")
    n_test = int((split == "test").sum())
    a_test = int((a.sample_id.map(split) == "test").sum())
    print(f"annotator A: {len(a)} rows labelled - {a_test}/{n_test} test rows, "
          f"{len(a) - a_test} extra rows (used for training)")
    print(a["class"].value_counts().to_string())

    gold = a.copy()
    if b_path:
        b = read_sheet(b_path)
        m = a.merge(b, on="sample_id", suffixes=("_a", "_b"))
        print(f"\noverlap A/B: {len(m)} rows")
        for scheme in ("binary", "3class"):
            ya = m["class_a"].map(lambda v: human_label(v, scheme))
            yb = m["class_b"].map(lambda v: human_label(v, scheme))
            ok = ya.notna() & yb.notna()
            if ok.sum() >= 10:
                k = cohen_kappa_score(ya[ok], yb[ok])
                print(f"  Cohen's kappa ({scheme}): {k:.2f}  on {ok.sum()} rows  "
                      f"(>0.6 good, 0.4-0.6 moderate -> refine codebook, <0.4 problem)")
        dis = m[m.class_a.str.lower() != m.class_b.str.lower()]
        path = ANNOTATION / "disagreements.csv"
        if path.exists():  # keep earlier resolutions
            old = pd.read_csv(path, dtype={"sample_id": str})
            if "resolved_class" in old:
                dis = dis.merge(old[["sample_id", "resolved_class"]], on="sample_id", how="left")
        if "resolved_class" not in dis:
            dis["resolved_class"] = np.nan
        text = ds.set_index("sample_id").text
        dis.insert(1, "text", dis.sample_id.map(text))
        dis.to_csv(path, index=False)
        print(f"  {len(dis)} disagreements -> {path.name} (fill resolved_class, rerun)")
        res = dis.dropna(subset=["resolved_class"]).set_index("sample_id").resolved_class
        gold["class"] = gold.apply(lambda r: res.get(r.sample_id, r["class"]), axis=1)
        if len(res):
            print(f"  applied {len(res)} resolutions")

    gold["label_binary"] = gold["class"].map(lambda v: human_label(v, "binary"))
    gold["label_3class"] = gold["class"].map(lambda v: human_label(v, "3class"))
    gold["split"] = gold.sample_id.map(split)
    gold.to_csv(GOLD_CSV, index=False)
    print(f"\nwrote {GOLD_CSV.name}: {gold.label_binary.notna().sum()} usable rows, "
          f"{int((gold.label_binary == 1).sum())} hate")

    ai5 = ds.set_index("sample_id").ai_5class
    print("\nAI label (rows) vs human label (columns):")
    print(pd.crosstab(gold.sample_id.map(ai5).rename("AI"), gold["class"].str.lower().rename("human")).to_string())

    # how good was the AI annotator? (the first real finding for the meeting after this one)
    ai = ds.set_index("sample_id").ai_binary
    g = gold.set_index("sample_id").label_binary.dropna()
    both = g[ai.reindex(g.index).notna()]
    if len(both) >= 10:
        agree = (ai.reindex(both.index) == both).mean()
        k = cohen_kappa_score(both, ai.reindex(both.index))
        print(f"AI annotator vs human (binary): agreement {agree:.0%}, kappa {k:.2f} on {len(both)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet_a")
    ap.add_argument("sheet_b", nargs="?")
    a = ap.parse_args()
    main(a.sheet_a, a.sheet_b)
