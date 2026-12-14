"""Step 3 - turn filled annotation sheets into human (gold) labels.

    python -m src.datasets.merge_gold annotation/filled_by_A.xlsx [annotation/filled_by_B.xlsx] [--name A B]

Writes data/processed/gold.csv: one row per human-labelled message, with
    class (5 categories), label_binary, label_3class, target (standardised), incitement (0-3), notes.
Every human label is used for evaluation (cross-validation tests only on human rows) and, in the
other folds, for training - see src/datasets/cv.py.

With a second sheet (another person labelling the same rows): prints Cohen's kappa and writes
annotation/disagreements.csv. Gold = first annotator; fill `resolved_class` in disagreements.csv
after discussing and rerun - resolved values win.

Also prints how the AI labels compare with the human ones.
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.utils.common import ANNOTATION, GOLD_CSV, human_label, load_dataset

# sheet header -> gold column (older sheets had STANCE instead of INCITEMENT)
COLS = {"sample_id": "sample_id", "CLASS": "class", "TARGET": "target",
        "INCITEMENT (only if Hate)": "incitement", "STANCE (only if Hate/Offensive)": "stance", "notes": "notes"}

# free-typed / dropdown target names -> one name per group
TARGETS = {
    "alawite": "Alawites", "alawites": "Alawites", "alawite women": "Alawites",
    "sunni": "Sunnis", "sunnis": "Sunnis",
    "druze": "Druze", "druze militias": "Druze",
    "kurdish": "Kurds", "kurds": "Kurds",
    "christian": "Christians", "christians": "Christians",
    "shia": "Shia", "shias": "Shia", "ismaili": "Ismailis", "murshidi": "Murshidis",
    "bedouin / tribes": "Bedouins / Tribes", "bedouins / tribes": "Bedouins / Tribes",
    "women": "Women", "refugees / displaced": "Refugees / displaced",
    "former regime supporters": "Former regime supporters",
    "several groups": "Several groups", "none": None,
}


def std_target(v):
    if not isinstance(v, str) or not v.strip():
        return None
    return TARGETS.get(v.strip().lower(), v.strip())


def incitement_level(v):
    m = re.match(r"\s*([0-3])", str(v))
    return int(m.group(1)) if m else np.nan


def read_sheet(path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Annotate", dtype={"sample_id": str})
    df = df.rename(columns=COLS)[[v for k, v in COLS.items() if k in df.columns]]
    for c in ("class", "target", "incitement", "notes"):
        if c in df:
            df[c] = df[c].astype("string").str.strip().replace("", pd.NA)
    df = df[df["class"].notna()].copy()
    df["target_raw"] = df.get("target")
    df["target"] = df["target_raw"].map(std_target) if "target" in df else None
    df["incitement"] = df["incitement"].map(incitement_level) if "incitement" in df else np.nan
    return df


def main(paths, names):
    ds = load_dataset().set_index("sample_id")
    a = read_sheet(paths[0])
    unknown = set(a.sample_id) - set(ds.index)
    if unknown:
        raise SystemExit(f"{len(unknown)} sample_ids are not in dataset.csv - rerun prepare_data with --enriched")
    print(f"{names[0]}: {len(a)} rows labelled")
    print("  " + a["class"].value_counts().to_string().replace("\n", "\n  "))

    gold = a.copy()
    if len(paths) > 1:
        b = read_sheet(paths[1])
        m = a.merge(b, on="sample_id", suffixes=("_a", "_b"))
        print(f"\nrows labelled by both {names[0]} and {names[1]}: {len(m)}")
        for scheme in ("binary", "3class"):
            ya = m["class_a"].map(lambda v: human_label(v, scheme))
            yb = m["class_b"].map(lambda v: human_label(v, scheme))
            ok = ya.notna() & yb.notna()
            if ok.sum() >= 10:
                print(f"  Cohen's kappa ({scheme}): {cohen_kappa_score(ya[ok], yb[ok]):.2f} on {ok.sum()} rows "
                      f"(>0.6 substantial, 0.4-0.6 moderate, <0.4 weak)")
        dis = m[m.class_a.str.lower() != m.class_b.str.lower()].copy()
        path = ANNOTATION / "disagreements.csv"
        if path.exists():  # keep earlier resolutions
            old = pd.read_csv(path, dtype={"sample_id": str})
            if "resolved_class" in old:
                dis = dis.merge(old[["sample_id", "resolved_class"]], on="sample_id", how="left")
        if "resolved_class" not in dis:
            dis["resolved_class"] = np.nan
        dis.insert(1, "text", dis.sample_id.map(ds.text))
        dis.to_csv(path, index=False)
        print(f"  {len(dis)} disagreements -> {path.name} (fill resolved_class, rerun)")
        res = dis.dropna(subset=["resolved_class"]).set_index("sample_id").resolved_class
        gold["class"] = gold.apply(lambda r: res.get(r.sample_id, r["class"]), axis=1)

    gold["label_binary"] = gold["class"].map(lambda v: human_label(v, "binary"))
    gold["label_3class"] = gold["class"].map(lambda v: human_label(v, "3class"))
    gold.loc[gold["class"].str.lower() != "hate", "incitement"] = np.nan  # only defined for hate
    gold["annotator"] = names[0]
    gold.to_csv(GOLD_CSV, index=False)
    usable = gold.label_binary.notna()
    print(f"\nwrote {GOLD_CSV.name}: {usable.sum()} usable rows ({int((gold.label_binary == 1).sum())} hate); "
          f"{(~usable).sum()} unsure / not usable are kept but not used")

    hate = gold[gold["class"].str.lower() == "hate"]
    print("hate targets:", hate.target.value_counts().to_dict())
    print("incitement:", hate.incitement.value_counts().sort_index().to_dict())

    # AI annotator vs human - a result in its own right
    ai = gold.sample_id.map(ds.ai_5class)
    both = gold[ai.notna() & ai.isin(["hate", "offensive", "normal"]) & usable]
    if len(both) >= 10:
        ya, yh = (ai[both.index] == "hate"), (both.label_binary == 1)
        print(f"\nAI vs human, hate vs not hate, on {len(both)} rows: agreement {(ya == yh).mean():.0%}, "
              f"kappa {cohen_kappa_score(ya, yh):.2f}; AI precision {(ya & yh).sum() / ya.sum():.2f}, "
              f"AI recall {(ya & yh).sum() / yh.sum():.2f}")
        print(pd.crosstab(ai[gold.index].fillna("(none)").rename("AI"),
                          gold["class"].str.lower().rename("human")).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheets", nargs="+", help="1 or 2 filled annotation workbooks")
    ap.add_argument("--name", nargs="+", help="annotator names, same order as the sheets")
    a = ap.parse_args()
    names = a.name or [f"annotator {i + 1}" for i in range(len(a.sheets))]
    main(a.sheets[:2], names)
