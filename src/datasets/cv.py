"""Cross-validation on the human-labelled messages - shared by every model.

Why: we only have ~180 human-labelled rows. Holding out a fixed test set would leave too few to
train or to test on. With k-fold cross-validation every human row is tested exactly once, by a
model that never saw it, and the scores are computed on all of them together ("out-of-fold").

How (`folds()`):
  1. Test rows = human-labelled rows with a usable label (not unsure / not usable), split into k
     folds with StratifiedGroupKFold: each fold has about the same share of hate, and a post and
     its comments are always in the same fold.
  2. Training rows for fold i = every usable row in the pool that
       - has a label: the human label if there is one, otherwise the AI label,
       - is NOT in a post (group) that is tested in fold i, and is not a duplicate of a test text.
  3. `train_source` restricts training rows, for the ablation "do AI labels help?":
       all   -> human + AI labels (default)
       human -> human-labelled rows only
       ai    -> AI-labelled rows only (no human labels at all in training)
       enriched -> human labels + AI labels from the enriched extraction only, i.e. without the
                   Alawite-focused first extraction (tests whether its bias / label noise hurts)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.common import GOLD_CSV, SEED

K = 5
TRAIN_SOURCES = ("all", "human", "ai", "enriched")


def load_gold() -> pd.DataFrame:
    if not GOLD_CSV.exists():
        raise SystemExit(f"{GOLD_CSV.name} missing - run `python -m src.datasets.merge_gold <filled sheet>` first")
    return pd.read_csv(GOLD_CSV, dtype={"sample_id": str}).set_index("sample_id")


def labelled_pool(df: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """All usable rows with their best label in `y` and where it came from in `label_source`."""
    gold = load_gold()
    pool = df[df.split == "pool"].copy()
    is_h = pool.sample_id.isin(gold.index)
    pool["label_source"] = np.where(is_h, "human", "ai")
    pool["y"] = pool[f"ai_{scheme}"]
    # a human label always wins, including "unsure" / "not usable" (-> NaN -> not used)
    pool.loc[is_h, "y"] = pool.loc[is_h, "sample_id"].map(gold[f"label_{scheme}"])
    return pool


def test_rows(df: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """The evaluation set: human-labelled pool rows with a usable label."""
    pool = labelled_pool(df, scheme)
    t = pool[(pool.label_source == "human") & pool.y.notna()].copy()
    t["y"] = t.y.astype(int)
    return t


def folds(df: pd.DataFrame, scheme: str, train_source: str = "all", k: int = K, seed: int = SEED):
    """Yield (fold, train_df, test_df); both have an int column `y`."""
    if train_source not in TRAIN_SOURCES:
        raise ValueError(f"train_source must be one of {TRAIN_SOURCES}")
    pool = labelled_pool(df, scheme)
    test_all = test_rows(df, scheme)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for i, (_, te_idx) in enumerate(sgkf.split(test_all, test_all.y, groups=test_all.group)):
        te = test_all.iloc[te_idx]
        tr = pool[~pool.group.isin(set(te.group)) & ~pool.dkey.isin(set(te.dkey) - {""}) & pool.y.notna()]
        if train_source in ("human", "ai"):
            tr = tr[tr.label_source == train_source]
        elif train_source == "enriched":
            tr = tr[(tr.label_source == "human") | (tr.source == "enriched")]
        tr = tr.copy()
        tr["y"] = tr.y.astype(int)
        yield i, tr, te


def describe(df: pd.DataFrame, scheme: str = "binary", train_source: str = "all"):
    for i, tr, te in folds(df, scheme, train_source):
        print(f"fold {i}: train {len(tr)} ({int(tr.y.eq(tr.y.max()).sum())} hate; "
              f"{tr.label_source.value_counts().to_dict()}) | test {len(te)} ({int(te.y.eq(te.y.max()).sum())} hate)")


if __name__ == "__main__":
    import argparse

    from .common import load_dataset
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scheme", default="binary")
    ap.add_argument("--train-source", default="all", choices=TRAIN_SOURCES)
    a = ap.parse_args()
    describe(load_dataset(), a.scheme, a.train_source)
