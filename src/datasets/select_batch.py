"""Active learning, step C - choose the next batch for the annotator and build her blind sheet.

    python -m src.datasets.select_batch --n 80

Uses data/processed/pool_scores.csv (src.model.score_pool) and the AI label of the pool, if any.
The batch is made of:
  random        --random-share of the batch (default 20%), uniformly from the pool.
                These become TEST rows: they keep the evaluation set representative.
  disagreement  the committee (fine-tuned models, zero-shot model, AI label) votes both ways
  uncertain     all agree, but P(hate) is closest to each model's threshold
Active (non-random) rows are spread over searched groups with an equal quota per group, so rare
groups (Bedouins / Tribes, Kurds) are not crowded out, and at most --max-per-thread rows come from
one post thread. Active rows are used for TRAINING only (see prepare_combined).

Writes annotation/active/al_batch<k>_selection.csv (why each row was picked - NOT for the annotator)
and annotation/active/al_batch<k>_blind.xlsx (no model information). The annotator saves her
labelled copy as al_batch<k>_filled.xlsx in the same folder; then rerun prepare_combined.
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from src.utils.common import ANNOTATION, PROCESSED, SEED
from src.datasets.cv_combined import load_dataset
from src.datasets.make_annotation_sheet import build, priority_order

ACTIVE_DIR = ANNOTATION / "active"


def committee(cand: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Add margin (distance to threshold, mean over models), votes and disagreement."""
    df = cand.merge(scores, on="sample_id", how="inner")
    names = [c[2:] for c in scores.columns if c.startswith("p_")]
    margins = np.column_stack([df[f"p_{m}"] - df[f"thr_{m}"] for m in names])
    votes = pd.DataFrame(margins >= 0, columns=names, index=df.index).astype(float)
    if "ai_binary" in df and df.ai_binary.notna().any():
        votes["ai_label"] = df.ai_binary          # NaN when there is no AI label: ignored
    df["p_mean"] = df[[f"p_{m}" for m in names]].mean(axis=1)
    df["margin"] = np.abs(margins).mean(axis=1)
    df["hate_votes"] = votes.sum(axis=1, skipna=True).astype(int)
    df["n_votes"] = votes.notna().sum(axis=1)
    df["disagreement"] = (df.hate_votes > 0) & (df.hate_votes < df.n_votes)
    return df


def pick(df: pd.DataFrame, n: int, random_share: float, max_per_thread: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["searched_group"] = df.searched_group.fillna("(none)")
    n_random = int(round(n * random_share))
    rand = df.sample(n=min(n_random, len(df)), random_state=seed).assign(selection="random")
    rest = df.drop(rand.index)
    # most informative first: committee disagreement, then smallest margin, ties broken at random
    rest = rest.assign(_tie=rng.random(len(rest))).sort_values(
        ["disagreement", "margin", "_tie"], ascending=[False, True, True])
    thread_count = rand.group.value_counts().to_dict()
    chosen = []

    def take(rows, k):
        got = 0
        for idx, r in rows.iterrows():
            if got >= k:
                break
            if idx in chosen or thread_count.get(r.group, 0) >= max_per_thread:
                continue
            chosen.append(idx)
            thread_count[r.group] = thread_count.get(r.group, 0) + 1
            got += 1

    n_active = n - len(rand)
    groups = sorted(rest.searched_group.unique())
    for g in groups:                                  # equal quota per searched group ...
        take(rest[rest.searched_group.eq(g)], n_active // max(len(groups), 1))
    take(rest, n_active - len(chosen))                # ... then fill the rest by global rank
    act = rest.loc[chosen]
    act = act.assign(selection=np.where(act.disagreement, "disagreement", "uncertain"))
    return pd.concat([rand, act]).drop(columns="_tie", errors="ignore")


def next_batch_number(force: bool) -> int:
    done = {int(re.search(r"batch(\d+)", p.stem).group(1)) for p in ACTIVE_DIR.glob("al_batch*_selection.csv")}
    filled = {int(re.search(r"batch(\d+)", p.stem).group(1)) for p in ACTIVE_DIR.glob("al_batch*_filled.xlsx")}
    if done - filled and not force:
        raise SystemExit(f"batch(es) {sorted(done - filled)} selected but not labelled yet - "
                         "label them first (or --force)")
    return max(done, default=0) + 1


def main(a):
    ACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    k = next_batch_number(a.force)
    ds = load_dataset()
    # never pick a row twice, even if prepare_combined was not rerun after the last batch
    taken = set()
    for p in ACTIVE_DIR.glob("al_batch*_selection.csv"):
        taken |= set(pd.read_csv(p, dtype={"sample_id": str}).sample_id)
    cand = ds[ds.split.eq("unlabelled") & ~ds.sample_id.isin(taken)]
    scores = pd.read_csv(PROCESSED / "pool_scores.csv", dtype={"sample_id": str})
    df = committee(cand, scores)
    if len(df) < len(cand):
        print(f"note: {len(cand) - len(df)} unlabelled rows have no scores - rerun score_pool")
    batch = pick(df, a.n, a.random_share, a.max_per_thread, SEED + k)

    print(f"batch {k}: {len(batch)} rows")
    print(pd.crosstab(batch.searched_group, batch.selection, margins=True).to_string())
    keep = ["sample_id", "selection", "searched_group", "platform", "text_type", "p_mean", "margin",
            "hate_votes", "n_votes"]
    batch[keep].to_csv(ACTIVE_DIR / f"al_batch{k}_selection.csv", index=False)

    # blind sheet: random and active rows mixed, interleaved by group, no model information
    sheet = priority_order(batch.sample(frac=1, random_state=SEED + k), key="searched_group")
    sheet.insert(0, "priority", range(1, len(sheet) + 1))
    build(sheet, ACTIVE_DIR / f"al_batch{k}_blind.xlsx", f"- active learning batch {k}",
          [("searched group", "searched_group", 14)])
    print(f"-> give al_batch{k}_blind.xlsx to the annotator; she saves it as al_batch{k}_filled.xlsx")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=80, help="rows in this batch")
    ap.add_argument("--random-share", type=float, default=0.2)
    ap.add_argument("--max-per-thread", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="select even if an earlier batch is unlabelled")
    main(ap.parse_args())
