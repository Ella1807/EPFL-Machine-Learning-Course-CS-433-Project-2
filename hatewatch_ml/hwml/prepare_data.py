"""Step 1 - merge the data sources, clean, and fix the train/test split.

    python -m hwml.prepare_data data/raw/HateWatch_Facebook_X_annotations.xlsx \
        --review400 data/raw/HateWatch_5classes_400.xlsx --review200 data/raw/HateWatch_5classes_200.xlsx

Sources:
  * the first annotation workbook (767 rows, old AI labels)
  * the teammate's 5-class review files: 400 rows (358 already in the workbook + 42 new
    Facebook posts) with NEWER AI labels; the 200 file is a subset of the 400.

Label used for each row ("ai_5class"): the teammate's 5-class label if the row is in the 400
file, otherwise the old AI label mapped to the same 5 categories. Human labels, once they
exist, override both (see common.train_labels / merge_gold).

Split (column `split`):
    test     -> the 200 review rows: the human-labelled evaluation set
    train    -> everything else that is usable
    excluded -> unusable text, or a duplicate of another row

Column `review`: "test" (the 200), "extra" (the other 200 of the 400), or "" - this decides
which rows go in the annotation sheets.

Leakage rule: identical / near-identical texts are never split across train and test (the
copy outside test is excluded). Other comments from the same Facebook thread MAY be in
training: every thread has comments in the 200, so excluding whole threads would cost
~124 training rows. This is a small, known optimism in the Facebook-comment scores.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import DATASET_CSV, PROCESSED, clean_text, dedupe_key, five_to, old_ai_to_five


def load_review(path400: str, path200: str) -> pd.DataFrame:
    rev = pd.read_excel(path400, sheet_name="Review", dtype={"sample_id": str})
    prov = pd.read_excel(path400, sheet_name="Provisional labels", dtype={"sample_id": str})
    ids200 = set(pd.read_excel(path200, sheet_name="Review", dtype={"sample_id": str}).sample_id)
    if not ids200 <= set(rev.sample_id):
        raise SystemExit("the 200 file is not a subset of the 400 file")
    rev = rev.merge(prov[["sample_id", "ai_label_5class"]], on="sample_id", how="left")
    rev["review"] = np.where(rev.sample_id.isin(ids200), "test", "extra")
    return rev.rename(columns={"original_text": "text"})


def group_id(row) -> str:
    """Thread/post id - used to keep the validation split inside training honest."""
    if isinstance(row.post_id, str) and row.post_id:
        return "post:" + row.post_id
    return "row:" + row.sample_id


def main(xlsx: str, review400: str, review200: str) -> pd.DataFrame:
    base = pd.read_excel(xlsx, sheet_name="Annotations", dtype={"sample_id": str})
    rev = load_review(review400, review200)

    base["ai_5class"] = base.apply(old_ai_to_five, axis=1)
    base["ai_source"] = "old AI (workbook)"
    new_rows = rev[~rev.sample_id.isin(base.sample_id)].copy()
    new_rows["annotation_method"] = "5-class review (new rows)"
    df = pd.concat([base, new_rows[[c for c in new_rows.columns if c in base.columns or c == "sample_id"]]],
                   ignore_index=True)

    r = rev.set_index("sample_id")
    in_rev = df.sample_id.isin(r.index)
    df.loc[in_rev, "ai_5class"] = df.loc[in_rev, "sample_id"].map(r.ai_label_5class).str.lower()
    df.loc[in_rev, "ai_source"] = "5-class review (teammate)"
    df["review"] = df.sample_id.map(r.review).fillna("")
    df["ai_binary"] = df.ai_5class.map(lambda v: five_to(v, "binary"))
    df["ai_3class"] = df.ai_5class.map(lambda v: five_to(v, "3class"))

    df["clean_text"] = df.text.map(clean_text)
    df["clean_context"] = df.context_post.map(clean_text)
    df["group"] = df.apply(group_id, axis=1)
    df["dkey"] = df.clean_text.map(dedupe_key)

    df["split"] = np.where(df.review == "test", "test", "train")
    unusable = (df.text_usable == "No") | (df.clean_text.str.len() < 3)
    df.loc[unusable & (df.split == "train"), "split"] = "excluded"
    # duplicates: keep one copy, preferring the test copy; drop copies of test texts from train
    df["_order"] = np.where(df.split == "test", 0, 1)
    df = df.sort_values(["_order"], kind="stable")
    dup = df.duplicated("dkey") & (df.dkey != "")
    test_keys = set(df.loc[df.split == "test", "dkey"]) - {""}
    df.loc[dup & (df.split == "train"), "split"] = "excluded"
    df.loc[(df.split == "train") & df.dkey.isin(test_keys), "split"] = "excluded"
    df = df.sort_index()
    n_dup_test = int((dup & (df.split == "test")).sum())

    keep = ["sample_id", "platform", "text_type", "post_id", "comment_id", "date", "group", "split", "review",
            "text", "context_post", "clean_text", "clean_context", "ai_5class", "ai_binary", "ai_3class",
            "ai_source", "target_group", "annotation_method", "text_usable"]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df[keep].to_csv(DATASET_CSV, index=False)

    print(f"{len(base)} workbook rows + {len(new_rows)} new review rows = {len(df)} -> {DATASET_CSV.name}")
    print("split:", df.split.value_counts().to_dict())
    if n_dup_test:
        print(f"  note: {n_dup_test} test rows are duplicates of other test rows")
    for s in ("train", "test"):
        d = df[df.split == s]
        print(f"{s:5s} AI labels (5 cat.): {d.ai_5class.value_counts().to_dict()}")
    tr = df[df.split == "train"]
    print(f"train usable: binary {int(tr.ai_binary.notna().sum())} rows ({int((tr.ai_binary == 1).sum())} hate), "
          f"3class {int(tr.ai_3class.notna().sum())} rows")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx")
    ap.add_argument("--review400", required=True)
    ap.add_argument("--review200", required=True)
    a = ap.parse_args()
    main(a.xlsx, a.review400, a.review200)
