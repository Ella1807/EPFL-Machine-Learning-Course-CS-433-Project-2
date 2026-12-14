"""Step 1 - merge every data source, clean the text, mark unusable / duplicate rows.

    python -m legacy.prepare_data data/raw/HateWatch_Facebook_X_annotations.xlsx \
        --review400 data/raw/HateWatch_5classes_400.xlsx --review200 data/raw/HateWatch_5classes_200.xlsx \
        --enriched data/raw/HateWatch_400_hate_enriched_review.xlsx

Sources (column `source`):
  workbook   the first annotation workbook (767 rows, old AI labels)
  review400  the 5-class review: 42 new Facebook posts + newer AI labels for 358 workbook rows
  enriched   the enriched 400 across 5 searched groups (comments come with their parent post).
             Human labels for it come later, from merge_gold.

`ai_5class` = best AI label available (enriched AI label > 5-class review > old AI label).
`split`:  pool     -> usable; cross-validation decides train/test per fold (see src/datasets/cv.py)
          excluded -> unusable text, or a duplicate of another row (the enriched copy is kept)
`group`:  post id - a post and its comments always stay on the same side of a split.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.utils.common import DATASET_CSV, PROCESSED, clean_text, dedupe_key, five_to, old_ai_to_five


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


def load_enriched(path: str) -> pd.DataFrame:
    e = pd.read_excel(path, sheet_name="Annotation", dtype={"sample_id": str, "post_id": str, "comment_id": str})
    e = e.rename(columns={"text_to_label": "text", "parent_post_context": "context_post", "message_date": "date"})
    e["ai_5class"] = e["ai_label"].str.lower() if "ai_label" in e else np.nan
    e["ai_source"] = np.where(e.ai_5class.notna(), "enriched (AI)", "none (lexical candidate)")
    e["annotation_method"] = "enriched 400"
    e["source"] = "enriched"
    return e


def main(xlsx: str, review400: str, review200: str, enriched: str | None = None) -> pd.DataFrame:
    base = pd.read_excel(xlsx, sheet_name="Annotations", dtype={"sample_id": str})
    rev = load_review(review400, review200)
    base["source"] = "workbook"

    base["ai_5class"] = base.apply(old_ai_to_five, axis=1)
    base["ai_source"] = "old AI (workbook)"
    new_rows = rev[~rev.sample_id.isin(base.sample_id)].copy()
    new_rows["annotation_method"] = "5-class review (new rows)"
    new_rows["source"] = "review400"
    df = pd.concat([base, new_rows[[c for c in new_rows.columns if c in base.columns or c == "sample_id"]]],
                   ignore_index=True)

    r = rev.set_index("sample_id")
    in_rev = df.sample_id.isin(r.index)
    df.loc[in_rev, "ai_5class"] = df.loc[in_rev, "sample_id"].map(r.ai_label_5class).str.lower()
    df.loc[in_rev, "ai_source"] = "5-class review (teammate)"
    df["review"] = df.sample_id.map(r.review).fillna("")
    n_enriched = 0
    if enriched:
        e = load_enriched(enriched)
        clash = set(e.sample_id) & set(df.sample_id)
        if clash:
            raise SystemExit(f"{len(clash)} enriched sample_ids already exist in the workbook")
        df = pd.concat([e[[c for c in e.columns if c in df.columns or c == "searched_group"]], df],
                       ignore_index=True)   # enriched first -> kept when deduplicating
        n_enriched = len(e)
    df["ai_binary"] = df.ai_5class.map(lambda v: five_to(v, "binary"))
    df["ai_3class"] = df.ai_5class.map(lambda v: five_to(v, "3class"))

    df["clean_text"] = df.text.map(clean_text)
    df["clean_context"] = df.context_post.map(clean_text)
    df["group"] = df.apply(group_id, axis=1)
    df["dkey"] = df.clean_text.map(dedupe_key)

    df["split"] = "pool"
    unusable = (df.text_usable == "No") | (df.clean_text.str.len() < 3)
    df.loc[unusable, "split"] = "excluded"
    # duplicates: keep the first copy (enriched rows come first, so the human-labelled copy survives)
    dup = df.duplicated("dkey") & (df.dkey != "")
    df.loc[dup & (df.split == "pool"), "split"] = "excluded"

    if "searched_group" not in df:
        df["searched_group"] = np.nan
    keep = ["sample_id", "source", "platform", "searched_group", "text_type", "post_id", "comment_id", "date",
            "group", "dkey", "split", "review",
            "text", "context_post", "clean_text", "clean_context", "ai_5class", "ai_binary", "ai_3class",
            "ai_source", "target_group", "annotation_method", "text_usable"]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df[keep].to_csv(DATASET_CSV, index=False)

    print(f"{len(base)} workbook + {len(new_rows)} review-400 + {n_enriched} enriched = {len(df)} rows "
          f"-> {DATASET_CSV.name}")
    print("split:", df.split.value_counts().to_dict())
    print(pd.crosstab(df.source, df.split).to_string())
    pool = df[df.split == "pool"]
    print(f"pool with an AI label: binary {int(pool.ai_binary.notna().sum())} rows "
          f"({int((pool.ai_binary == 1).sum())} hate)")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx")
    ap.add_argument("--review400", required=True)
    ap.add_argument("--review200", required=True)
    ap.add_argument("--enriched", help="the enriched-400 REVIEW workbook (has the AI labels)")
    a = ap.parse_args()
    main(a.xlsx, a.review400, a.review200, a.enriched)
