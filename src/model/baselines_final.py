"""Basic baselines on exactly the final folds (same 352 test messages as final_v2).

    python -m src.model.baselines_final                 # --max-batch 0 = same data as final_v2_upto0
    python -m src.metrics.report_combined --runs no_AL=final_v2_upto0_s1,final_v2_upto0_s2,final_v2_upto0_s3 \
                                                 baselines=baselines_final

Majority: always "not hate". TF-IDF: character 2-5-grams + class-balanced logistic regression,
trained on the same balanced training partition (Phoenix + L-HSAB) as the transformers.
Writes results/thresholds/<tag>/predictions.csv in the threshold_optimization format.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.datasets.cv_combined import folds, load_dataset
from src.utils.common import ROOT


def main(a):
    out = ROOT / "results" / "thresholds" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    rows, splits = [], []
    for f, tr, va, te in folds(load_dataset(), "3class", "combined", max_batch=a.max_batch):
        for part, df in (("train", tr), ("val", va), ("test", te)):
            splits.append(df[["sample_id", "y"]].assign(fold=f, split=part))
        clf = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                            max_features=50000),
            LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0))
        clf.fit(tr.clean_text.fillna(""), (tr.y == 2).astype(int))
        probs = {"tfidf": clf.predict_proba(te.clean_text.fillna(""))[:, 1],
                 "majority": np.zeros(len(te))}
        for model, p in probs.items():
            rows.append(te[["sample_id", "y"]].assign(fold=f, model=model, objective="fixed",
                                                      threshold=.5, p_hate=p, pred=(p >= .5).astype(int)))
        print(f"fold {f}: train {len(tr)} | test {len(te)}")
    pd.concat(rows).to_csv(out / "predictions.csv", index=False)
    pd.concat(splits).to_csv(out / "splits.csv", index=False)
    print("Results:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-batch", type=int, default=0)
    ap.add_argument("--tag", default="baselines_final")
    main(ap.parse_args())
