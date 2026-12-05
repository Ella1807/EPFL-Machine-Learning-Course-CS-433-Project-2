"""Step 4a - cheap baselines (no GPU needed).

    python -m hwml.baselines tfidf   [--scheme binary|3class]
    python -m hwml.baselines lexicon --repo ../hatewatch [--score-fn src.keywords:score_text]

Each writes preds/<name>.csv with columns: sample_id, pred, prob (prob of 'hate', may be empty).
"""
from __future__ import annotations

import argparse
import importlib
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .common import PREDS, SCHEMES, load_dataset, train_labels


def save(name: str, test: pd.DataFrame, pred, prob=None, scheme="binary"):
    PREDS.mkdir(exist_ok=True)
    out = pd.DataFrame({"sample_id": test.sample_id.values, "pred": np.asarray(pred, dtype=int),
                        "prob": prob if prob is not None else np.nan, "scheme": scheme})
    path = PREDS / f"{name}.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path.relative_to(PREDS.parent)}  ({out.pred.value_counts().to_dict()})")


def tfidf(scheme: str):
    ds = load_dataset()
    tr = train_labels(ds, scheme)
    te = ds[ds.split == "test"]
    # character n-grams cope with dialect spelling variation better than words
    clf = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=50000),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0),
    )
    print(f"training on {len(tr)} rows ({tr.label_source.value_counts().to_dict()})")
    clf.fit(tr.clean_text, tr.y)
    proba = clf.predict_proba(te.clean_text)
    hate_idx = list(clf.classes_).index(len(SCHEMES[scheme]) - 1)
    save(f"tfidf_{scheme}", te, clf.classes_[proba.argmax(1)], proba[:, hate_idx], scheme)


def lexicon(repo: str, score_fn: str, threshold: float):
    """Wrap the existing rule-based scorer from the HateWatch repo (src/keywords.py).

    score_fn is 'module:function'. The function must take a message text and return either
    a number or a dict/object with a 'score' field. Edit --score-fn if the name differs.
    """
    sys.path.insert(0, repo)
    mod_name, fn_name = score_fn.split(":")
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise SystemExit(f"could not import {mod_name} from {repo}: {e}")
    if not hasattr(mod, fn_name):
        names = [n for n in dir(mod) if "score" in n.lower() and not n.startswith("_")]
        raise SystemExit(f"{mod_name} has no {fn_name}(). Scoring-like names found: {names}\n"
                         "rerun with --score-fn module:function")
    fn = getattr(mod, fn_name)
    ds = load_dataset()
    te = ds[ds.split == "test"]
    scores = []
    for t in te.text.fillna(""):  # raw text: the lexicon does its own normalisation
        s = fn(t)
        if isinstance(s, dict):
            s = s.get("score", 0)
        elif hasattr(s, "score"):
            s = s.score
        scores.append(float(s))
    scores = np.array(scores)
    # map the score to a pseudo-probability so PR-AUC can be computed
    save("lexicon_binary", te, scores >= threshold, 1 - np.exp(-np.clip(scores, 0, None) / threshold))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["tfidf", "lexicon"])
    ap.add_argument("--scheme", default="binary", choices=list(SCHEMES))
    ap.add_argument("--repo", default="../hatewatch", help="path to the HateWatch repo (for lexicon)")
    ap.add_argument("--score-fn", default="src.keywords:score_text")
    ap.add_argument("--threshold", type=float, default=3.0, help="lexicon is_hit threshold (README: 3)")
    a = ap.parse_args()
    if a.which == "tfidf":
        tfidf(a.scheme)
    else:
        lexicon(a.repo, a.score_fn, a.threshold)
