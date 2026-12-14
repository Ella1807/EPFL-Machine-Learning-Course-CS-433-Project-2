"""Step 4a - simple baselines, evaluated with the same cross-validation as MARBERT (no GPU needed).

    python -m src.model.baselines majority                     # always "not hate": the floor
    python -m src.model.baselines tfidf [--scheme 3class] [--train-source all|human|ai]
    python -m src.model.baselines lexicon --repo ../hatewatch --score-fn src.keywords:<function>

Each writes preds/<name>.csv with one row per human-labelled test message:
    sample_id, pred, prob (P(hate), may be empty), fold, scheme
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

from src.utils.common import PREDS, SCHEMES, load_dataset
from src.datasets.cv import TRAIN_SOURCES, folds, test_rows


def save(name: str, rows: list[pd.DataFrame], scheme: str):
    """rows: per-fold frames with sample_id, pred, prob, fold."""
    PREDS.mkdir(exist_ok=True)
    out = pd.concat(rows, ignore_index=True)
    out["scheme"] = scheme
    out["pred"] = out.pred.astype(int)
    path = PREDS / f"{name}.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path.relative_to(PREDS.parent)}  ({len(out)} rows, predicted {out.pred.value_counts().to_dict()})")


def fold_frame(te, pred, prob, fold):
    return pd.DataFrame({"sample_id": te.sample_id.values, "pred": np.asarray(pred, dtype=int),
                         "prob": prob if prob is not None else np.nan, "fold": fold})


def majority(scheme: str):
    """Always predict 'not hate' / 'normal' - every model must beat this."""
    te = test_rows(load_dataset(), scheme)
    save(f"majority_{scheme}", [fold_frame(te, np.zeros(len(te)), np.zeros(len(te)), -1)], scheme)


def tfidf(scheme: str, train_source: str):
    ds = load_dataset()
    hate = len(SCHEMES[scheme]) - 1
    rows = []
    for i, tr, te in folds(ds, scheme, train_source):
        # character n-grams cope with Arabic prefixes/suffixes and dialect spelling
        clf = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=50000),
            LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0),
        )
        clf.fit(tr.clean_text, tr.y)
        proba = clf.predict_proba(te.clean_text)
        p_hate = proba[:, list(clf.classes_).index(hate)] if hate in clf.classes_ else np.zeros(len(te))
        rows.append(fold_frame(te, clf.classes_[proba.argmax(1)], p_hate, i))
        print(f"  fold {i}: trained on {len(tr)} rows {tr.label_source.value_counts().to_dict()}")
    suffix = "" if train_source == "all" else f"_{train_source}"
    save(f"tfidf_{scheme}{suffix}", rows, scheme)


def lexicon(repo: str, score_fn: str, threshold: float):
    """Wrap the existing rule-based scorer from the HateWatch repo (src/keywords.py). No training,
    so no folds: it scores every test message. score_fn = 'module:function'; the function takes a
    text and returns a number or a dict/object with a 'score' field."""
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
    te = test_rows(load_dataset(), "binary")
    scores = []
    for t in te.text.fillna(""):  # raw text: the lexicon does its own normalisation
        s = fn(t)
        s = s.get("score", 0) if isinstance(s, dict) else getattr(s, "score", s)
        scores.append(float(s))
    scores = np.array(scores)
    prob = 1 - np.exp(-np.clip(scores, 0, None) / threshold)  # monotone pseudo-probability, for PR-AUC
    save("lexicon_binary", [fold_frame(te, scores >= threshold, prob, -1)], "binary")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["majority", "tfidf", "lexicon"])
    ap.add_argument("--scheme", default="binary", choices=list(SCHEMES))
    ap.add_argument("--train-source", default="all", choices=TRAIN_SOURCES)
    ap.add_argument("--repo", default="../hatewatch", help="path to the HateWatch repo (for lexicon)")
    ap.add_argument("--score-fn", default="src.keywords:score_text")
    ap.add_argument("--threshold", type=float, default=3.0, help="lexicon is_hit threshold (README: 3)")
    a = ap.parse_args()
    if a.which == "majority":
        majority(a.scheme)
    elif a.which == "tfidf":
        tfidf(a.scheme, a.train_source)
    else:
        lexicon(a.repo, a.score_fn, a.threshold)
