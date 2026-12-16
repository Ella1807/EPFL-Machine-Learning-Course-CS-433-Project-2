"""Active learning, step B - score every unlabelled pool message with each final model.

    python -m src.model.score_pool                      # every model in models/final/
    python -m src.model.score_pool --zero-shot hayaa    # also add HAYAA used as-is (a 3rd committee member)

Writes data/processed/pool_scores.csv: sample_id, p_<model>, thr_<model> for each model.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from src.utils.common import PROCESSED, ROOT, load_classifier, model_input
from src.datasets.cv_combined import load_dataset
from src.model.registry import ZERO_SHOT as KNOWN

FINAL = ROOT / "models" / "final"
OUT = PROCESSED / "pool_scores.csv"


@torch.no_grad()
def p_hate(path_or_id, texts, ctx, max_len, batch, positive=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(path_or_id)
    model = load_classifier(path_or_id).to(dev).eval()
    labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    pos = [i for i, l in labels.items() if any(k in l for k in positive)] if positive else [1]
    if not pos or len(pos) == len(labels):
        raise SystemExit(f"{path_or_id}: cannot tell which label means hate: {labels}")
    out = []
    for i in range(0, len(texts), batch):
        args = (texts[i:i + batch],) if ctx is None else (texts[i:i + batch], ctx[i:i + batch])
        enc = tok(*args, truncation="longest_first", max_length=max_len, padding=True,
                  return_tensors="pt").to(dev)
        out.append(torch.softmax(model(**enc).logits, -1)[:, pos].sum(1).cpu().numpy())
    return np.concatenate(out)


def main(a):
    ds = load_dataset()
    pool = ds[ds.split.eq("unlabelled")].reset_index(drop=True)
    if pool.empty:
        raise SystemExit("no unlabelled rows - add data/raw/phoenix_pool.csv and rerun prepare_combined")
    scores = pool[["sample_id"]].copy()
    dirs = sorted(p for p in FINAL.glob("*") if (p / "meta.json").exists())
    if not dirs and not a.zero_shot:
        raise SystemExit(f"no models in {FINAL} - run src.trainer.train_final first")
    for d in dirs:
        meta = json.loads((d / "meta.json").read_text())
        texts, ctx = model_input(pool, meta["context"])
        if ctx is not None:
            cap = int(meta["max_len"] * 2.4)   # same context cap as in training
            ctx = [c[:cap] for c in ctx]
        print(f"scoring {len(pool)} rows with {d.name} (threshold {meta['threshold']:.2f})")
        scores[f"p_{d.name}"] = p_hate(str(d), texts, ctx, meta["max_len"], a.batch)
        scores[f"thr_{d.name}"] = meta["threshold"]
    for name in a.zero_shot or []:
        hf_id, variants = KNOWN[name]
        keys = next(iter(variants.values()))
        print(f"scoring {len(pool)} rows with {name} zero-shot")
        scores[f"p_{name}_zs"] = p_hate(hf_id, pool.clean_text.fillna("").tolist(), None, 128, a.batch, keys)
        scores[f"thr_{name}_zs"] = 0.5
    scores.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(scores)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zero-shot", nargs="*", choices=list(KNOWN), help="add these models used as-is")
    ap.add_argument("--batch", type=int, default=32)
    main(ap.parse_args())
