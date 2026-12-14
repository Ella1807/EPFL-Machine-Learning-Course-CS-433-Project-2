"""Demo: classify messages with the final model (trained by hwml.train_final on ALL labelled data).

    python -m hwml.predict "النص هنا" "نص آخر"          # a few messages
    python -m hwml.predict --file messages.csv          # a CSV with a `text` column -> messages_scored.csv

In a notebook:
    from hwml.predict import load, score
    model = load()
    score(model, ["النص هنا", "نص آخر"])
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

from .common import ROOT, clean_text, load_classifier

DEFAULT = ROOT / "models" / "final" / "hayaa"


def load(path=DEFAULT):
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return {"tok": AutoTokenizer.from_pretrained(path), "model": load_classifier(str(path)).to(dev).eval(),
            "meta": meta, "dev": dev}


@torch.no_grad()
def score(m, texts, batch=32) -> pd.DataFrame:
    clean = [clean_text(t) for t in texts]
    probs = []
    for i in range(0, len(clean), batch):
        enc = m["tok"](clean[i:i + batch], truncation=True, max_length=m["meta"]["max_len"], padding=True,
                       return_tensors="pt").to(m["dev"])
        probs += torch.softmax(m["model"](**enc).logits, -1)[:, 1].tolist()
    thr = m["meta"]["threshold"]
    return pd.DataFrame({"text": list(texts), "p_hate": [round(p, 3) for p in probs],
                         "flag": ["HATE" if p >= thr else "-" for p in probs]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("texts", nargs="*")
    ap.add_argument("--file", help="CSV with a `text` column")
    ap.add_argument("--model", default=str(DEFAULT))
    a = ap.parse_args()
    m = load(a.model)
    if a.file:
        df = pd.read_csv(a.file)
        out = pd.concat([df, score(m, df.text.fillna("").tolist()).drop(columns="text")], axis=1)
        path = Path(a.file).with_name(Path(a.file).stem + "_scored.csv")
        out.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"wrote {path}: {int(out.flag.eq('HATE').sum())} of {len(out)} flagged")
    else:
        with pd.option_context("display.max_colwidth", 80):
            print(score(m, a.texts).to_string(index=False))
