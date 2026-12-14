"""Step 4b - existing Arabic models used as-is (no training). Needs a GPU ideally (Colab).

    python -m src.model.zero_shot hayaa
    python -m src.model.zero_shot levantine
    python -m src.model.zero_shot --model some/hf-model --positive toxic,hate --name mymodel

Prints the model's own label names first: CHECK THEM against the model card.
If a model only exposes LABEL_0/LABEL_1..., the mapping below is an assumption.

Scores every human-labelled message. Writes preds/<name>_binary.csv (and both 'strict' and 'broad' variants for 3-label models).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from transformers import AutoTokenizer

from src.model.baselines import fold_frame, save
from src.datasets.cv import test_rows
from src.utils.common import load_classifier, load_dataset

KNOWN = {
    # name: (hf id, {variant: positive label keywords})
    "hayaa": ("youssefreda9/HAYAA", {"": ["toxic", "offens", "hate", "label_1"]}),
    "levantine": ("amitca71/marbertv2-levantine-incitement-detector",
                  {"strict": ["incit", "label_2"],                 # incitement only
                   "broad": ["incit", "abus", "label_1", "label_2"]}),  # abusive or incitement
}


@torch.no_grad()
def run(hf_id: str, variants: dict, name: str, max_len: int, batch: int):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = load_classifier(hf_id).to(dev).eval()
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    print(f"{hf_id} labels: {id2label}   <- verify against the model card")

    te = test_rows(load_dataset(), "binary")  # every human-labelled message (no training, so no folds)
    texts = te.clean_text.fillna("").tolist()
    probs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
        probs.append(torch.softmax(model(**enc).logits, -1).cpu().numpy())
    probs = np.concatenate(probs)

    for variant, keys in variants.items():
        pos = [i for i, lab in id2label.items() if any(k in lab for k in keys)]
        if not pos or len(pos) == len(id2label):
            raise SystemExit(f"label mapping failed for {variant!r}: {id2label}; pass --positive")
        p = probs[:, pos].sum(1)
        is_pos_top = np.isin(probs.argmax(1), pos)
        print(f"  {variant or 'default'}: positive labels = {[id2label[i] for i in pos]}")
        save(f"{name}{'_' + variant if variant else ''}_binary", [fold_frame(te, is_pos_top, p, -1)], "binary")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="?", choices=list(KNOWN))
    ap.add_argument("--model", help="any HF text-classification model id")
    ap.add_argument("--positive", help="comma-separated keywords of label names that mean hate/toxic")
    ap.add_argument("--name")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    if a.which:
        hf_id, variants = KNOWN[a.which]
        if a.positive:
            variants = {"": a.positive.lower().split(",")}
        run(hf_id, variants, a.name or a.which, a.max_len, a.batch)
    elif a.model and a.positive:
        run(a.model, {"": a.positive.lower().split(",")}, a.name or a.model.split("/")[-1], a.max_len, a.batch)
    else:
        ap.error("give a known model name, or --model and --positive")
