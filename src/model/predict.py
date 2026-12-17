"""Score new, unlabelled Arabic messages using the saved binary demo classifier.

    python -m src.model.predict "رسالة جديدة"
    python -m src.model.predict --file demo_data/messages.csv

Notebook API: from src.model.predict import load, score
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

from src.utils.common import ROOT, clean_text, load_classifier

DEFAULT = ROOT / "models" / "final" / "hayaa"


def load(path=DEFAULT, device="auto"):
    """Load the complete local checkpoint, including tokenizer and metadata."""
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if not (path / "meta.json").is_file():
        raise FileNotFoundError(
            f"{path / 'meta.json'} not found. Download models.zip from Google Drive (see README) "
            "and extract it at the repository root so models/final/hayaa exists."
        )
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if meta.get("context", False):
        raise ValueError("This demo uses text-only checkpoints, not context-pair models.")
    if not (0 <= float(meta["threshold"]) <= 1) or int(meta["max_len"]) <= 0:
        raise ValueError("Invalid threshold or max_len in checkpoint meta.json.")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA isn't available; set device='cpu'.")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = load_classifier(str(path), local_files_only=True).to(dev).eval()
    if model.config.num_labels != 2:
        raise ValueError("The demo requires a binary checkpoint (0=not_hate, 1=hate).")
    # The project's own training code writes these label IDs.
    labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    if labels != {0: "not_hate", 1: "hate"}:
        raise ValueError(f"Unexpected label mapping: {labels}; check checkpoint metadata.")
    return {"tok": tok, "model": model, "meta": meta, "dev": dev, "path": path}


@torch.no_grad()
def score(m, texts, batch=32) -> pd.DataFrame:
    """Return binary classes and probabilities; preserve input order.

    Empty/missing messages are marked INVALID rather than being scored.
    The decision uses the unrounded probability and the saved threshold.
    """
    if batch < 1:
        raise ValueError("batch must be positive")
    if isinstance(texts, str):
        texts = [texts]
    texts = list(texts)
    cleaned = [clean_text(t) if not pd.isna(t) else "" for t in texts]
    valid = [i for i, t in enumerate(cleaned) if t]
    probs = [float("nan")] * len(texts)
    for i in range(0, len(valid), batch):
        indices = valid[i:i + batch]
        enc = m["tok"](
            [cleaned[j] for j in indices], truncation=True,
            max_length=int(m["meta"]["max_len"]), padding=True, return_tensors="pt"
        ).to(m["dev"])
        values = torch.softmax(m["model"](**enc).logits, -1)[:, 1].tolist()
        for j, p in zip(indices, values):
            probs[j] = p
    thr = float(m["meta"]["threshold"])
    predictions = ["INVALID" if pd.isna(p) else ("HATE" if p >= thr else "NOT HATE") for p in probs]
    return pd.DataFrame({
        "text": texts,
        "p_hate": [round(p, 4) for p in probs],
        "p_not_hate": [round(1 - p, 4) for p in probs],
        "prediction": predictions,
        "flag": ["HATE" if p == "HATE" else ("INVALID" if p == "INVALID" else "-") for p in predictions],
    })


def score_file(m, input_path, text_column="text", output_path=None, batch=32):
    """Read a CSV/XLSX, preserve original fields, append scores, write UTF-8 CSV."""
    source = Path(input_path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(source, encoding="utf-8-sig")
    elif suffix == ".xlsx":
        df = pd.read_excel(source)
    else:
        raise ValueError("Provide a .csv or .xlsx file.")
    if text_column not in df:
        raise ValueError(f"Missing text column {text_column!r}; available: {list(df.columns)}")
    scored = score(m, df[text_column].tolist(), batch=batch).drop(columns="text")
    # Do not overwrite existing data, including previously saved prediction columns.
    overlap = set(df) & set(scored)
    if overlap:
        raise ValueError(f"Input already contains output columns {sorted(overlap)}.")
    out = pd.concat([df.reset_index(drop=True), scored], axis=1)
    destination = Path(output_path) if output_path else source.with_name(source.stem + "_scored.csv")
    if destination.resolve() == source.resolve():
        raise ValueError("Output must not overwrite source data.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destination, index=False, encoding="utf-8-sig")
    return out, destination


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("texts", nargs="*")
    ap.add_argument("--file", help="CSV or XLSX")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--output")
    ap.add_argument("--model", default=str(DEFAULT))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--batch", default=32, type=int)
    a = ap.parse_args()
    if a.file and a.texts:
        ap.error("provide either --file or text messages, not both")
    if not a.file and not a.texts:
        ap.error("provide a message or --file")
    m = load(a.model, a.device)
    if a.file:
        out, path = score_file(m, a.file, a.text_column, a.output, a.batch)
        print(f"wrote {path}: {int(out.flag.eq('HATE').sum())} of {len(out)} flagged")
    else:
        with pd.option_context("display.max_colwidth", 80):
            print(score(m, a.texts, batch=a.batch).drop(columns="flag").to_string(index=False))


if __name__ == "__main__":
    main()
