"""Shared helpers: paths, Arabic text cleaning, label mapping."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
PREDS = ROOT / "preds"
RESULTS = ROOT / "results"
ANNOTATION = ROOT / "annotation"

DATASET_CSV = PROCESSED / "dataset.csv"
GOLD_CSV = PROCESSED / "gold.csv"

SEED = 42

# ---------------------------------------------------------------- cleaning
# Light normalisation only. MARBERT was pre-trained on raw tweets, so we keep
# emojis, dialect spelling and hamza/alef variants. We only:
#   - map the export's masks to the tokens MARBERT saw in pre-training (USER, URL)
#   - strip tatweel and Quranic/diacritic marks
#   - collapse letters repeated 3+ times (جمييييل -> جمييل)
#   - collapse whitespace
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_REPEAT = re.compile(r"(.)\1{2,}")
_SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    t = str(text)
    t = t.replace("[USER]", " USER ").replace("[URL]", " URL ").replace("[NUMBER]", " NUM ")
    t = re.sub(r"@\w+", " USER ", t)
    t = re.sub(r"https?://\S+", " URL ", t)
    t = t.replace(_TATWEEL, "")
    t = _DIACRITICS.sub("", t)
    t = _REPEAT.sub(r"\1\1", t)
    return _SPACES.sub(" ", t).strip()


def dedupe_key(text: str) -> str:
    """Aggressive key used only to detect (near-)duplicates, never fed to models."""
    t = re.sub(r"\b(USER|URL|NUM)\b", "", text)
    t = re.sub(r"[إأآا]", "ا", t)
    t = t.replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[^\w]", "", t)
    return t[:200]


# ---------------------------------------------------------------- labels
# Two label schemes are supported everywhere:
#   binary : 1 = hate, 0 = not hate
#   3class : 0 = normal, 1 = offensive (not hate), 2 = hate
SCHEMES = {
    "binary": ["not_hate", "hate"],
    "3class": ["normal", "offensive", "hate"],
}


# Every label, AI or human, is first expressed in the 5 review categories, then mapped to a scheme.
# "not_hate" only exists for old AI rows that said "not hate" without saying offensive vs normal.
FIVE = ["hate", "offensive", "normal", "unsure", "not usable"]
_FIVE_TO = {
    "binary": {"hate": 1, "offensive": 0, "normal": 0, "not_hate": 0},
    "3class": {"hate": 2, "offensive": 1, "normal": 0},
}


def old_ai_to_five(row: pd.Series) -> str:
    """Map the first workbook's AI columns (speech_class / hate_speech) to the 5 categories."""
    sc = str(row.get("speech_class")).strip()
    hs = str(row.get("hate_speech")).strip()
    m = {"Hate speech": "hate", "Offensive": "offensive", "Non-offensive": "normal", "Unclear": "unsure"}
    if sc in m:
        return m[sc]
    if hs in ("0", "0.0"):
        return "not_hate"
    if hs in ("1", "1.0"):
        return "hate"
    return "unsure"


def five_to(label, scheme: str):
    """5-category label -> scheme label; NaN for unsure / not usable / unknown."""
    return _FIVE_TO[scheme].get(str(label).strip().lower(), np.nan)


# Human annotation sheet values -> labels
HUMAN_CLASS = {
    "hate": "hate",
    "offensive (not hate)": "offensive",
    "normal": "normal",
    "unsure": None,
    "not usable": None,
}


def human_label(value, scheme: str):
    return five_to(HUMAN_CLASS.get(str(value).strip().lower()), scheme)


def load_dataset() -> pd.DataFrame:
    if not DATASET_CSV.exists():
        raise SystemExit(f"{DATASET_CSV} missing - run `python -m hwml.prepare_data <xlsx>` first")
    return pd.read_csv(DATASET_CSV, dtype={"sample_id": str})


def model_input(df: pd.DataFrame, use_context: bool) -> tuple[list[str], list[str] | None]:
    text = df["clean_text"].fillna("").tolist()
    if not use_context:
        return text, None
    ctx = df["clean_context"].fillna("").tolist()
    return text, ctx


def load_classifier(hf_id: str, **kw):
    """Load a sequence classifier; falls back to BERT when a checkpoint's config.json has
    no `model_type` (e.g. amitca71/marbertv2-levantine-incitement-detector).
    MARBERT and its fine-tuned versions are standard BERT-base models."""
    from transformers import AutoModelForSequenceClassification, BertConfig, BertForSequenceClassification
    import torch

    # Intel XPU: use the standard attention implementation and avoid Hub kernels.
    # Leave CPU and CUDA loading unchanged.
    if (not torch.cuda.is_available()
            and hasattr(torch, "xpu") and torch.xpu.is_available()):
        kw["attn_implementation"] = "eager"
        print("Intel XPU: external kernels disabled; eager attention enabled.", flush=True)

    try:
        return AutoModelForSequenceClassification.from_pretrained(hf_id, **kw)
    except ValueError as e:
        if "model_type" not in str(e):
            raise
        print(f"  {hf_id}: config has no model_type -> loading as BERT")
        cfg_kw = {k: kw.pop(k) for k in ("num_labels", "id2label", "label2id") if k in kw}
        config = BertConfig.from_pretrained(hf_id, **cfg_kw)
        return BertForSequenceClassification.from_pretrained(hf_id, config=config, **kw)
