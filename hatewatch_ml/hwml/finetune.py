"""Step 5 - fine-tune MARBERTv2 (or any BERT-style checkpoint). Run on a GPU (Colab T4 is enough).

    python -m hwml.finetune                                   # MARBERTv2, binary, 3 seeds
    python -m hwml.finetune --init levantine --tag lev        # start from the Levantine incitement model
    python -m hwml.finetune --scheme 3class --context         # 3 classes, parent post as 2nd segment

Training data = train split: human labels where they exist (gold.csv), AI labels elsewhere. 15% of training *groups* are held out
as validation for early stopping and (binary) threshold choice. The test split is never seen.

Writes preds/marbert_<tag>_<scheme>_s<seed>.csv per seed and ..._mean.csv (average of seeds).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, EarlyStoppingCallback,
                          Trainer, TrainingArguments, set_seed)

from .baselines import save
from .common import RESULTS, ROOT, SCHEMES, load_dataset, model_input, train_labels

INITS = {
    "marbert": "UBC-NLP/MARBERTv2",
    "levantine": "amitca71/marbertv2-levantine-incitement-detector",
}


class Enc(torch.utils.data.Dataset):
    def __init__(self, tok, texts, ctx, labels, max_len):
        args = (texts, ctx) if ctx is not None else (texts,)
        if ctx is not None:  # cap context so the message itself keeps most of the token budget
            ctx = [c[:300] for c in ctx]
        self.enc = tok(*args, truncation="longest_first", max_length=max_len)
        self.labels = labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


class WeightedTrainer(Trainer):
    """Cross-entropy with class weights - hate is ~10% of the data."""

    def __init__(self, *a, class_weights=None, **kw):
        super().__init__(*a, **kw)
        self.cw = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        out = model(**inputs)
        loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=self.cw.to(out.logits.device))
        return (loss, out) if return_outputs else loss


def macro_f1(eval_pred):
    logits, labels = eval_pred
    return {"macro_f1": f1_score(labels, logits.argmax(-1), average="macro", zero_division=0)}


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def best_threshold(y, p):
    """Threshold on P(hate) maximising hate-class F1 on validation (binary only)."""
    grid = np.linspace(0.05, 0.95, 37)
    f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f))])


def main(a):
    ds = load_dataset()
    pool = train_labels(ds, a.scheme).reset_index(drop=True)
    test = ds[ds.split == "test"].reset_index(drop=True)
    n_labels = len(SCHEMES[a.scheme])
    hf_id = INITS.get(a.init, a.init)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
    tr_idx, va_idx = next(gss.split(pool, groups=pool.group))
    tr, va = pool.iloc[tr_idx], pool.iloc[va_idx]
    y_tr, y_va = tr.y.values, va.y.values
    print(f"{hf_id} | scheme={a.scheme} context={a.context} | train {len(tr)} "
          f"{np.bincount(y_tr, minlength=n_labels)} | val {len(va)} {np.bincount(y_va, minlength=n_labels)} "
          f"| test {len(test)}")

    counts = np.bincount(y_tr, minlength=n_labels).astype(float)
    cw = torch.tensor(len(y_tr) / (n_labels * np.maximum(counts, 1)), dtype=torch.float)
    tok = AutoTokenizer.from_pretrained(hf_id)

    def enc(df, y):
        t, c = model_input(df, a.context)
        return Enc(tok, t, c, y, a.max_len)

    d_tr, d_va, d_te = enc(tr, y_tr), enc(va, y_va), enc(test, None)
    tag = f"marbert_{a.tag}_{a.scheme}{'_ctx' if a.context else ''}"
    all_probs, log = [], []
    for seed in a.seeds:
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            hf_id, num_labels=n_labels, ignore_mismatched_sizes=True,
            id2label=dict(enumerate(SCHEMES[a.scheme])), label2id={l: i for i, l in enumerate(SCHEMES[a.scheme])})
        out_dir = ROOT / "checkpoints" / f"{tag}_s{seed}"
        args = TrainingArguments(
            output_dir=str(out_dir), learning_rate=a.lr, num_train_epochs=a.epochs,
            per_device_train_batch_size=a.batch, per_device_eval_batch_size=64,
            warmup_steps=int(0.1 * a.epochs * -(-len(d_tr) // a.batch)),  # 10% warmup (works on v4 and v5)
            weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
            logging_steps=20, report_to=[], seed=seed, fp16=torch.cuda.is_available(),
        )
        trainer = WeightedTrainer(
            model=model, args=args, train_dataset=d_tr, eval_dataset=d_va, processing_class=tok,
            compute_metrics=macro_f1, class_weights=cw,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
        trainer.train()

        p_va = softmax(trainer.predict(d_va).predictions)
        p_te = softmax(trainer.predict(d_te).predictions)
        if a.scheme == "binary":
            thr = best_threshold(y_va, p_va[:, 1]) if a.tune_threshold else 0.5
            pred = (p_te[:, 1] >= thr).astype(int)
        else:
            thr, pred = None, p_te.argmax(1)
        val_f1 = f1_score(y_va, p_va.argmax(1), average="macro", zero_division=0)
        log.append({"seed": seed, "val_macro_f1": round(val_f1, 4), "threshold": thr})
        print(f"seed {seed}: val macro-F1 {val_f1:.3f}, threshold {thr}")
        save(f"{tag}_s{seed}", test, pred, p_te[:, -1], a.scheme)
        all_probs.append((p_te, thr))
        if a.save_model:
            trainer.save_model(str(ROOT / "models" / f"{tag}_s{seed}"))
        if not a.keep_checkpoints:
            import shutil
            shutil.rmtree(out_dir, ignore_errors=True)

    # seed-averaged model: usually more stable than any single seed on small data
    p_mean = np.mean([p for p, _ in all_probs], axis=0)
    if a.scheme == "binary":
        thr = float(np.mean([t for _, t in all_probs]))
        pred = (p_mean[:, 1] >= thr).astype(int)
    else:
        pred = p_mean.argmax(1)
    save(f"{tag}_mean", test, pred, p_mean[:, -1], a.scheme)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{tag}_trainlog.json").write_text(json.dumps({"model": hf_id, "args": vars(a), "seeds": log}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="marbert", help="marbert | levantine | any HF id or local path")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--scheme", default="binary", choices=list(SCHEMES))
    ap.add_argument("--context", action="store_true", help="feed parent post/topic as 2nd segment")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--no-threshold", dest="tune_threshold", action="store_false")
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--keep-checkpoints", action="store_true")
    main(ap.parse_args())
