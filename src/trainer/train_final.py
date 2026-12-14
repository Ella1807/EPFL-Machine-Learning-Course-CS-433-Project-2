"""Active learning, step A - train ONE model on the labelled pool (with a held-out validation subset), to score the unlabelled pool.

    python -m src.trainer.train_final --init marbert
    python -m src.trainer.train_final --init hayaa

Not for evaluation (use finetune_combined for scores). A small group-held-out part of the
evaluation-eligible Phoenix rows is kept for early stopping (threshold 0.5 unless --tune-threshold).
Writes models/final/<init>/ (model + tokenizer + meta.json with the threshold).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (AutoTokenizer, DataCollatorWithPadding, EarlyStoppingCallback,
                          Trainer, TrainingArguments, set_seed)

from src.datasets.balance_data import balance_training_set
from src.utils.common import ROOT, SCHEMES, load_classifier, model_input
from src.datasets.cv_combined import TRAIN_SOURCES, labelled_pool, load_dataset, test_rows, without_overlap
from src.model.registry import INITS
from src.datasets.encoded import Enc
from src.trainer.weighted import WeightedTrainer
from src.metrics.classification import best_threshold, macro_f1, softmax

FINAL = ROOT / "models" / "final"


def main(a):
    ds = load_dataset()
    pool = labelled_pool(ds, "binary")
    gold = test_rows(ds, "binary")
    # ~1/6 of the eligible Phoenix rows (whole threads), stratified so hate is present
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=a.seed)
    _, vi = next(sgkf.split(gold, gold.label_binary, groups=gold.group))
    va = gold.iloc[vi].copy()
    tr = without_overlap(pool, va)
    if a.train_source in ("phoenix", "lhsab"):
        tr = tr.loc[tr.dataset_origin.eq(a.train_source)].copy()
    elif a.train_source == "combined":
        tr = balance_training_set(tr, seed=a.seed)
    print(f"train {len(tr)} {np.bincount(tr.y, minlength=2)} | val {len(va)} {np.bincount(va.y, minlength=2)}")

    hf_id = INITS.get(a.init, a.init)
    tok = AutoTokenizer.from_pretrained(hf_id)

    def enc(df, y):
        t, c = model_input(df, a.context)
        return Enc(tok, t, c, y, a.max_len)

    d_tr, d_va = enc(tr, tr.y.values), enc(va, va.y.values)
    counts = np.bincount(tr.y.values, minlength=2).astype(float)
    cw = torch.tensor(len(tr) / (2 * np.maximum(counts, 1)), dtype=torch.float)

    set_seed(a.seed)
    model = load_classifier(hf_id, num_labels=2, ignore_mismatched_sizes=True,
                            id2label=dict(enumerate(SCHEMES["binary"])),
                            label2id={l: i for i, l in enumerate(SCHEMES["binary"])})
    out = FINAL / a.init.replace("/", "_")
    args = TrainingArguments(
        output_dir=str(ROOT / "checkpoints" / "final" / out.name), learning_rate=a.lr,
        num_train_epochs=a.epochs, per_device_train_batch_size=a.batch, per_device_eval_batch_size=64,
        warmup_steps=int(0.1 * a.epochs * -(-len(d_tr) // a.batch)), weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True, logging_steps=50, report_to=[],
        seed=a.seed, fp16=torch.cuda.is_available(), disable_tqdm=True)
    trainer = WeightedTrainer(model=model, args=args, train_dataset=d_tr, eval_dataset=d_va,
                              processing_class=tok, compute_metrics=macro_f1, class_weights=cw,
                              data_collator=DataCollatorWithPadding(tok),
                              callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    trainer.train()
    p_va = softmax(trainer.predict(d_va).predictions)[:, 1]
    thr = best_threshold(va.y.values, p_va) if a.tune_threshold else 0.5
    meta = {"init": hf_id, "threshold": thr, "context": a.context, "max_len": a.max_len,
            "train_source": a.train_source, "n_train": len(tr), "n_val": len(va),
            "val_hate_f1": f1_score(va.y, p_va >= thr, zero_division=0),
            "max_batch_in_data": None if "batch" not in ds else float(ds.batch.max())}
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out}  threshold {thr:.2f}  val hate-F1 {meta['val_hate_f1']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="marbert", help="marbert | hayaa | any HF id")
    ap.add_argument("--train-source", default="combined", choices=TRAIN_SOURCES)
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--tune-threshold", action="store_true",
                    help="tune on the ~56 validation rows; off by default: in the ensemble runs a fixed 0.5 "
                         "beat tuned thresholds for every model source")
    main(ap.parse_args())
