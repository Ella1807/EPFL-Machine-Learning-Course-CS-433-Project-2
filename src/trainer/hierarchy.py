"""Compare binary, flat 3-class and two hierarchical classifiers on fixed batch-0 folds."""

import argparse
import gc
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, confusion_matrix
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    set_seed,
)
from src.utils.common import ROOT, load_classifier, model_input
from src.datasets.cv_combined import load_dataset, folds, TRAIN_SOURCES
from src.model.registry import INITS
from src.datasets.encoded import Enc
from src.trainer.weighted import WeightedTrainer
from src.metrics.classification import softmax, macro_f1

TASKS = {
    "hate": ([0, 1, 2], [0, 0, 1], ["not_hate", "hate"]),
    "flat": ([0, 1, 2], [0, 1, 2], ["normal", "offensive", "hate"]),
    "nonhate": ([0, 1], [0, 1], ["normal", "offensive"]),
    "nonnormal": ([0, 1, 2], [0, 1, 1], ["normal", "not_normal"]),
    "abuse": ([1, 2], [0, 1], ["offensive", "hate"]),
}


def train_task(tr, va, te, name, tok, hf_id, a, fold, out):
    """Fine-tune one classifier for one task of the hierarchy; return validation and test probabilities."""
    allowed, mapping, labels = TASKS[name]
    lookup = dict(zip(allowed, mapping))
    tr = tr[tr.y.isin(allowed)].copy()
    vs = va[va.y.isin(allowed)].copy()
    yt = tr.y.map(lookup).to_numpy(dtype=int)
    yv = vs.y.map(lookup).to_numpy(dtype=int)
    n = len(labels)
    if len(set(yt)) != n or len(set(yv)) != n:
        raise ValueError(f"Fold {fold}, {name}: missing class in train or validation; inspect class counts")

    def enc(d, y=None):
        t, c = model_input(d, a.context)
        return Enc(tok, t, c, y, a.max_len)

    dt, dv = enc(tr, yt), enc(vs, yv)
    counts = np.bincount(yt, minlength=n)
    cw = torch.tensor(len(yt) / (n * counts), dtype=torch.float)
    pv, pt = [], []
    for seed in a.seeds:
        set_seed(seed)
        model = load_classifier(
            hf_id,
            num_labels=n,
            ignore_mismatched_sizes=True,
            id2label=dict(enumerate(labels)),
            label2id={l: i for i, l in enumerate(labels)},
        )
        ck = out / "checkpoints" / f"{name}_{fold}_{seed}"
        args = TrainingArguments(
            output_dir=str(ck),
            learning_rate=a.lr,
            num_train_epochs=a.epochs,
            per_device_train_batch_size=a.batch,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=16 // a.batch,
            warmup_steps=int(0.1 * a.epochs * (-(-len(dt) // a.batch))),
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            report_to=[],
            seed=seed,
            fp16=torch.cuda.is_available(),
            disable_tqdm=True,
        )
        trainer = WeightedTrainer(
            model=model,
            args=args,
            train_dataset=dt,
            eval_dataset=dv,
            processing_class=tok,
            compute_metrics=macro_f1,
            class_weights=cw,
            data_collator=DataCollatorWithPadding(tok),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )
        print(
            f"Fold {fold} | {name} | seed {seed} | train {counts.tolist()} | val {np.bincount(yv,minlength=n).tolist()}",
            flush=True,
        )
        model_device = next(trainer.model.parameters()).device
        print(f"Training device: {trainer.args.device} | Model device: {model_device}", flush=True)
        if hasattr(torch, "xpu") and torch.xpu.is_available() and not torch.cuda.is_available():
            if trainer.args.device.type != "xpu" or model_device.type != "xpu":
                raise RuntimeError("Intel XPU is available but Trainer/model is not using it.")
        trainer.train()
        pv.append(softmax(trainer.predict(enc(va)).predictions))
        pt.append(softmax(trainer.predict(enc(te)).predictions))
        del trainer, model
        shutil.rmtree(ck, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
    return np.mean(pv, axis=0), np.mean(pt, axis=0)


def decisions(p):
    """Turn the stage probabilities into final normal/offensive/hate decisions for each strategy."""
    h = p["hate"][:, 1]
    o = p["nonhate"][:, 1]
    a = p["nonnormal"][:, 1]
    b = p["abuse"][:, 1]
    hp = np.column_stack([(1 - h) * (1 - o), (1 - h) * o, h])
    np_ = np.column_stack([1 - a, a * (1 - b), a * b])
    return {
        "binary": ((h >= 0.5).astype(int), h),
        "flat": (p["flat"].argmax(1), p["flat"]),
        "hate_first": (np.where(h >= 0.5, 2, (o >= 0.5).astype(int)), hp),
        "normal_first": (np.where(a < 0.5, 0, 1 + (b >= 0.5).astype(int)), np_),
    }


def metrics(d):
    """Hate, offensive and macro metrics of one strategy's predictions."""
    binary = d.method.iloc[0] == "binary"
    y = d.y.to_numpy()
    pred = d.pred.to_numpy()
    yh = y == 2
    ph = pred == (1 if binary else 2)
    r = {
        "n": len(d),
        "hate_f1": f1_score(yh, ph, zero_division=0),
        "hate_precision": precision_score(yh, ph, zero_division=0),
        "hate_recall": recall_score(yh, ph, zero_division=0),
        "false_alarm_rate": ph[~yh].mean() if (~yh).any() else np.nan,
        "miss_rate": (~ph[yh]).mean() if yh.any() else np.nan,
        "average_precision": average_precision_score(yh, d.p_hate) if yh.any() else np.nan,
        "binary_macro_f1": f1_score(yh, ph, labels=[False, True], average="macro", zero_division=0),
    }
    if not binary:
        r["macro_f1_3class"] = f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)
        for i, label in enumerate(["normal", "offensive", "hate"]):
            r[label + "_f1"] = f1_score(y == i, pred == i, zero_division=0)
        for i, label in enumerate(["normal", "offensive"]):
            r["false_alarm_" + label] = ph[y == i].mean() if (y == i).any() else np.nan
    else:
        for i, label in enumerate(["normal", "offensive"]):
            r["false_alarm_" + label] = ph[y == i].mean() if (y == i).any() else np.nan
    return r


def main(a):
    """Train every hierarchy stage on every fold and write results/hierarchy/<tag>/."""
    ds = load_dataset()
    if "batch" in ds:
        ds = ds[ds.dataset_origin.ne("phoenix") | ds.batch.eq(0)].copy()
    # All four methods see identical three-class-eligible samples and splits.
    splits = list(folds(ds, "3class", a.train_source))
    for f, tr, va, te in splits:
        print(
            f"Fold {f}: train={tr.y.value_counts().sort_index().to_dict()} val={va.y.value_counts().sort_index().to_dict()} test={te.y.value_counts().sort_index().to_dict()}"
        )
        for name, (allowed, mapping, labels) in TASKS.items():
            for part in (tr, va, te):
                if not set(allowed) <= set(part.y):
                    raise ValueError(f"Fold {f}: missing class for {name}; cannot compare fairly")
    if a.check_only:
        return
    hf = INITS.get(a.init, a.init)
    tok = AutoTokenizer.from_pretrained(hf)
    tag = (
        f'{a.init.replace("/","_")}_{a.train_source}_{"ctx" if a.context else "text"}_{a.tag}_seeds'
        + "-".join(map(str, a.seeds))
    )
    out = ROOT / "results" / "hierarchy" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    rows = []
    split_rows = []
    for f, tr, va, te in splits:
        if a.folds is not None and f not in a.folds:
            continue
        for part, df in [("train", tr), ("val", va), ("test", te)]:
            split_rows.append(df[["sample_id", "y"]].assign(fold=f, split=part))
        p = {name: train_task(tr, va, te, name, tok, hf, a, f, out)[1] for name in TASKS}
        for method, (pred, prob) in decisions(p).items():
            d = te[["sample_id", "y", "platform", "text_type", "searched_group", "group"]].copy()
            d = d.assign(fold=f, method=method, pred=pred, p_hate=prob if method == "binary" else prob[:, 2])
            if method != "binary":
                d = d.assign(p_normal=prob[:, 0], p_offensive=prob[:, 1])
            rows.append(d)
        allp = pd.concat(rows, ignore_index=True)
        allp.to_csv(out / "predictions.csv", index=False)
        pd.concat(split_rows).to_csv(out / "splits.csv", index=False)
        summary = []
        per = []
        for method, d in allp.groupby("method"):
            summary.append({"method": method, **metrics(d)})
            for fold, dd in d.groupby("fold"):
                per.append({"method": method, "fold": fold, **metrics(dd)})
            y = (d.y == 2).astype(int) if method == "binary" else d.y
            labels = [0, 1] if method == "binary" else [0, 1, 2]
            pd.DataFrame(confusion_matrix(y, d.pred, labels=labels), index=labels, columns=labels).to_csv(
                out / f"confusion_{method}.csv"
            )
        summary = pd.DataFrame(summary).set_index("method")
        per = pd.DataFrame(per)
        per.to_csv(out / "per_fold.csv", index=False)
        stats = per.drop(columns="fold").groupby("method").agg(["mean", "std"])
        stats.columns = ["_".join(c) for c in stats.columns]
        summary.join(stats).to_csv(out / "comparison.csv")
        print(summary.round(4).to_string(), flush=True)
    print("Results:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", default="marbert")
    ap.add_argument("--train-source", choices=TRAIN_SOURCES, default="combined")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--folds", type=int, nargs="+", choices=range(5))
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--context", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    main(ap.parse_args())
