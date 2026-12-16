"""Controlled follow-up experiments using the original final_v1 folds.

Run from the repository root. Never modifies final_v1; caches completed tasks.
A: Phoenix only, seed 1. B: combined, seeds 2 and 3.
C: hierarchy, combined, seed 1 (reuse final_v1 binary predictions).
"""

import argparse
import gc
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import f1_score
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    set_seed,
)
from src.utils.common import ROOT, load_classifier, model_input
from src.datasets.cv_combined import load_dataset, folds
from src.model.registry import INITS
from src.datasets.encoded import Enc
from src.trainer.weighted import WeightedTrainer
from src.metrics.classification import softmax, macro_f1
from src.trainer.threshold_optimization import evaluate, select_threshold

MODELS = ("marbert", "hayaa")
OBJECTIVES = ("fixed", "f1", "balanced", "cost_1.25", "cost_1.5", "cost_2")
TASKS = {
    "hate": ({0: 0, 1: 0, 2: 1}, 2),
    "flat": ({0: 0, 1: 1, 2: 2}, 3),
    "nonhate": ({0: 0, 1: 1}, 2),
    "nonnormal": ({0: 0, 1: 1, 2: 1}, 2),
    "abuse": ({1: 0, 2: 1}, 2),
}


def write_csv(df, path):
    """Write a CSV atomically (temporary file, then rename)."""
    temp = path.with_suffix(".tmp")
    df.to_csv(temp, index=False)
    temp.replace(path)


def ids(df):
    """(sample_id, label) pairs, used to check that cached rows match a split."""
    return list(zip(df.sample_id.astype(str), df.y.astype(int)))


def fixed_folds(ref):
    """Rebuild the final_v1 folds and check them against the reference run's splits.csv."""
    ds = load_dataset()
    if "batch" in ds:
        ds = ds[ds.dataset_origin.ne("phoenix") | ds.batch.eq(0)].copy()
    split = pd.read_csv(ref / "splits.csv", dtype={"sample_id": str})
    # Validate the original splitter rather than reconstructing potentially
    # resampled training sets from unique IDs.
    result = {}
    for f, tr, va, te in folds(ds, "3class", "combined"):
        for name, d in (("train", tr), ("val", va), ("test", te)):
            expected = split[(split.fold == f) & (split.split == name)]
            if ids(expected) != ids(d):
                raise RuntimeError(
                    f"Reference split mismatch: fold {f}, {name}. Stop; do not change the data."
                )
        if set(tr.sample_id) & (set(va.sample_id) | set(te.sample_id)) or set(va.sample_id) & set(
            te.sample_id
        ):
            raise RuntimeError("Split overlap")
        if not va.dataset_origin.eq("phoenix").all() or not te.dataset_origin.eq("phoenix").all():
            raise RuntimeError("Validation/test must be Phoenix only")
        result[f] = (tr, va, te)
    if set(result) != set(range(5)):
        raise RuntimeError("Five original folds required")
    return result


def train_task(tr, va, te, model_name, task, seed, a, work):
    """Fine-tune one model for one task (binary or hierarchy stage); return validation and test probabilities."""
    mapping, k = TASKS[task]
    tr = tr[tr.y.isin(mapping)].copy()
    vtrain = va[va.y.isin(mapping)].copy()
    tok = AutoTokenizer.from_pretrained(INITS[model_name], local_files_only=True)

    def encode(d, prediction=False):
        t, c = model_input(d, False)
        y = d.y.map(mapping).fillna(0).astype(int).to_numpy()
        return Enc(tok, t, c, y, a.max_len)

    dt, dv = encode(tr), encode(vtrain)
    y = tr.y.map(mapping).astype(int).to_numpy()
    counts = np.bincount(y, minlength=k)
    if not counts.all() or vtrain.y.map(mapping).nunique() != k:
        raise RuntimeError(f"Missing train or validation class: {task}")
    weights = torch.tensor(len(y) / (k * counts), dtype=torch.float)
    set_seed(seed)
    labels = {0: "not_hate", 1: "hate"} if task == "hate" else {i: str(i) for i in range(k)}
    model = load_classifier(
        INITS[model_name],
        num_labels=k,
        ignore_mismatched_sizes=True,
        id2label=labels,
        label2id={v: i for i, v in labels.items()},
    )
    # Only temporary checkpoints; probabilities persist after each model.
    with tempfile.TemporaryDirectory(prefix="hwml_", dir=str(work)) as ck:
        args = TrainingArguments(
            output_dir=ck,
            learning_rate=a.lr,
            num_train_epochs=a.epochs,
            per_device_train_batch_size=a.batch,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=16 // a.batch,
            warmup_ratio=0.1,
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
            disable_tqdm=False,
        )
        trainer = WeightedTrainer(
            model=model,
            args=args,
            train_dataset=dt,
            eval_dataset=dv,
            processing_class=tok,
            compute_metrics=macro_f1,
            class_weights=weights,
            data_collator=DataCollatorWithPadding(tok),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )
        device = trainer.args.device.type
        print(f"{model_name} {task} seed {seed} | train {counts.tolist()} | {device}", flush=True)
        if a.require_xpu and (device != "xpu" or next(model.parameters()).device.type != "xpu"):
            raise RuntimeError("XPU required but unavailable")
        trainer.train()
        # For conditional tasks, predict on ALL held-out examples.
        # Dummy labels for out-of-task rows are ignored in final metrics.
        pv = softmax(trainer.predict(encode(va)).predictions)
        pt = softmax(trainer.predict(encode(te)).predictions)
        del trainer, model
        gc.collect()
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
    return pv, pt


def read_probs(path, va, te, k):
    """Load cached class probabilities and check they belong to the same validation/test rows."""
    d = pd.read_csv(path, dtype={"sample_id": str})
    result = []
    cols = [f"p{i}" for i in range(k)]
    for name, df in (("val", va), ("test", te)):
        q = d[d.split == name]
        if ids(q) != ids(df):
            raise RuntimeError(f"Cached split mismatch: {path}")
        p = q[cols].to_numpy()
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
            raise RuntimeError(f"Invalid probabilities: {path}")
        result.append(p)
    return tuple(result)


def original_binary(ref, raw, m, f, va, te):
    """Reuse the binary hate probabilities of the reference run for one model and fold."""
    d = raw[(raw.model == m) & (raw.fold == f)]
    result = []
    for name, df in (("val", va), ("test", te)):
        q = d[d.split == name]
        if ids(q) != ids(df):
            raise RuntimeError("Original binary predictions do not match the frozen folds")
        p = q.p_hate.to_numpy()
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise RuntimeError("Invalid reference probabilities")
        result.append(np.column_stack([1 - p, p]))
    return tuple(result)


def cached_task(out, tr, va, te, m, task, seed, f, a):
    """Return cached probabilities for a task, or train it and cache them."""
    path = out / f"raw_{m}_{task}_fold{f}.csv"
    k = TASKS[task][1]
    if path.exists():
        print("Reusing", path.name, flush=True)
        return read_probs(path, va, te, k)
    pv, pt = train_task(tr, va, te, m, task, seed, a, out)
    frames = []
    for name, df, p in (("val", va, pv), ("test", te, pt)):
        d = df[["sample_id", "y"]].copy().assign(split=name)
        for i in range(k):
            d[f"p{i}"] = p[:, i]
        frames.append(d)
    write_csv(pd.concat(frames), path)
    return pv, pt


def summarize(rows, keys, path):
    """Average per-fold metrics (mean and std) over folds and write them to path."""
    d = pd.DataFrame(rows)
    metrics = [c for c in d.select_dtypes("number") if c not in keys + ["fold", "seed"]]
    s = d.groupby(keys)[metrics].agg(["mean", "std"])
    s.columns = ["_".join(c) for c in s.columns]
    s.reset_index().to_csv(path, index=False)


def binary_run(source, seed, a, ref, raw, partitions, base):
    """Stages A and B: binary classifiers trained on one data source with one seed."""
    out = base / source / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    preds = []
    for f in a.folds:
        tr, va, te = partitions[f]
        if source == "phoenix":
            tr = tr[tr.dataset_origin.eq("phoenix")].copy()
        probabilities = {}
        for m in MODELS:
            if source == "combined" and seed == 1:
                p = original_binary(ref, raw, m, f, va, te)
            else:
                p = cached_task(out, tr, va, te, m, "hate", seed, f, a)
            probabilities[m] = tuple(x[:, 1] for x in p)
        probabilities["ensemble"] = tuple(
            (x + y) / 2 for x, y in zip(probabilities["marbert"], probabilities["hayaa"])
        )
        for m, (pv, pt) in probabilities.items():
            for obj in OBJECTIVES:
                t = 0.5 if obj == "fixed" else select_threshold(va.y.to_numpy() == 2, pv, obj)
                rows.append(
                    dict(
                        training_source=source,
                        seed=seed,
                        fold=f,
                        model=m,
                        objective=obj,
                        threshold=t,
                        **evaluate(te.y.to_numpy() == 2, pt, t),
                    )
                )
                preds.append(
                    te[["sample_id", "y"]].assign(
                        training_source=source,
                        seed=seed,
                        fold=f,
                        model=m,
                        objective=obj,
                        threshold=t,
                        p_hate=pt,
                        pred=(pt >= t).astype(int),
                    )
                )
        write_csv(pd.DataFrame(rows), out / "per_fold.csv")
        write_csv(pd.concat(preds), out / "predictions.csv")
        summarize(rows, ["training_source", "seed", "model", "objective"], out / "comparison.csv")
    return pd.DataFrame(rows)


def hierarchy_run(a, ref, raw, partitions, base):
    """Stage C: flat 3-class, hate-first and normal-first classifiers (seed 1)."""
    out = base / "hierarchy_seed1"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    preds = []
    for f in a.folds:
        tr, va, te = partitions[f]
        p = {}
        for m in MODELS:
            p[m] = {"hate": original_binary(ref, raw, m, f, va, te)[1]}
            for task in ("flat", "nonhate", "nonnormal", "abuse"):
                p[m][task] = cached_task(out, tr, va, te, m, task, 1, f, a)[1]
        y = te.y.to_numpy()
        for m in MODELS:
            z = p[m]
            hate = z["hate"][:, 1] >= 0.5
            flat = z["flat"].argmax(1)
            normal_first = np.where(z["nonnormal"][:, 1] >= 0.5, 1 + z["abuse"].argmax(1), 0)
            other = next(x for x in MODELS if x != m)
            strategies = {
                "binary": (2 * hate, z["hate"][:, 1]),
                "flat": (flat, z["flat"][:, 2]),
                "hate_first": (np.where(hate, 2, z["nonhate"].argmax(1)), z["hate"][:, 1]),
                "normal_first": (normal_first, z["nonnormal"][:, 1] * z["abuse"][:, 1]),
                "hate_first_hybrid_"
                + other: (np.where(hate, 2, p[other]["nonhate"].argmax(1)), z["hate"][:, 1]),
            }
            for method, (pred, score) in strategies.items():
                # Evaluate the actual hard decision, not thresholded path products.
                met = evaluate(y == 2, (pred == 2).astype(float), 0.5)
                from sklearn.metrics import average_precision_score

                met["average_precision"] = average_precision_score(y == 2, score)
                met["macro_f1_3class"] = (
                    np.nan
                    if method == "binary"
                    else f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)
                )
                met["offensive_f1"] = (
                    np.nan if method == "binary" else f1_score(y == 1, pred == 1, zero_division=0)
                )
                rows.append(dict(model=m, method=method, fold=f, seed=1, **met))
                preds.append(
                    te[["sample_id", "y"]].assign(
                        model=m, method=method, fold=f, seed=1, p_hate=score, pred=pred
                    )
                )
        write_csv(pd.DataFrame(rows), out / "per_fold.csv")
        write_csv(pd.concat(preds), out / "predictions.csv")
        summarize(rows, ["model", "method"], out / "comparison.csv")


def main():
    """Parse the arguments and run the requested stages."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["A", "B", "C", "all"], default="all")
    ap.add_argument("--reference", default="final_v1")
    ap.add_argument("--tag", default="controlled_v2")
    ap.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    ap.add_argument("--require-xpu", action="store_true")
    a = ap.parse_args()
    if set(a.folds) != set(range(5)) and a.tag == "controlled_v2":
        raise RuntimeError("Use a separate tag for pilot runs with partial folds")
    if len(a.folds) != len(set(a.folds)):
        raise RuntimeError("Duplicate folds")
    ref = ROOT / "results" / "thresholds" / a.reference
    cfg = json.loads((ref / "config.json").read_text())
    if (
        cfg["seed"] != 1
        or cfg["train_source"] != "combined"
        or cfg["context"]
        or cfg["warmup_ratio"] != 0.1
        or cfg["effective_batch"] != 16
    ):
        raise RuntimeError("Unexpected reference config")
    if cfg["transformers_version"] != transformers.__version__ or cfg["torch_version"] != torch.__version__:
        raise RuntimeError("Use the exact same environment as final_v1")
    if cfg.get("require_xpu") and not a.require_xpu:
        raise RuntimeError("Reference required XPU; pass --require-xpu")
    if a.require_xpu and not torch.xpu.is_available():
        raise RuntimeError("XPU unavailable")
    for key in ("batch", "epochs", "lr", "max_len"):
        setattr(a, key, cfg[key])
    base = ROOT / "results" / "controlled" / a.tag
    base.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ref / "validation_and_test_probabilities.csv", dtype={"sample_id": str})
    partitions = fixed_folds(ref)
    signature = dict(
        reference=a.reference,
        reference_config=cfg,
        split_sha256=hashlib.sha256((ref / "splits.csv").read_bytes()).hexdigest(),
        raw_sha256=hashlib.sha256((ref / "validation_and_test_probabilities.csv").read_bytes()).hexdigest(),
        require_xpu=a.require_xpu,
    )
    config = base / "config.json"
    if config.exists() and json.loads(config.read_text()) != signature:
        raise RuntimeError("Configuration mismatch; use a new tag")
    config.write_text(json.dumps(signature, indent=2))
    # Recompute reference metrics for identical report schema.
    binary_run("combined", 1, a, ref, raw, partitions, base)
    if a.stage in ("A", "all"):
        binary_run("phoenix", 1, a, ref, raw, partitions, base)
    if a.stage in ("B", "all"):
        for seed in (2, 3):
            binary_run("combined", seed, a, ref, raw, partitions, base)
    if a.stage in ("C", "all"):
        hierarchy_run(a, ref, raw, partitions, base)
    # Aggregate seed means separately from per-fold variability.
    frames = []
    for source in ("phoenix", "combined"):
        for path in sorted((base / source).glob("seed*/per_fold.csv")):
            d = pd.read_csv(path)
            if set(d.fold) == set(range(5)):
                frames.append(d)
    if frames:
        d = pd.concat(frames, ignore_index=True)
        write_csv(d, base / "binary_per_fold.csv")
        seed_means = (
            d.groupby(["training_source", "seed", "model", "objective"], as_index=False)
            .mean(numeric_only=True)
            .drop(columns="fold")
        )
        write_csv(seed_means, base / "binary_per_seed.csv")
        summarize(
            seed_means.to_dict("records"),
            ["training_source", "model", "objective"],
            base / "binary_across_seeds.csv",
        )
        comparison = d[d.seed.eq(1) & d.objective.eq("fixed")]
        summarize(
            comparison.to_dict("records"), ["training_source", "model"], base / "data_selection_seed1.csv"
        )
    print("Results:", base, flush=True)


if __name__ == "__main__":
    main()
