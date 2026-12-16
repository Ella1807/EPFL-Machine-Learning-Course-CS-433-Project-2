"""Grouped cross-validation of the binary classifiers, with threshold selection on validation only.

    python train.py -cn evaluation trainer.seed=1 trainer.max_batch=0 trainer.tag=<new_tag>
    python -m src.trainer.threshold_optimization --seed 1 --max-batch 0 --tag <new_tag>

For each fold, MARBERTv2 and HAYAA-init are fine-tuned once; their average is the ensemble. The
fixed threshold 0.5 is compared with thresholds chosen on the fold's validation set by five
objectives, and every choice is evaluated once on the held-out test fold.

Writes results/thresholds/<tag>/: config.json, per-fold and averaged metrics, test predictions,
validation and test probabilities and the split of every message. Finished folds are cached in
raw_<model>_fold<k>.csv, so an interrupted run resumes where it stopped.
"""
import argparse
import gc
import json
import math
import shutil

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from transformers import AutoTokenizer, DataCollatorWithPadding, EarlyStoppingCallback, TrainingArguments, set_seed

from src.datasets.cv_combined import folds, load_dataset
from src.datasets.encoded import Enc
from src.metrics.classification import macro_f1, softmax
from src.model.registry import INITS
from src.trainer.weighted import WeightedTrainer
from src.utils.common import ROOT, load_classifier, model_input

MODELS = ("marbert", "hayaa")
OBJECTIVES = ("fixed", "f1", "balanced", "cost_1.25", "cost_1.5", "cost_2")
EFFECTIVE_BATCH = 16
HATE = 2  # hate label in the 3-class scheme used by the folds


# ---------------------------------------------------------------- training

def is_hate(df):
    """Binary target: 1 for hate, 0 for offensive or normal."""
    return (df.y.to_numpy() == HATE).astype(int)


def class_weights(y):
    """Weights n / (2 n_c), so that both classes carry the same total weight in the loss."""
    counts = np.bincount(y, minlength=2)
    if not counts.all():
        raise ValueError("Missing training class")
    return torch.tensor(len(y) / (2 * counts), dtype=torch.float)


def training_arguments(args, n_train, output_dir):
    """Hugging Face TrainingArguments: AdamW, 10% warm-up, early stopping on validation macro-F1."""
    accumulation = EFFECTIVE_BATCH // args.batch
    steps_per_epoch = max(math.ceil(n_train / args.batch) // accumulation, 1)
    return TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=accumulation,
        # equals warmup_ratio=0.1 as computed by transformers 4.57 (later versions dropped warmup_ratio)
        warmup_steps=math.ceil(0.1 * args.epochs * steps_per_epoch),
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to=[],
        seed=args.seed,
        fp16=torch.cuda.is_available(),
        disable_tqdm=False,
    )


def free_memory():
    """Release the GPU/XPU memory held by the last model."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()


def train(train_df, val_df, test_df, model_name, fold, args, out):
    """Fine-tune one model on one fold; return P(hate) on the validation and test messages."""
    tokenizer = AutoTokenizer.from_pretrained(INITS[model_name])

    def encode(df):
        texts, context = model_input(df, False)
        return Enc(tokenizer, texts, context, is_hate(df), args.max_len)

    train_set, val_set, test_set = map(encode, (train_df, val_df, test_df))
    set_seed(args.seed)
    model = load_classifier(INITS[model_name], num_labels=2, ignore_mismatched_sizes=True,
                            id2label={0: "not_hate", 1: "hate"}, label2id={"not_hate": 0, "hate": 1})
    checkpoints = out / "checkpoints" / f"{model_name}_{fold}"
    trainer = WeightedTrainer(
        model=model,
        args=training_arguments(args, len(train_set), checkpoints),
        train_dataset=train_set,
        eval_dataset=val_set,
        processing_class=tokenizer,
        compute_metrics=macro_f1,
        class_weights=class_weights(is_hate(train_df)),
        data_collator=DataCollatorWithPadding(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    device = next(model.parameters()).device
    print(f"{model_name} fold {fold} | Trainer: {trainer.args.device} | Model: {device}", flush=True)
    if args.require_xpu and (trainer.args.device.type != "xpu" or device.type != "xpu"):
        raise RuntimeError("Requested XPU but training is not on XPU")
    trainer.train()
    p_val = softmax(trainer.predict(val_set).predictions)[:, 1]
    p_test = softmax(trainer.predict(test_set).predictions)[:, 1]
    del trainer, model
    shutil.rmtree(checkpoints, ignore_errors=True)  # only probabilities are kept; checkpoints take 1-2 GB
    free_memory()
    return p_val, p_test


def load_or_train(train_df, val_df, test_df, model_name, fold, args, out):
    """Reuse the cached probabilities of a finished fold, or train and cache them."""
    cache = out / f"raw_{model_name}_fold{fold}.csv"
    if cache.exists():
        saved = pd.read_csv(cache, dtype={"sample_id": str})
        probabilities = []
        for split, df in (("val", val_df), ("test", test_df)):
            rows = saved[saved.split == split]
            if list(rows.sample_id) != list(df.sample_id.astype(str)) or list(rows.y) != list(df.y):
                raise ValueError("Cached split mismatch")
            probabilities.append(rows.p_hate.to_numpy())
        return saved, tuple(probabilities)
    p_val, p_test = train(train_df, val_df, test_df, model_name, fold, args, out)
    saved = pd.concat([val_df[["sample_id", "y"]].assign(split="val", p_hate=p_val),
                       test_df[["sample_id", "y"]].assign(split="test", p_hate=p_test)])
    saved = saved.assign(fold=fold, model=model_name)
    tmp = cache.with_suffix(".tmp")
    saved.to_csv(tmp, index=False)
    tmp.replace(cache)  # write then rename, so an interrupted run never leaves a half-written cache
    return saved, (p_val, p_test)


# ---------------------------------------------------------------- thresholds and metrics

def rates(y, p, threshold):
    """False-alarm rate and miss rate of the predictions p >= threshold."""
    predicted = p >= threshold
    if not y.any() or y.all():
        raise ValueError("Both classes required")
    return float(predicted[~y].mean()), float((~predicted[y]).mean())


def objective_loss(y, p, threshold, objective):
    """Loss to minimise for one threshold-selection objective (lower is better)."""
    false_alarm, miss = rates(y, p, threshold)
    if objective == "f1":
        return -f1_score(y, p >= threshold, zero_division=0)
    if objective == "balanced":
        return (false_alarm + miss) / 2
    costs = {"cost_1.25": 1.25, "cost_1.5": 1.5, "cost_2": 2.0}
    if objective in costs:
        cost = costs[objective]
        return (cost * false_alarm + miss) / (cost + 1)
    raise ValueError(objective)


def select_threshold(y, p, objective):
    """Best threshold on a fixed grid of 101 values; ties go to the threshold closest to 0.5."""
    grid = np.linspace(0, 1, 101)
    return float(min(grid, key=lambda t: (round(objective_loss(y, p, t, objective), 12),
                                          round(abs(t - 0.5), 12), -t)))


def evaluate(y, p, threshold):
    """Hate-class metrics of the predictions p >= threshold against the boolean labels y."""
    predicted = p >= threshold
    false_alarm, miss = rates(y, p, threshold)
    return dict(
        hate_f1=f1_score(y, predicted, zero_division=0),
        hate_precision=precision_score(y, predicted, zero_division=0),
        hate_recall=recall_score(y, predicted, zero_division=0),
        binary_macro_f1=f1_score(y, predicted, average="macro", zero_division=0),
        false_alarm_rate=false_alarm,
        miss_rate=miss,
        average_precision=average_precision_score(y, p),
        fp=int((~y & predicted).sum()),
        fn=int((y & ~predicted).sum()),
    )


def score_fold(fold, val_df, test_df, probabilities):
    """Apply every threshold objective to every model of one fold; return metrics and predictions."""
    y_val = val_df.y.to_numpy() == HATE
    y_test = test_df.y.to_numpy() == HATE
    summaries, predictions = [], []
    for name, (p_val, p_test) in probabilities.items():
        for objective in OBJECTIVES:
            threshold = 0.5 if objective == "fixed" else select_threshold(y_val, p_val, objective)
            summaries.append(dict(model=name, objective=objective, fold=fold, threshold=threshold,
                                  **evaluate(y_test, p_test, threshold)))
            predictions.append(test_df[["sample_id", "y"]].assign(
                fold=fold, model=name, objective=objective, threshold=threshold,
                p_hate=p_test, pred=(p_test >= threshold).astype(int)))
    return summaries, predictions


# ---------------------------------------------------------------- run

def write_config(args, out):
    """Save the run configuration; refuse to mix two configurations under the same tag."""
    config = {k: v for k, v in vars(args).items() if not (k == "max_batch" and v is None)}
    config.update(torch_version=torch.__version__, transformers_version=transformers.__version__,
                  train_source="combined", effective_batch=EFFECTIVE_BATCH, warmup_ratio=0.1, context=False)
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Different configuration already exists; choose a new tag.")
    path.write_text(json.dumps(config, indent=2))


def save_outputs(out, summaries, predictions, raw, splits):
    """Write the per-fold and averaged metrics, predictions, probabilities and splits so far."""
    per_fold = pd.DataFrame(summaries)
    stats = per_fold.drop(columns="fold").groupby(["model", "objective"]).agg(["mean", "std"])
    stats.columns = ["_".join(c) for c in stats.columns]
    per_fold.to_csv(out / "per_fold.csv", index=False)
    stats.to_csv(out / "comparison.csv")
    pd.concat(predictions).to_csv(out / "predictions.csv", index=False)
    pd.concat(raw).to_csv(out / "validation_and_test_probabilities.csv", index=False)
    pd.concat(splits).to_csv(out / "splits.csv", index=False)
    return stats


def run(args):
    """Cross-validate both models over the requested folds and write results/thresholds/<tag>/."""
    out = ROOT / "results" / "thresholds" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    write_config(args, out)
    dataset = load_dataset()
    if args.max_batch is None and "batch" in dataset:  # final_v1: the original 400 messages only
        dataset = dataset[dataset.dataset_origin.ne("phoenix") | dataset.batch.eq(0)].copy()
    summaries, predictions, raw, splits = [], [], [], []
    for fold, train_df, val_df, test_df in folds(dataset, "3class", "combined", max_batch=args.max_batch):
        if fold not in args.folds:
            continue
        for split, df in (("train", train_df), ("val", val_df), ("test", test_df)):
            splits.append(df[["sample_id", "y"]].assign(fold=fold, split=split))
        probabilities = {}
        for model_name in MODELS:
            saved, probabilities[model_name] = load_or_train(train_df, val_df, test_df, model_name, fold, args, out)
            raw.append(saved)
        probabilities["ensemble"] = tuple((m + h) / 2 for m, h in zip(probabilities["marbert"], probabilities["hayaa"]))
        fold_summaries, fold_predictions = score_fold(fold, val_df, test_df, probabilities)
        summaries += fold_summaries
        predictions += fold_predictions
        stats = save_outputs(out, summaries, predictions, raw, splits)
        print(stats[["hate_f1_mean", "false_alarm_rate_mean", "miss_rate_mean", "threshold_mean"]].round(4),
              flush=True)
    print("Results:", out)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16], default=4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--tag", default="final_v1")
    ap.add_argument("--require-xpu", action="store_true")
    ap.add_argument("--max-batch", type=int,
                    help="use active-learning batches <= k (test = original 400 + all random AL rows). "
                         "Omit to reproduce final_v1 (original 400 only)")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse_args())
