"""Fine-tune on the combined pipeline, with Phoenix-only validation and test.
Original Ella training settings retained; validation and test probabilities saved separately.
"""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import (AutoTokenizer, EarlyStoppingCallback, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

from .cv_combined import TRAIN_SOURCES, folds, load_dataset
from .common import ROOT, SCHEMES, load_classifier, model_input

RESULTS = ROOT / "results" / "combined"
PREDS = ROOT / "preds" / "combined"

INITS = {
    "marbert": "UBC-NLP/MARBERTv2",
    "hayaa": "youssefreda9/HAYAA",
    "levantine": "amitca71/marbertv2-levantine-incitement-detector",
}


class Enc(torch.utils.data.Dataset):
    def __init__(self, tok, texts, ctx, labels, max_len):
        if ctx is not None:  # cap context (~2.4 chars/token) so the message keeps most of the token budget
            cap = int(max_len * 2.4)  # 128 tokens -> ~300 chars, 256 -> ~600
            ctx = [c[:cap] for c in ctx]
        args = (texts, ctx) if ctx is not None else (texts,)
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


def frame(df, probabilities, fold, threshold):
    pred = ((probabilities[:, 1] >= threshold).astype(int)
            if threshold is not None else probabilities.argmax(1))
    result = pd.DataFrame({"sample_id": df.sample_id.values, "fold": fold,
                           "y": df.y.values, "pred": pred,
                           "prob": probabilities[:, -1], "threshold": threshold})
    for i in range(probabilities.shape[1]):
        result[f"p_{i}"] = probabilities[:, i]
    return result


def main(a):
    ds = load_dataset()
    n_labels = len(SCHEMES[a.scheme])
    hf_id = INITS.get(a.init, a.init)
    tok = AutoTokenizer.from_pretrained(hf_id)
    tag = f"{a.init.replace('/', '_')}_{a.tag}_{a.scheme}{'_ctx' if a.context else ''}_{a.train_source}"
    if a.max_batch is not None:
        tag += f"_upto{a.max_batch}"
    if a.folds is not None:
        tag += "_folds" + "-".join(map(str, a.folds))
    tag += "_seeds" + "-".join(map(str, a.seeds))
    PREDS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        print("WARNING: CUDA unavailable; training on CPU will be slow.")

    def enc(df, y):
        t, c = model_input(df, a.context)
        return Enc(tok, t, c, y, a.max_len)

    per_seed = {s: [] for s in a.seeds}   # seed -> list of per-fold prediction frames
    per_fold_probs, log = [], []
    validation_mean = []
    validation_seed = {s: [] for s in a.seeds}
    for fold, tr, va, te in folds(ds, a.scheme, a.train_source, max_batch=a.max_batch):
        if a.folds is not None and fold not in a.folds:
            continue
        y_tr, y_va = tr.y.values, va.y.values
        print(f"\n=== fold {fold} | {hf_id} | scheme={a.scheme} train_source={a.train_source} context={a.context}"
              f" | train {len(tr)} {np.bincount(y_tr, minlength=n_labels)} | val {len(va)} "
              f"{np.bincount(y_va, minlength=n_labels)} | test {len(te)}")
        counts = np.bincount(y_tr, minlength=n_labels).astype(float)
        cw = torch.tensor(len(y_tr) / (n_labels * np.maximum(counts, 1)), dtype=torch.float)
        d_tr, d_va, d_te = enc(tr, y_tr), enc(va, y_va), enc(te, None)

        fold_probs = []
        fold_val_probs = []
        for seed in a.seeds:
            set_seed(seed)
            model = load_classifier(
                hf_id, num_labels=n_labels, ignore_mismatched_sizes=True,
                id2label=dict(enumerate(SCHEMES[a.scheme])), label2id={l: i for i, l in enumerate(SCHEMES[a.scheme])})
            out_dir = ROOT / "checkpoints" / "combined" / f"{tag}_f{fold}_s{seed}"
            args = TrainingArguments(
                output_dir=str(out_dir), learning_rate=a.lr, num_train_epochs=a.epochs,
                per_device_train_batch_size=a.batch, per_device_eval_batch_size=64,
                warmup_steps=int(0.1 * a.epochs * -(-len(d_tr) // a.batch)),  # 10% warmup
                weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
                load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
                logging_steps=50, report_to=[], seed=seed, fp16=torch.cuda.is_available(),
                disable_tqdm=True,
            )
            trainer = WeightedTrainer(
                model=model, args=args, train_dataset=d_tr, eval_dataset=d_va, processing_class=tok,
                compute_metrics=macro_f1, class_weights=cw, data_collator=DataCollatorWithPadding(tok),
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
            log.append({"fold": fold, "seed": seed, "val_macro_f1": round(val_f1, 4), "threshold": thr,
                        "epochs_run": round(trainer.state.epoch, 1)})
            print(f"fold {fold} seed {seed}: val macro-F1 {val_f1:.3f}, threshold {thr}, "
                  f"epochs {trainer.state.epoch:.0f}")
            per_seed[seed].append(frame(te, p_te, fold, thr))
            validation_seed[seed].append(frame(va, p_va, fold, thr))
            fold_val_probs.append(p_va)
            fold_probs.append((p_te, thr))
            if a.save_model:
                trainer.save_model(str(ROOT / "models" / "combined" / f"{tag}_f{fold}_s{seed}"))
            shutil.rmtree(out_dir, ignore_errors=True)
            del model, trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Tune the threshold on averaged validation probabilities, never on test.
        p_mean = np.mean([p for p, _ in fold_probs], axis=0)
        v_mean = np.mean(fold_val_probs, axis=0)
        thr = (best_threshold(y_va, v_mean[:, 1]) if a.tune_threshold else 0.5) if a.scheme == "binary" else None
        per_fold_probs.append(frame(te, p_mean, fold, thr))
        validation_mean.append(frame(va, v_mean, fold, thr))
        # Save after each completed fold, including partial runs.
        for seed in a.seeds:
            pd.concat(per_seed[seed], ignore_index=True).to_csv(PREDS / f"{tag}_s{seed}_test.csv", index=False)
            pd.concat(validation_seed[seed], ignore_index=True).to_csv(PREDS / f"{tag}_s{seed}_val.csv", index=False)
        test = pd.concat(per_fold_probs, ignore_index=True)
        val = pd.concat(validation_mean, ignore_index=True)
        test.to_csv(PREDS / f"{tag}_mean_test.csv", index=False)
        val.to_csv(PREDS / f"{tag}_mean_val.csv", index=False)
        from sklearn.metrics import precision_score, recall_score, average_precision_score
        hate = n_labels - 1
        y = (test.y == hate).astype(int)
        pred = (test.pred == hate).astype(int)
        metrics = {"n_test": len(test), "completed_folds": sorted(test.fold.unique().tolist()),
                   "hate_f1": f1_score(y, pred, zero_division=0),
                   "precision": precision_score(y, pred, zero_division=0),
                   "recall": recall_score(y, pred, zero_division=0),
                   "macro_f1": f1_score(test.y, test.pred, average="macro", zero_division=0),
                   "average_precision": average_precision_score(y, test.prob)}
        (RESULTS / f"{tag}_trainlog.json").write_text(json.dumps({"model": hf_id, "args": vars(a), "runs": log, "metrics": metrics}, indent=2))
        print("Current out-of-fold metrics:", metrics)
        print("Saved predictions to", PREDS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="marbert", help="marbert | hayaa | levantine | any HF id or local path")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--scheme", default="binary", choices=list(SCHEMES))
    ap.add_argument("--context", action="store_true", help="feed parent post/topic as 2nd segment")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--no-threshold", dest="tune_threshold", action="store_false")
    ap.add_argument("--train-source", default="combined", choices=TRAIN_SOURCES,
                    help="phoenix | lhsab | combined | combined_full")
    ap.add_argument("--folds", type=int, nargs="+", help="run only these folds (default: all 5)")
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--max-batch", type=int, help="learning curve: train only on active-learning batches <= this")
    main(ap.parse_args())
