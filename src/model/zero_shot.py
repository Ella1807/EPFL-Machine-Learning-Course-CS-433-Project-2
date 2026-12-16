"""Score the evaluation messages with an existing model used as-is (no fine-tuning).

    python -m src.model.zero_shot hayaa                 # report Table IV: 336 original messages
    python -m src.model.zero_shot hayaa --max-batch 1   # the 352-message final evaluation set
    python -m src.model.zero_shot --model some/hf-model --positive toxic,hate --name mymodel

No training is involved, so every evaluation message is scored by the same model (no folds).
The model's label names are printed first: check them against its model card.
Writes results/thresholds/zero_shot_<name>/predictions.csv in the threshold_optimization format
and prints precision, recall, hate-F1 and the false-alarm rate at threshold 0.5.
"""
import argparse

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from src.datasets.cv_combined import load_dataset, test_rows
from src.model.registry import ZERO_SHOT
from src.model.score_pool import p_hate
from src.utils.common import RESULTS


def evaluation_set(max_batch):
    """Human-labelled Phoenix evaluation rows, limited to active-learning batches <= max_batch."""
    test = test_rows(load_dataset(), "binary")
    if "batch" in test:
        test = test[test.batch.fillna(0).le(max_batch)]
    return test.reset_index(drop=True)


def run(hf_id, positive, name, max_len, batch, max_batch):
    """Score the evaluation set with one model, save the predictions and print the metrics."""
    test = evaluation_set(max_batch)
    p = p_hate(hf_id, test.clean_text.fillna("").tolist(), None, max_len, batch, positive)
    y = test.label_binary.astype(int).to_numpy().astype(bool)
    pred = p >= 0.5
    out = RESULTS / "thresholds" / f"zero_shot_{name}"
    out.mkdir(parents=True, exist_ok=True)
    test[["sample_id", "y"]].assign(fold=-1, model=name, objective="fixed", threshold=0.5,
                                    p_hate=p, pred=pred.astype(int)).to_csv(out / "predictions.csv", index=False)
    print(f"{name} on {len(y)} messages ({int(y.sum())} hate): "
          f"precision {precision_score(y, pred, zero_division=0):.3f}  recall {recall_score(y, pred):.3f}  "
          f"hate-F1 {f1_score(y, pred, zero_division=0):.3f}  false-alarm rate {np.mean(pred[~y]):.3f}")
    print("Results:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="?", choices=list(ZERO_SHOT))
    ap.add_argument("--model", help="any Hugging Face text-classification model id or local path")
    ap.add_argument("--positive", help="comma-separated keywords of the label names that mean hate/toxic")
    ap.add_argument("--name")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-batch", type=int, default=0,
                    help="0 = the 336 original messages; 1 = also the 16 random active-learning rows")
    a = ap.parse_args()
    if a.which:
        hf_id, variants = ZERO_SHOT[a.which]
        positive = a.positive.lower().split(",") if a.positive else next(iter(variants.values()))
        run(hf_id, positive, a.name or a.which, a.max_len, a.batch, a.max_batch)
    elif a.model and a.positive:
        run(a.model, a.positive.lower().split(","), a.name or a.model.split("/")[-1],
            a.max_len, a.batch, a.max_batch)
    else:
        ap.error("give a known model name, or --model and --positive")
