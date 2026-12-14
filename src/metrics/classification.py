"""Metrics and validation threshold utilities."""
import numpy as np
from sklearn.metrics import f1_score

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
