"""Class-weighted cross entropy for Hugging Face Trainer."""
from transformers import Trainer
from src.loss.weighted import weighted_cross_entropy

class WeightedTrainer(Trainer):
    """Hugging Face Trainer whose loss is cross-entropy with per-class weights (see loss/weighted.py)."""

    def __init__(self, *a, class_weights=None, **kw):
        super().__init__(*a, **kw)
        self.cw = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        out = model(**inputs)
        loss = weighted_cross_entropy(out.logits, labels, self.cw)
        return (loss, out) if return_outputs else loss
