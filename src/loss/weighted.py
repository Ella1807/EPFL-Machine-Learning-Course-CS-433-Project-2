"""Class-weighted cross-entropy used by WeightedTrainer."""
import torch


def weighted_cross_entropy(logits, labels, weights):
    """Mean cross-entropy in which each class is scaled by its weight."""
    return torch.nn.functional.cross_entropy(logits, labels, weight=weights.to(logits.device))
