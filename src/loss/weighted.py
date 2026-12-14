"""Original class-weighted cross-entropy."""
import torch


def weighted_cross_entropy(logits, labels, weights):
    return torch.nn.functional.cross_entropy(logits, labels, weight=weights.to(logits.device))
