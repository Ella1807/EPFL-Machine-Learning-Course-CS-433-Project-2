"""Tokenized text dataset for Hugging Face Trainer."""
import torch

class Enc(torch.utils.data.Dataset):
    """Tokenised messages (optionally with their parent post) and labels for the Trainer."""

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
