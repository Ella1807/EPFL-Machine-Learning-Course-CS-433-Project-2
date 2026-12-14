"""Offline tests with a tiny synthetic BERT checkpoint, not project weights."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from src.model.predict import load, score, score_file


class PredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name)
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "سوريا", "سلام"]
        (cls.path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
        tok = BertTokenizerFast(vocab_file=str(cls.path / "vocab.txt"))
        tok.save_pretrained(cls.path)
        config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=32,
                            id2label={0: "not_hate", 1: "hate"},
                            label2id={"not_hate": 0, "hate": 1}, num_labels=2)
        net = BertForSequenceClassification(config)
        with torch.no_grad():
            net.classifier.weight.zero_()
            net.classifier.bias.copy_(torch.tensor([0., 1.]))
        net.save_pretrained(cls.path)
        (cls.path / "meta.json").write_text(json.dumps(
            {"threshold": .5, "max_len": 32, "context": False}), encoding="utf-8")
        cls.model = load(cls.path, device="cpu")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_predictions(self):
        out = score(self.model, ["سوريا", "", "سلام", None], batch=1)
        self.assertEqual(out.prediction.tolist(), ["HATE", "INVALID", "HATE", "INVALID"])
        self.assertAlmostEqual(out.p_hate[0], .7311, places=4)
        self.assertAlmostEqual(out.p_not_hate[0], .2689, places=4)
        self.assertTrue(pd.isna(out.p_hate[1]))
        self.assertEqual(len(score(self.model, [])), 0)

    def test_file(self):
        source = self.path / "input.csv"
        pd.DataFrame({"id": [1, 2], "message": ["سوريا", ""]}).to_csv(source, index=False)
        out, saved = score_file(self.model, source, text_column="message")
        self.assertEqual(out.id.tolist(), [1, 2])
        self.assertTrue(saved.is_file())
        self.assertEqual(pd.read_csv(saved).prediction.tolist(), ["HATE", "INVALID"])

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            load(self.path / "missing", "cpu")
