"""Path and data integrity smoke tests."""
import unittest
from pathlib import Path

from src.utils.common import ROOT, DATA, PROCESSED, RESULTS, ANNOTATION
from src.datasets import balance_data, cv_combined


class PathTests(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(DATA, ROOT / "data")
        self.assertEqual(PROCESSED, ROOT / "data" / "processed")
        self.assertEqual(balance_data.PROCESSED, PROCESSED)
        self.assertEqual(cv_combined.PROCESSED, PROCESSED)
        self.assertTrue(RESULTS.is_dir())
        self.assertTrue(ANNOTATION.is_dir())

    def test_folds(self):
        df = cv_combined.load_dataset()
        seen = []
        for fold, train, val, test in cv_combined.folds(df, "binary", "combined"):
            seen.extend(test.sample_id)
            for a, b in ((train, val), (train, test), (val, test)):
                self.assertFalse(set(a.sample_id) & set(b.sample_id))
                self.assertFalse(set(a.group) & set(b.group))
            self.assertTrue(test.dataset_origin.eq("phoenix").all())
            self.assertTrue(test.label_source.eq("human").all())
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(seen), len(cv_combined.test_rows(df)))
