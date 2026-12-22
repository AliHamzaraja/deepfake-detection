import ast
import csv
import json
import unittest
from evaluate import RESULTS, metrics, verify


class ResultsTests(unittest.TestCase):
    def test_fake_is_positive(self):
        scores = metrics([[6, 2], [4, 8]])
        self.assertEqual(scores["precision"], 0.6)
        self.assertEqual(scores["recall"], 0.75)
        self.assertAlmostEqual(scores["f1"], 2/3)
        self.assertAlmostEqual(scores["false_positive_rate"], 1/3)

    def test_no_fake_predictions(self):
        self.assertEqual(metrics([[0, 5], [0, 3]])["precision"], 0.0)

    def test_bad_counts(self):
        for matrix in ([[0, 0], [1, 2]], [[1, -1], [2, 3]], [[2], [1]]):
            with self.assertRaises(ValueError):
                metrics(matrix)

    def test_recorded_results(self):
        scores = verify()
        gap = scores["ConvNeXt-Tiny"]["accuracy"] - scores["EfficientNetV2-S"]["accuracy"]
        self.assertAlmostEqual(gap, 692/10905)

    def test_checkpoints(self):
        with (RESULTS / "history.csv").open() as file:
            data = list(csv.DictReader(file))
        for model, epoch in [("ConvNeXt-Tiny", 7), ("EfficientNetV2-S", 5)]:
            rows = [row for row in data if row["model"] == model]
            self.assertEqual([int(r["epoch"]) for r in rows], list(range(1, 9)))
            best = max(rows, key=lambda row: float(row["val_f1"]))
            self.assertEqual(int(best["epoch"]), epoch)

    def test_clean_notebook(self):
        path = RESULTS.parent / "notebooks/deepfake_detection.ipynb"
        cells = json.loads(path.read_text())["cells"]
        self.assertTrue(any(c["cell_type"] == "code" for c in cells))
        for cell in cells:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                ast.parse("".join(cell["source"]))
