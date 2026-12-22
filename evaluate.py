"""Verify saved test results without downloading images or loading model weights."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def metrics(matrix):
    """Rows are true labels, columns are predictions, both ordered Fake, Real."""
    if (len(matrix) != 2 or any(len(row) != 2 for row in matrix)
            or any(type(v) is not int or v < 0 for row in matrix for v in row)):
        raise ValueError("Expected a 2x2 matrix of nonnegative integer counts")
    (tp, fn), (fp, tn) = matrix
    if not (tp + fn and fp + tn):
        raise ValueError("Both ground-truth classes must be present")
    return {
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / (fp + tn),
    }


def verify():
    records = json.loads((RESULTS / "test.json").read_text())
    scores = {}
    for name, record in records.items():
        matrix = record["matrix"]
        if list(map(sum, matrix)) != [5492, 5413]:
            raise ValueError(f"{name}: unexpected class counts")
        scores[name] = metrics(matrix)
        for key in ("accuracy", "precision", "recall", "f1"):
            if round(scores[name][key], 4) != record["reported"][key]:
                raise ValueError(f"{name}: {key} differs from the notebook")
    return scores


if __name__ == "__main__":
    scores = verify()
    for name, values in scores.items():
        print(name, " | ".join(f"{k} {v:.2%}" for k, v in values.items()))
    a, b = scores["ConvNeXt-Tiny"], scores["EfficientNetV2-S"]
    print(f"Accuracy difference: {100*(a['accuracy']-b['accuracy']):.2f} percentage points")
