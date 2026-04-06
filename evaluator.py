"""Evaluation mode for the AI Hallucination Verifier."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from checker import verify_answer


def load_cases() -> List[Dict[str, str]]:
    """Load the bundled evaluation cases."""
    sample_path = Path(__file__).with_name("sample_cases.json")
    return json.loads(sample_path.read_text())


def metric_row(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """Compute precision, recall, and F1 for one label."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1": round(f1 * 100, 2),
    }


def print_confusion_matrix(labels: List[str], confusion: Dict[str, Dict[str, int]]) -> None:
    """Print a compact confusion matrix."""
    print("\nConfusion Matrix")
    print("=" * 16)
    header = ["Expected \\ Predicted", *labels]
    print(" | ".join(f"{cell:>22}" for cell in header))
    print("-" * (25 * len(header)))
    for expected in labels:
        row = [expected]
        for predicted in labels:
            row.append(str(confusion[expected].get(predicted, 0)))
        print(" | ".join(f"{cell:>22}" for cell in row))


def main() -> None:
    """Run the verifier on the bundled benchmark and report simple metrics."""
    cases = load_cases()
    predictions: List[Dict[str, str]] = []
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    print("AI Hallucination Verifier - Evaluation Mode")
    print("=" * 43)

    for index, case in enumerate(cases, start=1):
        report = verify_answer(case["question"], case["ai_answer"])
        predicted = report["overall_verdict"]
        expected = case["expected_overall_verdict"]
        confusion[expected][predicted] += 1
        predictions.append(
            {
                "name": case["name"],
                "expected": expected,
                "predicted": predicted,
            }
        )
        print(f"\nCase {index}: {case['name']}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(f"Reliability Score: {report['reliability_score']:.2f}%")
        print(f"Top Reasons: {', '.join(report['overall_reasons']) or 'None'}")

    expected_counts = Counter(item["expected"] for item in predictions)
    predicted_counts = Counter(item["predicted"] for item in predictions)
    labels = sorted(set(expected_counts) | set(predicted_counts))
    correct = sum(1 for item in predictions if item["expected"] == item["predicted"])
    accuracy = (correct / len(predictions)) * 100 if predictions else 0.0

    print(f"\nOverall Accuracy: {accuracy:.2f}% ({correct}/{len(predictions)})")

    print("\nPer-Class Metrics")
    print("=" * 17)
    for label in labels:
        tp = confusion[label].get(label, 0)
        fp = sum(confusion[expected].get(label, 0) for expected in labels if expected != label)
        fn = sum(confusion[label].get(predicted, 0) for predicted in labels if predicted != label)
        metrics = metric_row(tp, fp, fn)
        class_accuracy = (tp / expected_counts[label]) * 100 if expected_counts[label] else 0.0
        print(
            f"{label}: accuracy {class_accuracy:.2f}% | "
            f"precision {metrics['precision']:.2f}% | "
            f"recall {metrics['recall']:.2f}% | "
            f"F1 {metrics['f1']:.2f}%"
        )

    print_confusion_matrix(labels, confusion)


if __name__ == "__main__":
    main()
