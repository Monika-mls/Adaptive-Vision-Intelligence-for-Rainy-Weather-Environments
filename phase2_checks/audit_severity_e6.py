"""E6: report deployed classifier errors and same-scene ordering."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ("No Rain", "Light", "Medium", "Heavy")


def audit_predictions(rows):
    matrix = [[0] * 4 for _ in CLASSES]
    groups = defaultdict(dict)
    for row in rows:
        actual, pred = row["actual_severity"], row["predicted_severity"]
        i, j = CLASSES.index(actual), CLASSES.index(pred)
        group = groups[row["scene_group_id"]]
        if actual in group:
            raise ValueError(f"Duplicate validation label: {row['scene_group_id']}, {actual}")
        p = [float(row[f"probability_{k}"]) for k in range(4)]
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in p) or abs(sum(p)-1) > 1e-4:
            raise ValueError("Invalid probabilities")
        if max(range(4), key=lambda k: p[k]) != j:
            raise ValueError("Prediction differs from probability argmax")
        score = sum(k * p[k] for k in range(4))
        group[actual] = (pred, score)
        matrix[i][j] += 1
    if not groups or any(set(g) != set(CLASSES) for g in groups.values()):
        raise ValueError("Expected complete, unique four-class validation groups")
    correct = sum(matrix[i][i] for i in range(4))
    n = sum(map(sum, matrix))
    pairs = {f"{a} < {b}": sum(g[a][1] < g[b][1] for g in groups.values())
             for a, b in zip(CLASSES, CLASSES[1:])}
    recalls = {c: matrix[i][i]/sum(matrix[i]) for i, c in enumerate(CLASSES)}
    f1 = [2 * matrix[i][i] / (sum(matrix[i]) + sum(r[i] for r in matrix))
          for i in range(4)]
    return {
        "classes": list(CLASSES), "images": n, "scenes": len(groups),
        "correct": correct, "accuracy": correct/n, "macro_f1": sum(f1)/4,
        "confusion_actual_rows_predicted_columns": matrix,
        "per_class_recall": recalls, "target_accuracy": .75,
        "additional_correct_required": max(0, math.ceil(n*.75)-correct),
        "strict_adjacent_score_order_counts": pairs,
        "strict_all_score_order_scenes": sum(
            all(g[a][1] < g[b][1] for a, b in zip(CLASSES, CLASSES[1:]))
            for g in groups.values()),
        "all_four_correct_scenes": sum(all(g[c][0] == c for c in CLASSES) for g in groups.values()),
        "rainy_predicted_no_rain": sum(matrix[i][0] for i in range(1, 4)),
        "heavy_predicted_lower": sum(matrix[3][:3]),
        "independent_test_validated": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("outputs/severity_phase2/e6_audit.json"))
    a = p.parse_args()
    with a.predictions.open(encoding="utf-8-sig", newline="") as f:
        result = audit_predictions(list(csv.DictReader(f)))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite a previous report.
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
    print("Output:", a.output)


if __name__ == "__main__":
    main()
