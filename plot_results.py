from __future__ import annotations

import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt


def main() -> None:
    results_path = Path("results.json")
    if not results_path.exists():
        raise FileNotFoundError(
            "results.json was not found. Run train_handwriting_model.py first."
        )

    results = json.loads(results_path.read_text(encoding="utf-8"))

    validation_accuracy = results["validation_accuracy"]
    test_accuracy = results["test_accuracy"]
    confusion_matrix = results["confusion_matrix"]
    classes = results["classes"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].bar(
        ["Validation Accuracy", "Test Accuracy"],
        [validation_accuracy, test_accuracy],
        color=["#4C78A8", "#F58518"],
    )
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Model Accuracy")

    for index, score in enumerate([validation_accuracy, test_accuracy]):
        axes[0].text(index, score + 0.02, f"{score:.4f}", ha="center")

    image = axes[1].imshow(confusion_matrix, cmap="Blues")
    axes[1].set_title("Confusion Matrix")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    axes[1].set_xticks(range(len(classes)))
    axes[1].set_yticks(range(len(classes)))
    axes[1].set_xticklabels(classes)
    axes[1].set_yticklabels(classes)

    for row_index, row in enumerate(confusion_matrix):
        for col_index, value in enumerate(row):
            text_color = "white" if value > max(max(r) for r in confusion_matrix) / 2 else "black"
            axes[1].text(col_index, row_index, str(value), ha="center", va="center", color=text_color)

    fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle("Handwriting Model Results", fontsize=14)
    fig.tight_layout()

    output_path = Path("results_graph.png")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved graph to {output_path.resolve()}")


if __name__ == "__main__":
    main()
