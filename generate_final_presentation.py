from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results.json"
GRAPH_PATH = ROOT / "results_graph.png"
PDF_PATH = ROOT / "final_part_b_capstone_presentation.pdf"
NOTES_PATH = ROOT / "final_part_b_speaker_notes.md"


SLIDE_SIZE = (16, 9)
TITLE_COLOR = "#16324f"
ACCENT = "#2f7d6d"
TEXT = "#20242a"
MUTED = "#5f6875"
BG = "#fbfaf7"


def wrap_lines(text: str, width: int = 56) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False)


def add_title(ax: plt.Axes, title: str, subtitle: str | None = None) -> None:
    ax.text(
        0.06,
        0.88,
        title,
        fontsize=27,
        fontweight="bold",
        color=TITLE_COLOR,
        transform=ax.transAxes,
        va="top",
    )
    if subtitle:
        ax.text(
            0.06,
            0.795,
            subtitle,
            fontsize=13.5,
            color=MUTED,
            transform=ax.transAxes,
            va="top",
        )


def add_bullets(ax: plt.Axes, bullets: list[str], x: float, y: float, width: int = 58) -> None:
    cursor = y
    for bullet in bullets:
        lines = wrap_lines(bullet, width)
        ax.text(x, cursor, u"\u2022", fontsize=17, color=ACCENT, transform=ax.transAxes, va="top")
        ax.text(
            x + 0.035,
            cursor,
            "\n".join(lines),
            fontsize=14.5,
            color=TEXT,
            transform=ax.transAxes,
            va="top",
            linespacing=1.25,
        )
        cursor -= 0.09 + (len(lines) - 1) * 0.055


def add_footer(ax: plt.Axes, slide_num: int) -> None:
    ax.plot([0.06, 0.94], [0.075, 0.075], color="#d8d3ca", lw=1, transform=ax.transAxes)
    ax.text(
        0.94,
        0.035,
        f"{slide_num}",
        fontsize=10,
        color=MUTED,
        ha="right",
        transform=ax.transAxes,
    )


def new_slide(pdf: PdfPages, slide_num: int) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_axis_off()
    add_footer(ax, slide_num)
    return fig, ax


def save_slide(pdf: PdfPages, fig: plt.Figure) -> None:
    pdf.savefig(fig, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def make_deck() -> None:
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    validation_accuracy = results["validation_accuracy"] * 100
    test_accuracy = results["test_accuracy"] * 100
    report = results["classification_report"]

    hardest = sorted(
        (
            (label, values["f1-score"])
            for label, values in report.items()
            if isinstance(values, dict) and label in results["classes"]
        ),
        key=lambda item: item[1],
    )[:4]

    with PdfPages(PDF_PATH) as pdf:
        fig, ax = new_slide(pdf, 1)
        add_title(ax, "Handwritten Letter Recognition", "Part B Capstone Final Presentation")
        ax.text(
            0.06,
            0.62,
            "Goal: classify isolated handwritten letters from image data.",
            fontsize=23,
            color=TEXT,
            transform=ax.transAxes,
            va="top",
        )
        add_bullets(
            ax,
            [
                "Real-world problem: turn handwritten characters into machine-readable text.",
                "Task type: supervised, 26-class image classification.",
                "Semester evolution: moved from a weak name-based dataset to a dataset that directly matches the task.",
            ],
            0.07,
            0.45,
            width=68,
        )
        save_slide(pdf, fig)

        fig, ax = new_slide(pdf, 2)
        add_title(ax, "System Design", "Data to model to output")
        ax.text(0.08, 0.62, "EMNIST Letters\n28 x 28 grayscale images", fontsize=18, color=TEXT, ha="center", transform=ax.transAxes)
        ax.text(0.39, 0.62, "Preprocess\nnormalize + tensor conversion", fontsize=18, color=TEXT, ha="center", transform=ax.transAxes)
        ax.text(0.69, 0.62, "Small CNN\nlearn stroke patterns", fontsize=18, color=TEXT, ha="center", transform=ax.transAxes)
        ax.text(0.89, 0.62, "Output\nA-Z prediction", fontsize=18, color=TEXT, ha="center", transform=ax.transAxes)
        for start, end in [(0.19, 0.29), (0.50, 0.59), (0.78, 0.83)]:
            ax.annotate(
                "",
                xy=(end, 0.64),
                xytext=(start, 0.64),
                arrowprops=dict(arrowstyle="->", lw=2.5, color=ACCENT),
                xycoords=ax.transAxes,
            )
        add_bullets(
            ax,
            [
                "Labels were converted from EMNIST's 1-26 encoding into zero-based A-Z class indices.",
                "A stratified validation split kept each letter represented fairly during model selection.",
                "The design stayed intentionally practical: train locally, evaluate cleanly, and explain failures honestly.",
            ],
            0.08,
            0.39,
            width=72,
        )
        save_slide(pdf, fig)

        fig, ax = new_slide(pdf, 3)
        add_title(ax, "Model and Training", "A baseline CNN chosen for image structure and local constraints")
        add_bullets(
            ax,
            [
                "Model: three convolution blocks followed by a small fully connected classifier.",
                "Why CNN: handwriting is spatial; nearby pixels and strokes matter more than flat feature columns.",
                "Training setup: PyTorch, CPU, Adam optimizer, cross-entropy loss, 5 epochs.",
                f"Data split: {results['train_samples']:,} train, {results['validation_samples']:,} validation, {results['test_samples']:,} test samples.",
                "Assumption: isolated character images are the current project scope; full words would require segmentation or sequence modeling.",
            ],
            0.08,
            0.68,
            width=77,
        )
        save_slide(pdf, fig)

        fig, ax = new_slide(pdf, 4)
        add_title(ax, "Results", "Strong validation/test agreement suggests the workflow is stable")
        ax.text(0.08, 0.60, f"{validation_accuracy:.2f}%", fontsize=46, fontweight="bold", color=ACCENT, transform=ax.transAxes)
        ax.text(0.08, 0.50, "validation accuracy", fontsize=15, color=MUTED, transform=ax.transAxes)
        ax.text(0.37, 0.60, f"{test_accuracy:.2f}%", fontsize=46, fontweight="bold", color=ACCENT, transform=ax.transAxes)
        ax.text(0.37, 0.50, "test accuracy", fontsize=15, color=MUTED, transform=ax.transAxes)
        hard_text = ", ".join(f"{label} ({score:.2f} F1)" for label, score in hardest)
        add_bullets(
            ax,
            [
                "The test result closely matched validation, so the model was not only memorizing the validation split.",
                f"Hardest letters by F1 score: {hard_text}.",
                "The main errors were visually plausible: letters with similar strokes were easier to confuse.",
            ],
            0.08,
            0.35,
            width=76,
        )
        save_slide(pdf, fig)

        fig, ax = new_slide(pdf, 5)
        add_title(ax, "Observations", "The graph shows both success and the remaining weak spots")
        if GRAPH_PATH.exists():
            image = mpimg.imread(GRAPH_PATH)
            ax.imshow(image, extent=(0.06, 0.94, 0.14, 0.73), aspect="auto")
        else:
            add_bullets(
                ax,
                ["results_graph.png was not found, so this slide is reserved for the accuracy/confusion-matrix graph."],
                0.08,
                0.60,
            )
        save_slide(pdf, fig)

        fig, ax = new_slide(pdf, 6)
        add_title(ax, "Interpretation", "The biggest lesson was data-task alignment")
        add_bullets(
            ax,
            [
                "The CNN was a good fit for isolated letter images because it can learn local stroke features efficiently.",
                "The larger improvement came from choosing the right dataset, not from making the model complicated.",
                "Limitations remain: EMNIST is isolated-character recognition, merges upper/lowercase, and does not solve full handwriting transcription.",
                "Final judgment: the approach is a solid baseline for the scoped problem and a defensible foundation for future work.",
            ],
            0.08,
            0.66,
            width=76,
        )
        ax.text(
            0.08,
            0.20,
            "Next step: inspect the confusion matrix and add targeted augmentation for difficult letter pairs.",
            fontsize=16,
            color=TITLE_COLOR,
            fontweight="bold",
            transform=ax.transAxes,
        )
        save_slide(pdf, fig)


def write_notes() -> None:
    notes = """# Final Part B Capstone Speaker Notes

Target length: about 4 minutes.

## Slide 1 - Problem Definition
My project addresses handwritten letter recognition: taking an image of a handwritten character and predicting which letter it is. This is a supervised image classification task with 26 classes, A through Z. A major part of the semester was learning that the dataset has to match the problem. Earlier, I tried to reason from handwritten names, but that was not a clean letter-recognition task. The final version uses isolated handwritten letters, which is much more honest for the project goal.

## Slide 2 - Approach and Architecture
The system is straightforward: EMNIST letter images come in as 28 by 28 grayscale images, I normalize them, convert them to tensors, train a CNN, and output one A-Z prediction. I also converted EMNIST's labels from 1 through 26 into zero-based indices. The key workflow choice was adding a stratified validation split so model selection did not depend only on the final test set.

## Slide 3 - Model and Training
I used a small PyTorch convolutional neural network. A CNN is a good fit because handwriting is visual and spatial: the shape of strokes matters. The model has three convolution stages and a small classifier. I trained on CPU for 5 epochs using Adam and cross-entropy loss. The implementation used 112,320 training examples, 12,480 validation examples, and 20,800 test examples.

## Slide 4 - Results
The final model reached about 91.54 percent validation accuracy and 91.53 percent test accuracy. The close match matters because it suggests the validation process was meaningful and the model generalized reasonably to held-out test data. The weakest classes included I, L, G, and Q, which makes sense because some handwritten letters have similar strokes or can be written in many styles.

## Slide 5 - Observations
The graph gives the high-level result and the confusion matrix. Most classes are strong, but the errors are not random. The model tends to struggle where human handwriting is ambiguous too, especially letters with similar vertical strokes or rounded shapes. That tells me the next improvement should not just be a bigger model; it should include looking closely at difficult pairs and maybe using targeted augmentation.

## Slide 6 - Interpretation
The biggest lesson is that data-task alignment mattered more than model complexity. Once I switched from an awkward name-based setup to EMNIST Letters, the same general machine learning workflow became much more effective. This approach is a good fit for isolated character recognition, but it is not a complete handwriting transcription system. For words or full lines, I would need segmentation or a sequence model. For Part B, this is a practical, defensible baseline with clear limitations.
"""
    NOTES_PATH.write_text(notes, encoding="utf-8")


if __name__ == "__main__":
    make_deck()
    write_notes()
    print(f"Saved {PDF_PATH.name}")
    print(f"Saved {NOTES_PATH.name}")
