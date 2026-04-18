from __future__ import annotations

import json
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DATASET_NAME = "landlord/handwriting-recognition"
ALPHABET = [chr(code) for code in range(ord("A"), ord("Z") + 1)]
LETTER_TO_INDEX = {letter: index for index, letter in enumerate(ALPHABET)}
IMAGE_SIZE = 32


def resolve_dataset_root() -> Path:
    cached_root = (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "landlord"
        / "handwriting-recognition"
        / "versions"
        / "1"
    )
    if cached_root.exists():
        return cached_root

    return Path(kagglehub.dataset_download(DATASET_NAME))


def load_labels(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    frame["IDENTITY"] = frame["IDENTITY"].astype(str).str.strip()
    frame["LETTER"] = frame["IDENTITY"].str[0].str.upper()
    frame = frame[frame["LETTER"].isin(ALPHABET)].copy()
    return frame[["FILENAME", "IDENTITY", "LETTER"]]


def sample_per_class(frame: pd.DataFrame, max_per_class: int, random_state: int) -> pd.DataFrame:
    sampled_groups: list[pd.DataFrame] = []

    for _, group in frame.groupby("LETTER"):
        sampled_groups.append(
            group.sample(n=min(len(group), max_per_class), random_state=random_state)
        )

    return pd.concat(sampled_groups, ignore_index=True)


def preprocess_image(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("L")
    width, height = image.size

    # The first character is usually on the left side of the handwritten name image.
    cropped = image.crop((0, 0, max(1, int(width * 0.45)), height))
    resized = cropped.resize((IMAGE_SIZE, IMAGE_SIZE))
    array = np.asarray(resized, dtype=np.float32) / 255.0

    # Invert colors so pen strokes are high values on a dark background.
    return 1.0 - array


def build_dataset(frame: pd.DataFrame, image_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    images: list[np.ndarray] = []
    labels: list[int] = []

    for row in frame.itertuples(index=False):
        image_path = image_dir / row.FILENAME
        if not image_path.exists():
            continue
        images.append(preprocess_image(image_path))
        labels.append(LETTER_TO_INDEX[row.LETTER])

    x_tensor = torch.tensor(np.stack(images), dtype=torch.float32).unsqueeze(1)
    y_tensor = torch.tensor(labels, dtype=torch.long)
    return x_tensor, y_tensor


class LetterCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []

    with torch.no_grad():
        for batch_inputs, batch_targets in loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            logits = model(batch_inputs)
            batch_predictions = logits.argmax(dim=1)
            predictions.append(batch_predictions.cpu())
            targets.append(batch_targets.cpu())

    y_true = torch.cat(targets).numpy()
    y_pred = torch.cat(predictions).numpy()
    accuracy = float(accuracy_score(y_true, y_pred))
    return accuracy, y_true, y_pred


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int = 8,
) -> tuple[nn.Module, float]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_state: dict[str, torch.Tensor] | None = None
    best_validation_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch_inputs, batch_targets in train_loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)

            optimizer.zero_grad()
            logits = model(batch_inputs)
            loss = criterion(logits, batch_targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_inputs.size(0)

        validation_accuracy, _, _ = evaluate(model, validation_loader, device)
        average_loss = running_loss / len(train_loader.dataset)
        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"train_loss={average_loss:.4f} - "
            f"validation_accuracy={validation_accuracy:.4f}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_validation_accuracy


def main() -> None:
    torch.manual_seed(42)
    dataset_root = resolve_dataset_root()
    device = torch.device("cpu")

    train_frame = load_labels(dataset_root / "written_name_train_v2.csv")
    validation_frame = load_labels(dataset_root / "written_name_validation_v2.csv")
    test_frame = load_labels(dataset_root / "written_name_test_v2.csv")

    train_frame = sample_per_class(train_frame, max_per_class=700, random_state=42)
    validation_frame = sample_per_class(validation_frame, max_per_class=150, random_state=42)
    test_frame = sample_per_class(test_frame, max_per_class=150, random_state=42)

    x_train, y_train = build_dataset(train_frame, dataset_root / "train_v2" / "train")
    x_validation, y_validation = build_dataset(
        validation_frame, dataset_root / "validation_v2" / "validation"
    )
    x_test, y_test = build_dataset(test_frame, dataset_root / "test_v2" / "test")

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)
    validation_loader = DataLoader(TensorDataset(x_validation, y_validation), batch_size=128)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=128)

    model = LetterCNN(num_classes=len(ALPHABET)).to(device)
    model, validation_accuracy = train_model(model, train_loader, validation_loader, device)
    test_accuracy, y_test_true, y_test_pred = evaluate(model, test_loader, device)

    class_labels_true = [ALPHABET[index] for index in y_test_true]
    class_labels_pred = [ALPHABET[index] for index in y_test_pred]

    results = {
        "dataset": DATASET_NAME,
        "task": "first-letter classification from handwritten names",
        "model": "small_pytorch_cnn",
        "note": (
            "This dataset contains handwritten names rather than isolated letters. "
            "The model uses the first letter of each label as the target and crops "
            "the left side of each image to focus on the initial character."
        ),
        "dataset_root": str(dataset_root),
        "train_samples": int(len(y_train)),
        "validation_samples": int(len(y_validation)),
        "test_samples": int(len(y_test)),
        "validation_accuracy": round(float(validation_accuracy), 4),
        "test_accuracy": round(float(test_accuracy), 4),
        "classes": ALPHABET,
        "classification_report": classification_report(
            class_labels_true,
            class_labels_pred,
            labels=ALPHABET,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            class_labels_true, class_labels_pred, labels=ALPHABET
        ).tolist(),
    }

    output_path = Path("results.json")
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Validation accuracy: {results['validation_accuracy']:.4f}")
    print(f"Test accuracy: {results['test_accuracy']:.4f}")
    print(f"Saved detailed metrics to {output_path.resolve()}")


if __name__ == "__main__":
    main()
