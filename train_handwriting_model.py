from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DATASET_ROOT = Path("gzip")
DATASET_NAME = "EMNIST Letters"
ALPHABET = [chr(code) for code in range(ord("A"), ord("Z") + 1)]
IMAGE_SIZE = 28
VALIDATION_FRACTION = 0.1


def read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count, rows, cols = struct.unpack(">IIII", handle.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected image file magic number {magic} in {path}")
        buffer = handle.read()

    images = np.frombuffer(buffer, dtype=np.uint8)
    return images.reshape(count, rows, cols)


def read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected label file magic number {magic} in {path}")
        buffer = handle.read()

    labels = np.frombuffer(buffer, dtype=np.uint8)
    if len(labels) != count:
        raise ValueError(f"Label count mismatch in {path}: expected {count}, found {len(labels)}")
    return labels


def load_emnist_letters(split: str) -> tuple[np.ndarray, np.ndarray]:
    images_path = DATASET_ROOT / f"emnist-letters-{split}-images-idx3-ubyte.gz"
    labels_path = DATASET_ROOT / f"emnist-letters-{split}-labels-idx1-ubyte.gz"

    images = read_idx_images(images_path).astype(np.float32) / 255.0
    labels = read_idx_labels(labels_path).astype(np.int64) - 1

    if images.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Image and label counts do not match for {split}: "
            f"{images.shape[0]} images vs {labels.shape[0]} labels"
        )

    return images, labels


def to_tensor_dataset(images: np.ndarray, labels: np.ndarray) -> TensorDataset:
    x_tensor = torch.tensor(images, dtype=torch.float32).unsqueeze(1)
    y_tensor = torch.tensor(labels, dtype=torch.long)
    return TensorDataset(x_tensor, y_tensor)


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
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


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
            predictions.append(logits.argmax(dim=1).cpu())
            targets.append(batch_targets.cpu())

    y_true = torch.cat(targets).numpy()
    y_pred = torch.cat(predictions).numpy()
    return float(accuracy_score(y_true, y_pred)), y_true, y_pred


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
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
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_validation_accuracy


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cpu")
    train_images, train_labels = load_emnist_letters("train")
    test_images, test_labels = load_emnist_letters("test")

    train_images, validation_images, train_labels, validation_labels = train_test_split(
        train_images,
        train_labels,
        test_size=VALIDATION_FRACTION,
        random_state=42,
        stratify=train_labels,
    )

    train_loader = DataLoader(
        to_tensor_dataset(train_images, train_labels), batch_size=256, shuffle=True
    )
    validation_loader = DataLoader(
        to_tensor_dataset(validation_images, validation_labels), batch_size=512
    )
    test_loader = DataLoader(to_tensor_dataset(test_images, test_labels), batch_size=512)

    model = LetterCNN(num_classes=len(ALPHABET)).to(device)
    model, validation_accuracy = train_model(model, train_loader, validation_loader, device)
    test_accuracy, y_test_true, y_test_pred = evaluate(model, test_loader, device)

    class_labels_true = [ALPHABET[index] for index in y_test_true]
    class_labels_pred = [ALPHABET[index] for index in y_test_pred]

    results = {
        "dataset": DATASET_NAME,
        "task": "isolated handwritten letter classification",
        "model": "small_pytorch_cnn",
        "note": (
            "This run uses the local EMNIST Letters split stored in MNIST-style gzip IDX files. "
            "The original training split was partitioned into stratified training and validation sets."
        ),
        "dataset_root": str(DATASET_ROOT.resolve()),
        "train_samples": int(len(train_labels)),
        "validation_samples": int(len(validation_labels)),
        "test_samples": int(len(test_labels)),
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
