"""Standalone, signer-disjoint experiment for cropped signature images."""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from backend.app.config import settings

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png"}


@dataclass(frozen=True)
class SignatureSample:
    path: Path
    signer_id: str
    label: int


def load_signature_samples(root: Path) -> List[SignatureSample]:
    if not root.is_dir():
        raise FileNotFoundError(f"Signature dataset directory not found: {root}")

    samples: List[SignatureSample] = []
    signer_labels: Dict[str, set[int]] = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        match = re.fullmatch(r"(\d+)(_forg)?", folder.name)
        if match is None:
            raise ValueError(f"Unexpected signature dataset folder: {folder.name}")
        signer_id = match.group(1)
        label = int(match.group(2) is not None)
        images = [
            path
            for path in sorted(folder.iterdir())
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        ]
        if not images:
            raise ValueError(f"No supported signature images in {folder}")
        signer_labels.setdefault(signer_id, set()).add(label)
        samples.extend(SignatureSample(path, signer_id, label) for path in images)

    incomplete_signers = sorted(signer for signer, labels in signer_labels.items() if labels != {0, 1})
    if incomplete_signers:
        raise ValueError(
            "Each signer must have both genuine and forged samples; incomplete signer IDs: "
            + ", ".join(incomplete_signers[:10])
        )
    if not samples:
        raise ValueError(f"No signature images found in {root}")
    return samples


def split_by_signer(samples: Sequence[SignatureSample], seed: int = 42) -> Dict[str, List[SignatureSample]]:
    signers = np.array(sorted({sample.signer_id for sample in samples}))
    if len(signers) < 3:
        raise ValueError("At least three signer IDs are required for train/validation/test splits.")

    shuffled = np.random.default_rng(seed).permutation(signers)
    test_count = max(1, round(len(shuffled) * 0.15))
    val_count = max(1, round(len(shuffled) * 0.15))
    test_signers = set(shuffled[:test_count].tolist())
    val_signers = set(shuffled[test_count : test_count + val_count].tolist())
    train_signers = set(shuffled[test_count + val_count :].tolist())
    if not train_signers:
        raise ValueError("Signer split left no training signers.")

    splits = {
        "train": [sample for sample in samples if sample.signer_id in train_signers],
        "val": [sample for sample in samples if sample.signer_id in val_signers],
        "test": [sample for sample in samples if sample.signer_id in test_signers],
    }
    for name, split in splits.items():
        if {sample.label for sample in split} != {0, 1}:
            raise ValueError(f"The {name} split must contain genuine and forged samples.")
    return splits


class SignatureImageDataset(Dataset):
    def __init__(self, samples: Sequence[SignatureSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = cv2.imread(str(sample.path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Unable to decode signature image: {sample.path}")
        image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(image).unsqueeze(0).float().div_(255.0)
        return tensor, sample.label


class SignatureCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, 2))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(image).flatten(1))


def _metrics(labels: np.ndarray, scores: np.ndarray) -> Dict:
    predictions = (scores >= 0.5).astype(np.int64)
    precision, recall, f1, supports = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "macro_precision": round(float(np.mean(precision)), 4),
        "macro_recall": round(float(np.mean(recall)), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "per_class": {
            "genuine": {
                "precision": round(float(precision[0]), 4),
                "recall": round(float(recall[0]), 4),
                "f1": round(float(f1[0]), 4),
                "samples": int(supports[0]),
            },
            "forged": {
                "precision": round(float(precision[1]), 4),
                "recall": round(float(recall[1]), 4),
                "f1": round(float(f1[1]), 4),
                "samples": int(supports[1]),
            },
        },
    }


def run_signature_experiment(
    dataset_root: Path,
    output_path: Path,
    epochs: int = 8,
    batch_size: int = 128,
    seed: int = 42,
) -> Dict:
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    torch.manual_seed(seed)
    np.random.seed(seed)

    samples = load_signature_samples(dataset_root)
    splits = split_by_signer(samples, seed=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {
        name: DataLoader(
            SignatureImageDataset(rows),
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        for name, rows in splits.items()
    }
    model = SignatureCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    history = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * labels.size(0)

        model.eval()
        val_labels, val_scores = [], []
        with torch.inference_mode():
            for images, labels in loaders["val"]:
                logits = model(images.to(device, non_blocking=True))
                val_scores.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
                val_labels.extend(labels.tolist())
        val_metrics = _metrics(np.asarray(val_labels), np.asarray(val_scores))
        mean_train_loss = train_loss / len(splits["train"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(mean_train_loss, 4),
                "validation_accuracy": val_metrics["accuracy"],
                "validation_macro_f1": val_metrics["macro_f1"],
            }
        )
        print(
            f"[Signature experiment] Epoch {epoch}/{epochs} | "
            f"loss={mean_train_loss:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Signature experiment did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    test_labels, test_scores = [], []
    with torch.inference_mode():
        for images, labels in loaders["test"]:
            logits = model(images.to(device, non_blocking=True))
            test_scores.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            test_labels.extend(labels.tolist())

    signer_counts = {
        name: len({sample.signer_id for sample in rows})
        for name, rows in splits.items()
    }
    report = {
        "experiment_scope": "cropped-signature genuine/forged image classification only",
        "production_model_promoted": False,
        "document_classifier_or_forgery_model_changed": False,
        "authorization": "User-confirmed for this project's use; upstream license remains unknown",
        "dataset_root": str(dataset_root),
        "dataset_samples": {
            "total": len(samples),
            "genuine": sum(sample.label == 0 for sample in samples),
            "forged": sum(sample.label == 1 for sample in samples),
        },
        "split_strategy": "signer-disjoint; 70/15/15 approximate by signer ID; seed fixed",
        "split_signer_counts": signer_counts,
        "split_sample_counts": {
            name: {
                "total": len(rows),
                "genuine": sum(sample.label == 0 for sample in rows),
                "forged": sum(sample.label == 1 for sample in rows),
            }
            for name, rows in splits.items()
        },
        "device": str(device),
        "epochs_requested": epochs,
        "best_epoch_by_validation_macro_f1": best_epoch,
        "training_history": history,
        "test_metrics": _metrics(np.asarray(test_labels), np.asarray(test_scores)),
        "train_seconds": round(time.perf_counter() - started, 1),
        "limitations": [
            "Signature crops are not full cheque or identity documents.",
            "This image classifier does not compare a query signature with an enrolled reference.",
            "Metrics do not validate the project's document classification or document forgery pipeline.",
            "No checkpoint was saved or promoted to production.",
        ],
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved signature experiment report to", output_path)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=settings.DATASET_DIR / "external" / "signature_verification" / "extract",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.EVAL_DIR / "signature_experiment_results.json",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_signature_experiment(
        dataset_root=args.dataset_root,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
