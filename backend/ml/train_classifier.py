"""Train & Evaluate ViT-B/16 Document Classifier and ResNet-50 Baseline (Section III-B & V-C)."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from backend.app.config import settings
from backend.ml.classifier import build_resnet50_baseline, build_vit_b16
from backend.ml.data_provenance import require_real_labeled_provenance
from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD

MINIMUM_TEST_ACCURACY = 90.0
MINIMUM_MACRO_F1 = 90.0


class DocClassificationDataset(Dataset):
    def __init__(self, root: Path, rows: List[Tuple[str, int]], augment: bool = False):
        self.root = root
        self.rows = rows
        self.augment = augment
        self.aug_tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomRotation(degrees=6),
            transforms.RandomPerspective(distortion_scale=0.08, p=0.35),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ])
        self.eval_tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rel, label = self.rows[idx]
        bgr = cv2.imread(str(self.root / rel))
        if bgr is None:
            raise RuntimeError(f"Unable to decode classification image: {self.root / rel}")
        rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB)
        tensor = self.aug_tf(rgb) if self.augment else self.eval_tf(rgb)
        return tensor, label


def _load_splits(root: Path) -> Dict[str, List[Tuple[str, int]]]:
    splits: Dict[str, List[Tuple[str, int]]] = {"train": [], "val": [], "test": []}
    manifest_path = root / "classification_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Add real, labeled images under "
            "classification/{train,val,test}/<document class>/ and build the manifest."
        )

    seen_paths = set()
    expected_classes = set(range(len(settings.DOCUMENT_CLASSES)))
    root_resolved = root.resolve()
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row["split"]
            if split not in splits:
                raise ValueError(f"Unexpected classification split {split!r} in {manifest_path}.")
            try:
                class_idx = int(row["class_idx"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid class_idx in {manifest_path}: {row.get('class_idx')!r}.") from exc
            if class_idx not in expected_classes:
                raise ValueError(f"class_idx {class_idx} is outside the configured document classes.")
            if row["class_name"] != settings.DOCUMENT_CLASSES[class_idx]:
                raise ValueError(
                    f"class_name {row['class_name']!r} does not match class_idx {class_idx} "
                    f"({settings.DOCUMENT_CLASSES[class_idx]!r})."
                )

            image_path = (root / row["rel_path"]).resolve()
            try:
                image_path.relative_to(root_resolved)
            except ValueError as exc:
                raise ValueError(f"Classification image path escapes the dataset root: {row['rel_path']!r}.") from exc
            if not image_path.is_file():
                raise FileNotFoundError(f"Classification image is missing: {image_path}")
            normalized_path = str(image_path).casefold()
            if normalized_path in seen_paths:
                raise ValueError(f"Classification image appears more than once in the manifest: {row['rel_path']!r}.")
            seen_paths.add(normalized_path)
            splits[split].append((row["rel_path"], class_idx))

    for split_name, rows in splits.items():
        present = {class_idx for _path, class_idx in rows}
        missing_classes = expected_classes - present
        if missing_classes:
            names = ", ".join(settings.DOCUMENT_CLASSES[idx] for idx in sorted(missing_classes))
            raise ValueError(f"The {split_name} split is missing real labeled examples for: {names}.")
    return splits


def _train_model(
    model: nn.Module,
    name: str,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    epochs: int,
    lr: float,
    save_path: Path,
    training_data_provenance: str,
) -> Dict:
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_acc = -1.0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.inference_mode():
            for x, y in loaders["val"]:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x)
                val_preds.extend(logits.argmax(dim=1).cpu().tolist())
                val_targets.extend(y.tolist())
        val_acc = accuracy_score(val_targets, val_preds)
        print(f"[{name}] Epoch {epoch}/{epochs} | loss={train_loss/len(loaders['train'].dataset):.4f} | val_acc={val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": settings.DOCUMENT_CLASSES,
                    "val_accuracy": best_val_acc,
                    "model_name": name,
                    "training_data_provenance": training_data_provenance,
                },
                save_path,
            )

    # Test evaluation using best checkpoint
    ckpt = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    test_preds, test_targets = [], []
    with torch.inference_mode():
        for x, y in loaders["test"]:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            test_preds.extend(logits.argmax(dim=1).cpu().tolist())
            test_targets.extend(y.tolist())

    overall_acc = float(accuracy_score(test_targets, test_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(test_targets, test_preds, average=None, labels=list(range(len(settings.DOCUMENT_CLASSES))))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(test_targets, test_preds, average="macro")

    per_class = []
    for idx, cls_name in enumerate(settings.DOCUMENT_CLASSES):
        per_class.append({
            "class_name": cls_name,
            "precision": round(float(prec[idx]) * 100.0, 2),
            "recall": round(float(rec[idx]) * 100.0, 2),
            "f1": round(float(f1[idx]) * 100.0, 2),
        })

    return {
        "model": name,
        "overall_accuracy": round(overall_acc * 100.0, 2),
        "macro_precision": round(float(macro_p) * 100.0, 2),
        "macro_recall": round(float(macro_r) * 100.0, 2),
        "macro_f1": round(float(macro_f1) * 100.0, 2),
        "per_class": per_class,
        "train_seconds": round(time.perf_counter() - t_start, 1),
        "test_samples": len(test_targets),
        "training_data_provenance": training_data_provenance,
    }


def run_classification_training(
    epochs_vit: int = 5,
    epochs_resnet: int = 5,
    batch_size: int = 32,
    training_data_provenance: str = "unspecified",
) -> Dict:
    require_real_labeled_provenance(
        settings.DATASET_DIR,
        "classification_data_provenance.json",
        training_data_provenance,
    )
    splits = _load_splits(settings.DATASET_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training classifiers on device: {device}")

    ds_train = DocClassificationDataset(settings.DATASET_DIR, splits["train"], augment=True)
    ds_val = DocClassificationDataset(settings.DATASET_DIR, splits["val"], augment=False)
    ds_test = DocClassificationDataset(settings.DATASET_DIR, splits["test"], augment=False)

    loaders = {
        "train": DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda")),
        "val": DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda")),
        "test": DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda")),
    }

    vit = build_vit_b16(num_classes=len(settings.DOCUMENT_CLASSES), pretrained=True)
    vit_candidate_path = settings.MODELS_DIR / "vit_classifier.candidate.pt"
    vit_res = _train_model(
        vit,
        "ViT-B/16",
        loaders,
        device,
        epochs=epochs_vit,
        lr=1.5e-4,
        save_path=vit_candidate_path,
        training_data_provenance=training_data_provenance,
    )

    resnet_candidate_path = settings.MODELS_DIR / "resnet50_baseline.candidate.pt"
    resnet = build_resnet50_baseline(num_classes=len(settings.DOCUMENT_CLASSES), pretrained=True)
    resnet_res = _train_model(
        resnet,
        "ResNet-50 (Baseline)",
        loaders,
        device,
        epochs=epochs_resnet,
        lr=3e-4,
        save_path=resnet_candidate_path,
        training_data_provenance=training_data_provenance,
    )

    vit_promoted = (
        vit_res["overall_accuracy"] > MINIMUM_TEST_ACCURACY
        and vit_res["macro_f1"] > MINIMUM_MACRO_F1
    )
    if vit_promoted:
        vit_candidate_path.replace(settings.MODELS_DIR / "vit_classifier.pt")
    elif vit_candidate_path.exists():
        vit_candidate_path.unlink()

    resnet_promoted = (
        resnet_res["overall_accuracy"] > MINIMUM_TEST_ACCURACY
        and resnet_res["macro_f1"] > MINIMUM_MACRO_F1
    )
    if resnet_promoted:
        resnet_candidate_path.replace(settings.MODELS_DIR / "resnet50_baseline.pt")
    elif resnet_candidate_path.exists():
        resnet_candidate_path.unlink()

    output = {
        "vit": vit_res,
        "resnet50": resnet_res,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "training_data_provenance": training_data_provenance,
        "promotion_gate": {
            "minimum_test_accuracy_percent": MINIMUM_TEST_ACCURACY,
            "minimum_macro_f1_percent": MINIMUM_MACRO_F1,
            "vit_promoted": vit_promoted,
            "resnet50_promoted": resnet_promoted,
        },
    }
    out_file = settings.EVAL_DIR / "classification_results.json"
    out_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
    if vit_promoted:
        metadata_file = settings.MODELS_DIR / "vit_classifier.metadata.json"
        metadata_file.write_text(
            json.dumps(
                {
                    "model": vit_res["model"],
                    "classes": settings.DOCUMENT_CLASSES,
                    "training_data_provenance": training_data_provenance,
                    "validation_scope": "real-labels-source-disjoint-holdout",
                    "test_metrics": {
                        "accuracy": vit_res["overall_accuracy"],
                        "macro_f1": vit_res["macro_f1"],
                        "test_samples": vit_res["test_samples"],
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        print(
            "ViT candidate not promoted: test accuracy and macro F1 must both exceed "
            f"{MINIMUM_TEST_ACCURACY:.0f}%. The previous checkpoint is unchanged."
        )
    print("Saved classification evaluation to", out_file)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-data-provenance", required=True)
    parser.add_argument("--epochs-vit", type=int, default=5)
    parser.add_argument("--epochs-resnet", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run_classification_training(
        epochs_vit=args.epochs_vit,
        epochs_resnet=args.epochs_resnet,
        batch_size=args.batch_size,
        training_data_provenance=args.training_data_provenance,
    )
