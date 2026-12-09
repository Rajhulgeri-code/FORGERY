"""Train & Evaluate ViT-B/16 Document Classifier and ResNet-50 Baseline (Section III-B & V-C)."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from backend.app.config import settings
from backend.ml.classifier import build_resnet50_baseline, build_vit_b16
from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD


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
        rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB)
        tensor = self.aug_tf(rgb) if self.augment else self.eval_tf(rgb)
        return tensor, label


def _load_splits(root: Path) -> Dict[str, List[Tuple[str, int]]]:
    splits: Dict[str, List[Tuple[str, int]]] = {"train": [], "val": [], "test": []}
    with open(root / "classification_manifest.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            splits[row["split"]].append((row["rel_path"], int(row["class_idx"])))
    return splits


def _train_model(
    model: nn.Module,
    name: str,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    epochs: int,
    lr: float,
    save_path: Path,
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
    }


def run_classification_training(epochs_vit: int = 5, epochs_resnet: int = 5, batch_size: int = 32) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training classifiers on device: {device}")
    splits = _load_splits(settings.DATASET_DIR)

    ds_train = DocClassificationDataset(settings.DATASET_DIR, splits["train"], augment=True)
    ds_val = DocClassificationDataset(settings.DATASET_DIR, splits["val"], augment=False)
    ds_test = DocClassificationDataset(settings.DATASET_DIR, splits["test"], augment=False)

    loaders = {
        "train": DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda")),
        "val": DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda")),
        "test": DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda")),
    }

    vit = build_vit_b16(num_classes=len(settings.DOCUMENT_CLASSES), pretrained=True)
    vit_res = _train_model(
        vit,
        "ViT-B/16",
        loaders,
        device,
        epochs=epochs_vit,
        lr=1.5e-4,
        save_path=settings.MODELS_DIR / "vit_classifier.pt",
    )

    resnet = build_resnet50_baseline(num_classes=len(settings.DOCUMENT_CLASSES), pretrained=True)
    resnet_res = _train_model(
        resnet,
        "ResNet-50 (Baseline)",
        loaders,
        device,
        epochs=epochs_resnet,
        lr=3e-4,
        save_path=settings.MODELS_DIR / "resnet50_baseline.pt",
    )

    output = {
        "vit": vit_res,
        "resnet50": resnet_res,
        "split_sizes": {k: len(v) for k, v in splits.items()},
    }
    out_file = settings.EVAL_DIR / "classification_results.json"
    out_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Saved classification evaluation to", out_file)
    return output


if __name__ == "__main__":
    run_classification_training()
