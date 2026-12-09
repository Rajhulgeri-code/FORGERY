"""Create 70/15/15 manifests for generated datasets if generation was interrupted."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from backend.app.config import settings


def build_classification_manifest(root: Path) -> int:
    rows = []
    for class_idx, class_name in enumerate(settings.DOCUMENT_CLASSES):
        for split in ("train", "val", "test"):
            for image_path in sorted((root / "classification" / split).glob(f"{class_idx}_*.jpg")):
                rel = image_path.relative_to(root).as_posix()
                rows.append((rel, split, class_idx, class_name))
    if not rows:
        return 0
    with (root / "classification_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rel_path", "split", "class_idx", "class_name"])
        writer.writerows(rows)
    return len(rows)


def build_forgery_manifest(root: Path) -> int:
    rows = []
    rng = random.Random(4242)
    for split in ("train", "val", "test"):
        image_dir = root / "forgery" / split / "images"
        mask_dir = root / "forgery" / split / "masks"
        if not image_dir.exists():
            continue
        for image_path in sorted(image_dir.glob("*.jpg")):
            mode = image_path.stem.rsplit("_", 1)[-1]
            label = 0 if mode == "genuine" else 1
            mask_path = mask_dir / f"{image_path.stem}.png"
            rel_img = image_path.relative_to(root).as_posix()
            rel_mask = mask_path.relative_to(root).as_posix() if mask_path.exists() else ""
            field_penalty = round(rng.uniform(0.25, 0.75), 3) if label and rng.random() < 0.55 else 0.0
            rows.append((rel_img, rel_mask, split, label, mode, field_penalty))
    if not rows:
        return 0
    with (root / "forgery_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rel_img", "rel_mask", "split", "label", "mode", "field_penalty"])
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    cls_count = build_classification_manifest(settings.DATASET_DIR)
    forg_count = build_forgery_manifest(settings.DATASET_DIR)
    summary = {
        "classification_images": cls_count,
        "forgery_images": forg_count,
    }
    (settings.DATASET_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
