"""Build a classification manifest from real, pre-split document images."""
from __future__ import annotations

import csv
from pathlib import Path

from backend.app.config import settings


def build_classification_manifest(root: Path) -> int:
    rows = []
    for class_idx, class_name in enumerate(settings.DOCUMENT_CLASSES):
        for split in ("train", "val", "test"):
            class_dir = root / "classification" / split / class_name
            if not class_dir.is_dir():
                continue
            for image_path in sorted(
                path for path in class_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
            ):
                rel = image_path.relative_to(root).as_posix()
                rows.append((rel, split, class_idx, class_name))

    present = {(split, class_idx) for _path, split, class_idx, _name in rows}
    missing = [
        f"{split}/{class_name}"
        for split in ("train", "val", "test")
        for class_idx, class_name in enumerate(settings.DOCUMENT_CLASSES)
        if (split, class_idx) not in present
    ]
    if missing:
        raise ValueError(
            "Real labeled images are required for every class and split. Missing: " + ", ".join(missing)
        )

    with (root / "classification_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rel_path", "split", "class_idx", "class_name"])
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    count = build_classification_manifest(settings.DATASET_DIR)
    print(f"Built a real-image classification manifest with {count} rows.")
