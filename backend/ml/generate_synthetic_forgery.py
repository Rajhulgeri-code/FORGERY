"""Generate a visibly synthetic, copy-move forgery corpus from the prototype documents."""
from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from backend.app.config import settings


SAMPLES_PER_CLASS = {"train": 100, "val": 25, "test": 25}


def _copy_move(image: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    patch_width = rng.randint(max(36, width // 4), max(48, width // 3))
    patch_height = rng.randint(max(30, height // 5), max(36, height // 3))

    for _ in range(100):
        source_x = rng.randint(0, width - patch_width)
        source_y = rng.randint(0, height - patch_height)
        target_x = rng.randint(0, width - patch_width)
        target_y = rng.randint(0, height - patch_height)
        if abs(source_x - target_x) >= patch_width or abs(source_y - target_y) >= patch_height:
            break
    else:
        raise ValueError("Could not place a non-overlapping copy-move region.")

    tampered = image.copy()
    source = image[source_y : source_y + patch_height, source_x : source_x + patch_width]
    tampered[target_y : target_y + patch_height, target_x : target_x + patch_width] = source
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[target_y : target_y + patch_height, target_x : target_x + patch_width] = 255
    return tampered, mask


def generate_synthetic_forgery_dataset() -> Dict[str, int]:
    """Create paired genuine/manipulated examples without mixing source document splits."""
    manifest_path = settings.DATASET_DIR / "classification_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Classification manifest not found: {manifest_path}")

    grouped: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    with manifest_path.open("r", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            grouped[row["class_name"]][row["split"]].append(row)

    output_rows = []
    counts = {"train": 0, "val": 0, "test": 0}
    for class_name in sorted(grouped):
        class_rows = grouped[class_name]
        for split, requested_count in SAMPLES_PER_CLASS.items():
            candidates = sorted(class_rows.get(split, []), key=lambda row: row["rel_path"])
            if len(candidates) < requested_count:
                raise ValueError(
                    f"{class_name} has {len(candidates)} {split} images; "
                    f"{requested_count} are required."
                )

            for index, row in enumerate(candidates[:requested_count]):
                source_path = settings.DATASET_DIR / row["rel_path"]
                image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Could not decode classification image: {source_path}")

                seed_material = f"{row['rel_path']}|{split}".encode("utf-8")
                seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
                tampered, tamper_mask = _copy_move(image, random.Random(seed))
                sample_id = f"{int(row['class_idx'])}_{split}_{index:04d}"

                for label, mode, sample, mask in (
                    (0, "genuine", image, np.zeros(image.shape[:2], dtype=np.uint8)),
                    (1, "copy_move", tampered, tamper_mask),
                ):
                    image_rel = Path("forgery") / split / "images" / f"{sample_id}_{mode}.jpg"
                    mask_rel = Path("forgery") / split / "masks" / f"{sample_id}_{mode}.png"
                    image_path = settings.DATASET_DIR / image_rel
                    mask_path = settings.DATASET_DIR / mask_rel
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    mask_path.parent.mkdir(parents=True, exist_ok=True)

                    ok, encoded = cv2.imencode(".jpg", sample, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    if not ok or not cv2.imwrite(str(mask_path), mask):
                        raise OSError(f"Could not write generated forgery sample: {image_path}")
                    image_path.write_bytes(encoded.tobytes())
                    output_rows.append(
                        {
                            "rel_img": image_rel.as_posix(),
                            "rel_mask": mask_rel.as_posix(),
                            "split": split,
                            "label": label,
                            "mode": mode,
                            "field_penalty": 0.0,
                        }
                    )
                    counts[split] += 1

    with (settings.DATASET_DIR / "forgery_manifest.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=("rel_img", "rel_mask", "split", "label", "mode", "field_penalty"),
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Generated synthetic forgery samples: {counts}")
    return counts


if __name__ == "__main__":
    generate_synthetic_forgery_dataset()
