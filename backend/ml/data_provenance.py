"""Checks that model candidates are trained and evaluated with real, labeled data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def require_real_labeled_provenance(
    dataset_root: Path,
    metadata_filename: str,
    declared_provenance: str,
) -> Dict[str, Any]:
    if not declared_provenance.strip() or declared_provenance.casefold() == "unspecified":
        raise ValueError("Provide the dataset source and license as training_data_provenance.")
    if "synthetic" in declared_provenance.casefold():
        raise ValueError("Synthetic-only data cannot be used to train a real-document model.")

    metadata_path = dataset_root / metadata_filename
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing {metadata_path}; real-data training requires documented source, license, labels, and splits."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid dataset provenance in {metadata_path}.")

    source = metadata.get("source")
    license_name = metadata.get("license")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{metadata_path} must declare a dataset source.")
    if not isinstance(license_name, str) or not license_name.strip():
        raise ValueError(f"{metadata_path} must declare the dataset license.")
    declared = declared_provenance.casefold()
    if source.casefold() not in declared or license_name.casefold() not in declared:
        raise ValueError("training_data_provenance must include the exact dataset source and license from its metadata.")
    if metadata.get("data_type") != "real" or metadata.get("labels_verified") is not True:
        raise ValueError(f"{metadata_path} must confirm real documents and verified labels.")
    if metadata.get("intended_use_authorized") is not True:
        raise ValueError(f"{metadata_path} must confirm the license permits the intended training and evaluation use.")
    if metadata.get("split_strategy") != "source_disjoint" or metadata.get("source_disjoint_verified") is not True:
        raise ValueError(f"{metadata_path} must declare source_disjoint train/validation/test splits.")
    if "synthetic" in source.casefold():
        raise ValueError(f"{metadata_path} identifies synthetic data, which cannot be promoted.")
    if any(term in license_name.casefold() for term in ("unknown", "unspecified", "not assessed")):
        raise ValueError(f"{metadata_path} must identify terms permitting the intended use.")
    return metadata
