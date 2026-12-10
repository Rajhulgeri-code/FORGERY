"""Train & Evaluate 4-Branch Hybrid Forgery Detector, Logistic Fusion, Ablations & Robustness (Section V-D, V-E)."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from backend.app.config import settings
from backend.ml.data_provenance import require_real_labeled_provenance
from backend.ml.forensics import compute_ela, extract_forensic_maps, inspect_metadata
from backend.ml.hybrid_detector import MultiBranchForgeryCNN, compute_gradcam_and_boxes

MINIMUM_FORGERY_METRIC = 0.90


class ForgeryDataset(Dataset):
    """Loads raw forgery images, extracts RGB/ELA/Edge/DCT + metadata risk m + field penalty v."""

    def __init__(
        self,
        root: Path,
        rows: List[Tuple[str, str, int, str, float]],
        perturbation: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        drop_metadata_on_perturb: bool = False,
    ):
        self.root = root
        self.rows = rows
        self.perturbation = perturbation
        self.drop_metadata_on_perturb = drop_metadata_on_perturb

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        rel_img, rel_mask, label, mode, fpen = self.rows[idx]
        img_path = self.root / rel_img
        raw_bytes = img_path.read_bytes()

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if self.perturbation is not None:
            bgr = self.perturbation(bgr)
            meta_m = 0.0 if self.drop_metadata_on_perturb else inspect_metadata(raw_bytes, img_path.name).risk_score
        else:
            meta_m = inspect_metadata(raw_bytes, img_path.name).risk_score

        maps = extract_forensic_maps(bgr)
        rgb_t = torch.from_numpy(np.transpose(maps.rgb_224, (2, 0, 1)))
        ela_t = torch.from_numpy(np.transpose(maps.ela_224, (2, 0, 1)))
        edge_t = torch.from_numpy(np.transpose(maps.edge_224, (2, 0, 1)))
        freq_t = torch.from_numpy(np.transpose(maps.freq_224, (2, 0, 1)))

        return {
            "rgb": rgb_t,
            "ela": ela_t,
            "edge": edge_t,
            "freq": freq_t,
            "ela_stat": torch.tensor(maps.ela_stat, dtype=torch.float32),
            "meta_m": torch.tensor(meta_m, dtype=torch.float32),
            "field_v": torch.tensor(fpen, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.float32),
            "rel_img": rel_img,
            "rel_mask": rel_mask,
            "mode": mode,
        }


def _load_forgery_splits(root: Path) -> Dict[str, List[Tuple[str, str, int, str, float]]]:
    splits: Dict[str, List[Tuple[str, str, int, str, float]]] = {"train": [], "val": [], "test": []}
    with open(root / "forgery_manifest.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            splits[row["split"]].append((
                row["rel_img"],
                row["rel_mask"],
                int(row["label"]),
                row["mode"],
                float(row["field_penalty"]),
            ))
    return splits


def _train_cnn_variant(
    active_branches: Tuple[str, ...],
    loaders: Dict[str, DataLoader],
    device: torch.device,
    epochs: int,
    save_path: Optional[Path] = None,
) -> Tuple[MultiBranchForgeryCNN, Dict[str, np.ndarray]]:
    model = MultiBranchForgeryCNN(active_branches=active_branches).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_auc = -1.0
    best_state = None
    name = "+".join(active_branches)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in loaders["train"]:
            inputs = {k: batch[k].to(device, non_blocking=True) for k in active_branches}
            y = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(inputs)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * y.size(0)
        scheduler.step()

        # Validation AUC
        model.eval()
        val_probs, val_y = [], []
        with torch.inference_mode():
            for batch in loaders["val"]:
                inputs = {k: batch[k].to(device, non_blocking=True) for k in active_branches}
                logits = model(inputs)
                val_probs.extend(torch.sigmoid(logits).cpu().tolist())
                val_y.extend(batch["label"].tolist())
        val_auc = float(roc_auc_score(val_y, val_probs))
        print(f"[ForgeryCNN:{name}] Epoch {epoch}/{epochs} | loss={total_loss/len(loaders['train'].dataset):.4f} | val_auc={val_auc:.4f}")
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    if save_path is not None:
        torch.save({"model_state_dict": best_state, "active_branches": active_branches, "val_auc": best_auc}, save_path)

    # Collect val & test signals for logistic fusion and metrics
    collected: Dict[str, np.ndarray] = {}
    for split_name in ("val", "test"):
        ps, es, ms, vs, ys = [], [], [], [], []
        with torch.inference_mode():
            for batch in loaders[split_name]:
                inputs = {k: batch[k].to(device, non_blocking=True) for k in active_branches}
                probs = torch.sigmoid(model(inputs)).cpu().numpy()
                ps.extend(probs.tolist())
                es.extend(batch["ela_stat"].numpy().tolist())
                ms.extend(batch["meta_m"].numpy().tolist())
                vs.extend(batch["field_v"].numpy().tolist())
                ys.extend(batch["label"].numpy().tolist())
        collected[f"{split_name}_p"] = np.array(ps, dtype=np.float32)
        collected[f"{split_name}_e"] = np.array(es, dtype=np.float32)
        collected[f"{split_name}_m"] = np.array(ms, dtype=np.float32)
        collected[f"{split_name}_v"] = np.array(vs, dtype=np.float32)
        collected[f"{split_name}_y"] = np.array(ys, dtype=np.int32)

    return model, collected


def _compute_localization_iou(
    model: MultiBranchForgeryCNN,
    rows: List[Tuple[str, str, int, str, float]],
    root: Path,
    device: torch.device,
    max_samples: int = 120,
) -> float:
    """Evaluate pixel-level IoU of Grad-CAM + ELA localization against tampered ground-truth masks."""
    tampered_rows = [r for r in rows if r[2] == 1][:max_samples]
    if not tampered_rows:
        return 0.0
    ious: List[float] = []
    model.eval()
    for rel_img, rel_mask, _label, _mode, _fpen in tampered_rows:
        bgr = cv2.imread(str(root / rel_img))
        gt_mask = cv2.imread(str(root / rel_mask), cv2.IMREAD_GRAYSCALE)
        if bgr is None or gt_mask is None:
            continue
        maps = extract_forensic_maps(bgr)
        tensors = {
            "rgb": torch.from_numpy(np.transpose(maps.rgb_224, (2, 0, 1))).unsqueeze(0).to(device),
            "ela": torch.from_numpy(np.transpose(maps.ela_224, (2, 0, 1))).unsqueeze(0).to(device),
            "edge": torch.from_numpy(np.transpose(maps.edge_224, (2, 0, 1))).unsqueeze(0).to(device),
            "freq": torch.from_numpy(np.transpose(maps.freq_224, (2, 0, 1))).unsqueeze(0).to(device),
        }
        active_tensors = {k: tensors[k] for k in model.active_branches}
        _pc, _hm, _ov, boxes = compute_gradcam_and_boxes(
            model, active_tensors, bgr, maps.ela_full_map, fused_score=0.85, box_threshold=0.40
        )
        pred_mask = np.zeros_like(gt_mask, dtype=np.uint8)
        for b in boxes:
            pred_mask[b.y : b.y + b.h, b.x : b.x + b.w] = 255
        gt_bin = gt_mask > 127
        pred_bin = pred_mask > 127
        inter = float(np.logical_and(gt_bin, pred_bin).sum())
        union = float(np.logical_or(gt_bin, pred_bin).sum())
        ious.append(inter / union if union > 0 else 0.0)
    return round(float(np.mean(ious)) if ious else 0.0, 3)


def _eval_binary(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    preds = (scores >= threshold).astype(np.int32)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 3),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 3),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 3),
    }


def run_forgery_training(
    epochs: int = 8,
    batch_size: int = 32,
    full_only: bool = False,
    training_data_provenance: str = "unspecified",
) -> Dict:
    require_real_labeled_provenance(
        settings.DATASET_DIR,
        "forgery_data_provenance.json",
        training_data_provenance,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training hybrid forgery detector on device: {device}")
    t0 = time.perf_counter()

    splits = _load_forgery_splits(settings.DATASET_DIR)
    ds_train = ForgeryDataset(settings.DATASET_DIR, splits["train"])
    ds_val = ForgeryDataset(settings.DATASET_DIR, splits["val"])
    ds_test = ForgeryDataset(settings.DATASET_DIR, splits["test"])

    loaders = {
        "train": DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda")),
        "val": DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda")),
        "test": DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda")),
    }

    # Ablation variants (Table IV)
    ablations = []

    if not full_only:
        # 1. CNN only (RGB)
        m_rgb, col_rgb = _train_cnn_variant(("rgb",), loaders, device, epochs=max(4, epochs - 2))
        iou_rgb = _compute_localization_iou(m_rgb, splits["test"], settings.DATASET_DIR, device)
        ablations.append({"variant": "CNN only (RGB)", **_eval_binary(col_rgb["test_y"], col_rgb["test_p"]), "iou": iou_rgb})

        # 2. CNN (RGB + ELA)
        m_rgb_ela, col_rgb_ela = _train_cnn_variant(("rgb", "ela"), loaders, device, epochs=max(4, epochs - 2))
        iou_rgb_ela = _compute_localization_iou(m_rgb_ela, splits["test"], settings.DATASET_DIR, device)
        ablations.append({"variant": "CNN (RGB + ELA)", **_eval_binary(col_rgb_ela["test_y"], col_rgb_ela["test_p"]), "iou": iou_rgb_ela})

        # 3. Edge branch added (RGB + ELA + Edge)
        m_edge, col_edge = _train_cnn_variant(("rgb", "ela", "edge"), loaders, device, epochs=max(5, epochs - 1))
        iou_edge = _compute_localization_iou(m_edge, splits["test"], settings.DATASET_DIR, device)
        ablations.append({"variant": "Edge branch", **_eval_binary(col_edge["test_y"], col_edge["test_p"]), "iou": iou_edge})

    # 4. Full 4-branch CNN (RGB + ELA + Edge + Frequency)
    ckpt_path = settings.MODELS_DIR / "hybrid_forgery.pt"
    candidate_path = settings.MODELS_DIR / "hybrid_forgery.candidate.pt"
    m_full, col_full = _train_cnn_variant(
        ("rgb", "ela", "edge", "freq"),
        loaders,
        device,
        epochs=epochs,
        save_path=candidate_path,
    )
    iou_full = _compute_localization_iou(
        m_full,
        splits["test"],
        settings.DATASET_DIR,
        device,
        max_samples=30 if full_only else 120,
    )

    # ELA-only & Metadata-only single-signal baselines (calibrated on val)
    lr_ela = LogisticRegression().fit(col_full["val_e"][:, None], col_full["val_y"])
    ela_test_scores = lr_ela.predict_proba(col_full["test_e"][:, None])[:, 1]

    lr_meta = LogisticRegression().fit(col_full["val_m"][:, None], col_full["val_y"])
    meta_test_scores = lr_meta.predict_proba(col_full["test_m"][:, None])[:, 1]

    # Logistic fusion on held-out validation set (Eq. 4): s = sigma(w1*p_c + w2*e + w3*m + w4*v + b)
    X_val = np.stack([col_full["val_p"], col_full["val_e"], col_full["val_m"], col_full["val_v"]], axis=1)
    X_test = np.stack([col_full["test_p"], col_full["test_e"], col_full["test_m"], col_full["test_v"]], axis=1)
    fusion_clf = LogisticRegression(C=2.0, max_iter=500).fit(X_val, col_full["val_y"])
    fusion_weights = {
        "w1": round(float(fusion_clf.coef_[0][0]), 4),
        "w2": round(float(fusion_clf.coef_[0][1]), 4),
        "w3": round(float(fusion_clf.coef_[0][2]), 4),
        "w4": round(float(fusion_clf.coef_[0][3]), 4),
        "b": round(float(fusion_clf.intercept_[0]), 4),
    }
    full_test_scores = fusion_clf.predict_proba(X_test)[:, 1]

    # Save fusion weights inside final checkpoint
    ckpt_data = torch.load(candidate_path, map_location="cpu", weights_only=False)
    ckpt_data["fusion_weights"] = fusion_weights
    ckpt_data["training_data_provenance"] = training_data_provenance
    torch.save(ckpt_data, candidate_path)

    full_result = {
        "variant": "Full hybrid (+ metadata, fusion)",
        **_eval_binary(col_full["test_y"], full_test_scores),
        "iou": iou_full,
    }
    forgery_promoted = all(
        full_result[metric] > MINIMUM_FORGERY_METRIC
        for metric in ("accuracy", "precision", "recall")
    )
    if full_only:
        ablations_final = [full_result]
    else:
        ablations_final = [
            {"variant": "ELA only", **_eval_binary(col_full["test_y"], ela_test_scores), "iou": None},
            {"variant": "Metadata only", **_eval_binary(col_full["test_y"], meta_test_scores), "iou": None},
            ablations[0],
            ablations[1],
            ablations[2],
            {"variant": "Frequency branch", **_eval_binary(col_full["test_y"], col_full["test_p"]), "iou": iou_full},
            full_result,
        ]

    # Robustness Evaluation (Table V): Clean, JPEG recompression, Gaussian blur, Additive noise, Inpainting
    def _jpeg_recomp(bgr: np.ndarray) -> np.ndarray:
        _, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    def _gauss_blur(bgr: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(bgr, (5, 5), 1.0)

    def _add_noise(bgr: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(123)
        noise = rng.normal(0, 8.0, bgr.shape).astype(np.float32)
        return np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    robustness = [
        {
            "condition": "Clean",
            "ela_only_auc": round(float(roc_auc_score(col_full["test_y"], ela_test_scores)), 3),
            "full_hybrid_auc": round(float(roc_auc_score(col_full["test_y"], full_test_scores)), 3),
        }
    ]

    for cond_name, fn in [
        ("JPEG recompression", _jpeg_recomp),
        ("Gaussian blur", _gauss_blur),
        ("Additive noise", _add_noise),
    ]:
        ds_p = ForgeryDataset(settings.DATASET_DIR, splits["test"][:360], perturbation=fn, drop_metadata_on_perturb=True)
        loader_p = DataLoader(ds_p, batch_size=batch_size, shuffle=False, num_workers=0)
        p_list, e_list, m_list, v_list, y_list = [], [], [], [], []
        with torch.inference_mode():
            for batch in loader_p:
                inputs = {k: batch[k].to(device) for k in ("rgb", "ela", "edge", "freq")}
                p_list.extend(torch.sigmoid(m_full(inputs)).cpu().tolist())
                e_list.extend(batch["ela_stat"].tolist())
                m_list.extend(batch["meta_m"].tolist())
                v_list.extend(batch["field_v"].tolist())
                y_list.extend(batch["label"].tolist())
        Xp = np.stack([p_list, e_list, m_list, v_list], axis=1)
        s_hybrid = fusion_clf.predict_proba(Xp)[:, 1]
        s_ela = lr_ela.predict_proba(np.array(e_list)[:, None])[:, 1]
        robustness.append({
            "condition": cond_name,
            "ela_only_auc": round(float(roc_auc_score(y_list, s_ela)), 3),
            "full_hybrid_auc": round(float(roc_auc_score(y_list, s_hybrid)), 3),
        })

    # Inpainting subset (genuine + mode=='inpainting')
    inpaint_idx = [i for i, r in enumerate(splits["test"]) if r[2] == 0 or r[3] == "inpainting"]
    if len(set(col_full["test_y"][inpaint_idx].tolist())) == 2:
        robustness.append({
            "condition": "Diffusion / inpainting edits",
            "ela_only_auc": round(float(roc_auc_score(col_full["test_y"][inpaint_idx], ela_test_scores[inpaint_idx])), 3),
            "full_hybrid_auc": round(float(roc_auc_score(col_full["test_y"][inpaint_idx], full_test_scores[inpaint_idx])), 3),
        })

    # Routing fraction at (tau_l, tau_h) = (0.28, 0.78)
    routed_manual = float(np.mean((full_test_scores > settings.TAU_LOW) & (full_test_scores < settings.TAU_HIGH)))

    output = {
        "fusion_weights": fusion_weights,
        "ablations": ablations_final,
        "robustness": robustness,
        "training_data_provenance": training_data_provenance,
        "split_sample_counts": {name: len(rows) for name, rows in splits.items()},
        "validation_auc": round(float(ckpt_data["val_auc"]), 4),
        "manual_review_rate": round(routed_manual * 100.0, 2),
        "promotion_gate": {
            "minimum_test_accuracy_precision_recall": MINIMUM_FORGERY_METRIC,
            "promoted": forgery_promoted,
        },
        "thresholds": {"tau_l": settings.TAU_LOW, "tau_h": settings.TAU_HIGH},
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    out_file = settings.EVAL_DIR / "forgery_results.json"
    out_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
    if forgery_promoted:
        candidate_path.replace(ckpt_path)
        metadata_file = settings.MODELS_DIR / "hybrid_forgery.metadata.json"
        metadata_file.write_text(
            json.dumps(
                {
                    "training_data_provenance": training_data_provenance,
                    "manifest": "dataset/forgery_manifest.csv",
                    "split_sample_counts": output["split_sample_counts"],
                    "validation_auc": output["validation_auc"],
                    "test_metrics": {
                        metric: full_result[metric]
                        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    elif candidate_path.exists():
        candidate_path.unlink()
        print(
            "Forgery candidate not promoted: held-out test accuracy, precision, and recall must all exceed "
            f"{MINIMUM_FORGERY_METRIC:.0%}. The previous checkpoint is unchanged."
        )
    print("Saved forgery evaluation to", out_file)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-data-provenance", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_forgery_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        full_only=True,
        training_data_provenance=args.training_data_provenance,
    )
