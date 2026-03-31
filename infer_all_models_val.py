"""
infer_all_models_val.py
=======================
Run validation inference for all trained classifiers in class/output_dir.

Required outputs:
- Per-class Precision, Recall, F1
- Macro-F1 and Micro-F1
- Per-class ROC points and AUC
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast

from dataset import FashionMultiLabelDataset, get_eval_transforms
from models import build_model


try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False


CATEGORY_MAP = {
    "long sleeve top": 0,
    "short sleeve top": 1,
    "shorts": 2,
    "skirt": 3,
    "trousers": 4,
}
CLASS_NAMES = [k for k, _ in sorted(CATEGORY_MAP.items(), key=lambda x: x[1])]


def parse_arch_variant(model_dir_name: str) -> Tuple[str, str]:
    if model_dir_name == "resnet50":
        return "resnet50", "b0"
    if model_dir_name == "mobilenetv3":
        return "mobilenetv3", "b0"
    if model_dir_name.startswith("efficientnet_"):
        variant = model_dir_name.split("_", 1)[1].strip().lower()
        if variant in ("b0", "b2"):
            return "efficientnet", variant
    raise ValueError(f"Unsupported model directory: {model_dir_name}")


def _binary_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    tp = float(np.logical_and(y_pred == 1, y_true == 1).sum())
    fp = float(np.logical_and(y_pred == 1, y_true == 0).sum())
    fn = float(np.logical_and(y_pred == 0, y_true == 1).sum())
    return tp, fp, fn


def _precision_recall_f1(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
    p = tp / (tp + fp + 1e-8)
    r = tp / (tp + fn + 1e-8)
    f1 = 2.0 * p * r / (p + r + 1e-8)
    return float(p), float(r), float(f1)


def _roc_curve_and_auc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[List[float], List[float], Optional[float]]:
    """
    Returns (fpr, tpr, auc). AUC is None when class is constant.
    """
    if len(np.unique(y_true)) < 2:
        return [], [], None

    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]

    pos_total = float((y_true_sorted == 1).sum())
    neg_total = float((y_true_sorted == 0).sum())

    tp = np.cumsum(y_true_sorted == 1).astype(np.float64)
    fp = np.cumsum(y_true_sorted == 0).astype(np.float64)

    tpr = tp / (pos_total + 1e-8)
    fpr = fp / (neg_total + 1e-8)

    tpr = np.concatenate(([0.0], tpr, [1.0]))
    fpr = np.concatenate(([0.0], fpr, [1.0]))
    auc = float(np.trapz(tpr, fpr))
    return fpr.tolist(), tpr.tolist(), auc


@torch.no_grad()
def infer_validation(
    model: torch.nn.Module,
    processed_dir: Path,
    images_dir: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    val_csv = processed_dir / "annotations" / "val.csv"
    if not val_csv.exists():
        raise FileNotFoundError(f"Missing validation CSV: {val_csv}")

    ds = FashionMultiLabelDataset(
        csv_path=str(val_csv),
        images_dir=str(images_dir),
        category_map=CATEGORY_MAP,
        transform=get_eval_transforms(img_size),
        img_size=img_size,
    )

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_probs = []
    all_targets = []
    all_stems: List[str] = []

    for images, targets, stems in loader:
        images = images.to(device, non_blocking=True)
        with autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()

        all_probs.append(probs)
        all_targets.append(targets.numpy().astype(np.float32))
        all_stems.extend(stems)

    probs_np = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, len(CLASS_NAMES)), dtype=np.float32)
    targets_np = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0, len(CLASS_NAMES)), dtype=np.float32)
    return all_stems, probs_np, targets_np


def compute_metrics(targets: np.ndarray, probs: np.ndarray, threshold: float) -> Dict:
    preds = (probs >= threshold).astype(np.int32)
    targets_i = targets.astype(np.int32)

    per_class: Dict[str, Dict[str, Optional[float]]] = {}
    roc_curves: Dict[str, Dict[str, List[float]]] = {}
    per_class_f1 = []

    for idx, cls_name in enumerate(CLASS_NAMES):
        y_true = targets_i[:, idx]
        y_pred = preds[:, idx]
        y_prob = probs[:, idx]

        tp, fp, fn = _binary_counts(y_true, y_pred)
        p, r, f1 = _precision_recall_f1(tp, fp, fn)
        per_class_f1.append(f1)

        fpr, tpr, auc = _roc_curve_and_auc(y_true, y_prob)

        per_class[cls_name] = {
            "precision": p,
            "recall": r,
            "f1": f1,
            "auc": auc,
        }
        roc_curves[cls_name] = {
            "fpr": fpr,
            "tpr": tpr,
        }

    # macro-f1
    macro_f1 = float(np.mean(per_class_f1)) if per_class_f1 else 0.0

    # micro-f1
    tp_m = float(np.logical_and(preds == 1, targets_i == 1).sum())
    fp_m = float(np.logical_and(preds == 1, targets_i == 0).sum())
    fn_m = float(np.logical_and(preds == 0, targets_i == 1).sum())
    _p_m, _r_m, micro_f1 = _precision_recall_f1(tp_m, fp_m, fn_m)

    return {
        "threshold": threshold,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "per_class": per_class,
        "roc_curves": roc_curves,
    }


def save_predictions_csv(
    out_csv: Path,
    stems: List[str],
    probs: np.ndarray,
    targets: np.ndarray,
    threshold: float,
) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_stem"]
    for cls in CLASS_NAMES:
        fields.extend([f"{cls}_gt", f"{cls}_prob", f"{cls}_pred"])

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for i, stem in enumerate(stems):
            row = {"image_stem": stem}
            for c_idx, cls in enumerate(CLASS_NAMES):
                prob = float(probs[i, c_idx])
                row[f"{cls}_gt"] = int(targets[i, c_idx])
                row[f"{cls}_prob"] = f"{prob:.6f}"
                row[f"{cls}_pred"] = int(prob >= threshold)
            writer.writerow(row)


def save_roc_png(metrics: Dict, out_png: Path, model_name: str) -> None:
    if not HAS_MATPLOTLIB:
        return

    plt.figure(figsize=(8, 6))
    has_curve = False

    for cls in CLASS_NAMES:
        auc = metrics["per_class"][cls]["auc"]
        curve = metrics["roc_curves"][cls]
        fpr = curve["fpr"]
        tpr = curve["tpr"]

        if auc is None or not fpr or not tpr:
            continue

        plt.plot(fpr, tpr, label=f"{cls} (AUC={auc:.3f})")
        has_curve = True

    if not has_curve:
        plt.close()
        return

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Validation ROC Curves - {model_name}")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()


def evaluate_model_dir(
    model_dir: Path,
    processed_dir: Path,
    images_dir: Path,
    batch_size: int,
    img_size: int,
    num_workers: int,
    threshold: float,
    dropout: float,
    device: torch.device,
) -> Dict:
    arch, variant = parse_arch_variant(model_dir.name)

    ckpt_path = model_dir / "best_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    print(f"\n[INFO] Evaluating {model_dir.name}")
    model = build_model(
        arch=arch,
        variant=variant,
        num_classes=len(CATEGORY_MAP),
        dropout=dropout,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    stems, probs, targets = infer_validation(
        model=model,
        processed_dir=processed_dir,
        images_dir=images_dir,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
    )

    metrics = compute_metrics(targets=targets, probs=probs, threshold=threshold)

    with (model_dir / "validation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_predictions_csv(
        out_csv=model_dir / "validation_predictions.csv",
        stems=stems,
        probs=probs,
        targets=targets,
        threshold=threshold,
    )

    save_roc_png(
        metrics=metrics,
        out_png=model_dir / "validation_roc.png",
        model_name=model_dir.name,
    )

    print(
        f"[OK] {model_dir.name}: macro_f1={metrics['macro_f1']:.4f}, "
        f"micro_f1={metrics['micro_f1']:.4f}"
    )

    return {
        "model": model_dir.name,
        "macro_f1": metrics["macro_f1"],
        "micro_f1": metrics["micro_f1"],
        "per_class": metrics["per_class"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inference for all trained models on validation split."
    )
    parser.add_argument("--output_root", default="class/output_dir")
    parser.add_argument("--processed_dir", default="new_dataset_use")
    parser.add_argument("--images_dir", default="new_dataset_use")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--img_size", type=int, default=260)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--dropout", type=float, default=0.6)
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_root = Path(args.output_root)
    processed_dir = Path(args.processed_dir)
    images_dir = Path(args.images_dir)

    if not output_root.exists():
        raise FileNotFoundError(f"Output root not found: {output_root.resolve()}")

    if args.device.lower() == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.device.lower() == "cuda":
        print("[WARN] CUDA requested but unavailable. Falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    print(f"[INFO] Device: {device}")

    model_dirs = []
    for d in sorted(output_root.iterdir()):
        if not d.is_dir():
            continue
        if d.name in ("resnet50", "mobilenetv3") or d.name.startswith("efficientnet_"):
            if (d / "best_model.pth").exists():
                model_dirs.append(d)

    if not model_dirs:
        raise RuntimeError("No model directories with best_model.pth were found.")

    all_results = []
    for model_dir in model_dirs:
        result = evaluate_model_dir(
            model_dir=model_dir,
            processed_dir=processed_dir,
            images_dir=images_dir,
            batch_size=args.batch_size,
            img_size=args.img_size,
            num_workers=args.num_workers,
            threshold=args.threshold,
            dropout=args.dropout,
            device=device,
        )
        all_results.append(result)

    comparison = {
        "validation_csv": str((processed_dir / "annotations" / "val.csv").resolve()),
        "threshold": args.threshold,
        "results": all_results,
    }
    out_path = output_root / "validation_model_comparison.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print(f"\n[DONE] Saved comparison: {out_path.resolve()}")


if __name__ == "__main__":
    main()
