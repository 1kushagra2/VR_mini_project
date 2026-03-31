"""
infer_unet_val.py
=================
Validation inference script for UNet segmentation model trained on top-5 classes.

Outputs:
- Segmentation: per-class IoU, Dice, Precision, Recall, F1, plus macro/micro summaries
- Detection-style: per-class Precision/Recall/F1, ROC/AUC, AP@0.50, AP@[0.50:0.95],
  plus macro/micro summaries
- Artifacts: metrics JSON, per-image scores CSV, optional ROC plot PNG
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.amp import autocast

try:
    from scipy import ndimage as ndi

    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False


DEFAULT_CLASS_NAMES = [
    "background",
    "long sleeve top",
    "short sleeve top",
    "shorts",
    "skirt",
    "trousers",
]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IOU_THRESHOLDS = [round(x, 2) for x in np.arange(0.50, 0.96, 0.05)]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def safe_div(numer: float, denom: float) -> float:
    return float(numer / (denom + 1e-8))


def precision_recall_f1(tp: float, fp: float, fn: float) -> Tuple[float, float, float]:
    p = safe_div(tp, tp + fp)
    r = safe_div(tp, tp + fn)
    f1 = safe_div(2.0 * p * r, p + r)
    return p, r, f1


def roc_curve_and_auc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[List[float], List[float], Optional[float]]:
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
    auc = float(np.trapezoid(tpr, fpr))
    return fpr.tolist(), tpr.tolist(), auc


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / (union + 1e-8))


def compute_ap(
    preds: List[Dict],
    gt_by_image: Dict[str, List[List[float]]],
    iou_thr: float,
) -> Optional[float]:
    num_gt = int(sum(len(v) for v in gt_by_image.values()))
    if num_gt == 0:
        return None

    preds_sorted = sorted(preds, key=lambda d: float(d["score"]), reverse=True)
    matched = {img_id: [False] * len(boxes) for img_id, boxes in gt_by_image.items()}

    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)

    for i, pred in enumerate(preds_sorted):
        image_id = str(pred["image_id"])
        pbox = pred["bbox"]

        gt_boxes = gt_by_image.get(image_id, [])
        if not gt_boxes:
            fp[i] = 1.0
            continue

        best_iou = 0.0
        best_j = -1
        for j, gbox in enumerate(gt_boxes):
            if matched[image_id][j]:
                continue
            iou = bbox_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_iou >= iou_thr and best_j >= 0:
            tp[i] = 1.0
            matched[image_id][best_j] = True
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall = tp_cum / (num_gt + 1e-8)
    precision = tp_cum / (tp_cum + fp_cum + 1e-8)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)


def build_unet(num_classes: int, allow_fallback: bool = False) -> nn.Module:
    try:
        import segmentation_models_pytorch as smp

        print("[UNet] Using segmentation_models_pytorch.Unet(resnet18)")
        return smp.Unet(
            encoder_name="resnet18",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )
    except Exception as exc:
        if not allow_fallback:
            raise RuntimeError(
                "segmentation_models_pytorch is required to load this UNet checkpoint reliably. "
                "Install it with: python -m pip install segmentation-models-pytorch\n"
                "If you intentionally want fallback SmallUNet for debugging only, pass --allow-fallback."
            ) from exc

        print("[UNet] segmentation_models_pytorch not available; using lightweight fallback")

        class SmallUNet(nn.Module):
            def __init__(self, nc: int):
                super().__init__()
                self.down1 = nn.Sequential(
                    nn.Conv2d(3, 32, 3, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(32, 32, 3, padding=1),
                    nn.ReLU(),
                )
                self.pool1 = nn.MaxPool2d(2)
                self.down2 = nn.Sequential(
                    nn.Conv2d(32, 64, 3, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(64, 64, 3, padding=1),
                    nn.ReLU(),
                )
                self.pool2 = nn.MaxPool2d(2)
                self.bridge = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU())
                self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
                self.dec2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU())
                self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
                self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU())
                self.out = nn.Conv2d(32, nc, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                d1 = self.down1(x)
                d2 = self.down2(self.pool1(d1))
                b = self.bridge(self.pool2(d2))
                u2 = self.up2(b)
                c2 = self.dec2(torch.cat([u2, d2], dim=1))
                u1 = self.up1(c2)
                c1 = self.dec1(torch.cat([u1, d1], dim=1))
                return self.out(c1)

        return SmallUNet(num_classes)


def load_label_mapping(label_mapping_path: Optional[Path]) -> Tuple[List[str], int, int, Dict[str, int]]:
    class_names = DEFAULT_CLASS_NAMES
    num_classes = len(class_names)
    img_size = 384

    if label_mapping_path is not None and label_mapping_path.exists():
        with label_mapping_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        loaded_names = data.get("class_names")
        if isinstance(loaded_names, list) and len(loaded_names) >= 2:
            class_names = [str(x).strip().lower() for x in loaded_names]
        num_classes = int(data.get("num_classes", len(class_names)))
        cfg = data.get("cfg", {})
        if isinstance(cfg, dict):
            img_size = int(cfg.get("img_size", img_size))

    class_names = [str(x).strip().lower() for x in class_names]
    if not class_names or class_names[0] != "background":
        class_names = ["background"] + [n for n in class_names if n != "background"]

    if num_classes != len(class_names):
        num_classes = len(class_names)

    category_map = {name: idx for idx, name in enumerate(class_names) if idx > 0}
    return class_names, num_classes, img_size, category_map


def load_state_dict_robust(model: nn.Module, ckpt_path: Path, device: torch.device) -> None:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a valid state_dict")

    try:
        model.load_state_dict(state, strict=True)
        return
    except Exception as exc_direct:
        direct_error = exc_direct

    stripped = {}
    for key, value in state.items():
        if key.startswith("module."):
            stripped[key[len("module.") :]] = value
        else:
            stripped[key] = value

    try:
        model.load_state_dict(stripped, strict=True)
        return
    except Exception as exc_stripped:
        raise RuntimeError(
            "Checkpoint load failed with strict matching for both raw and 'module.'-stripped keys. "
            "This usually indicates an architecture mismatch between checkpoint and inference model.\n"
            f"Direct load error: {direct_error}\n"
            f"Stripped load error: {exc_stripped}"
        ) from exc_stripped


def find_image_files(images_dir: Path) -> List[Path]:
    files: List[Path] = []
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            files.append(p)
    return sorted(files, key=lambda p: p.stem)


def parse_annotation_items(raw: object) -> List[Dict]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]

    if isinstance(raw, dict):
        item_keys = [k for k in raw.keys() if str(k).lower().startswith("item")]
        if item_keys:
            out: List[Dict] = []
            for key in sorted(item_keys):
                val = raw.get(key)
                if isinstance(val, dict):
                    out.append(val)
            return out
        if "category_name" in raw:
            return [raw]
    return []


def parse_records(anno_path: Path, category_map: Dict[str, int]) -> List[Dict]:
    if not anno_path.exists():
        return []

    try:
        with anno_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []

    records: List[Dict] = []
    for item in parse_annotation_items(data):
        cat_name = str(item.get("category_name", "")).strip().lower()
        cat_id = category_map.get(cat_name)
        if cat_id is None:
            continue

        records.append(
            {
                "category_name": cat_name,
                "category_id": int(cat_id),
                "bounding_box": item.get("bounding_box"),
                "segmentation": item.get("segmentation") or [],
            }
        )

    return records


def sanitize_bbox(box: Sequence[float], w: int, h: int) -> Optional[List[float]]:
    if len(box) < 4:
        return None

    x1, y1, x2, y2 = map(float, box[:4])
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    x1 = max(0.0, min(x1, w - 1.0))
    y1 = max(0.0, min(y1, h - 1.0))
    x2 = max(0.0, min(x2, w - 1.0))
    y2 = max(0.0, min(y2, h - 1.0))

    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def bbox_from_segmentation(segmentation: object, w: int, h: int) -> Optional[List[float]]:
    if not isinstance(segmentation, list):
        return None

    xs: List[float] = []
    ys: List[float] = []

    for poly in segmentation:
        if not isinstance(poly, list) or len(poly) < 6:
            continue
        for i in range(0, len(poly) - 1, 2):
            xs.append(float(poly[i]))
            ys.append(float(poly[i + 1]))

    if not xs or not ys:
        return None

    return sanitize_bbox([min(xs), min(ys), max(xs), max(ys)], w, h)


def draw_gt_mask(records: List[Dict], w: int, h: int, img_size: int) -> np.ndarray:
    seg = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(seg)

    for record in records:
        cat = int(record["category_id"])
        painted = False

        for poly in record.get("segmentation") or []:
            if isinstance(poly, list) and len(poly) >= 6:
                pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly) - 1, 2)]
                draw.polygon(pts, fill=cat)
                painted = True

        if not painted:
            bb = record.get("bounding_box")
            if isinstance(bb, (list, tuple)) and len(bb) >= 4:
                clean = sanitize_bbox(bb, w, h)
                if clean is not None:
                    x1, y1, x2, y2 = clean
                    draw.rectangle([x1, y1, x2, y2], fill=cat)

    seg = seg.resize((img_size, img_size), Image.NEAREST)
    return np.array(seg, dtype=np.uint8)


def extract_gt_boxes(records: List[Dict], w: int, h: int, img_size: int) -> Dict[int, List[List[float]]]:
    sx = float(img_size) / float(w)
    sy = float(img_size) / float(h)
    out: Dict[int, List[List[float]]] = {}

    for record in records:
        cid = int(record["category_id"])

        box = None
        bb = record.get("bounding_box")
        if isinstance(bb, (list, tuple)) and len(bb) >= 4:
            box = sanitize_bbox(bb, w, h)
        if box is None:
            box = bbox_from_segmentation(record.get("segmentation"), w, h)
        if box is None:
            continue

        x1, y1, x2, y2 = box
        scaled = [
            max(0.0, min(x1 * sx, img_size - 1.0)),
            max(0.0, min(y1 * sy, img_size - 1.0)),
            max(0.0, min(x2 * sx, img_size - 1.0)),
            max(0.0, min(y2 * sy, img_size - 1.0)),
        ]
        if scaled[2] <= scaled[0] or scaled[3] <= scaled[1]:
            continue

        out.setdefault(cid, []).append(scaled)

    return out


def connected_components(mask: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    if not mask.any():
        return []

    if HAS_SCIPY:
        labeled, ncomp = ndi.label(mask.astype(np.uint8))
        comps: List[Tuple[np.ndarray, np.ndarray]] = []
        for k in range(1, ncomp + 1):
            ys, xs = np.where(labeled == k)
            if ys.size > 0:
                comps.append((ys, xs))
        return comps

    ys, xs = np.where(mask)
    return [(ys, xs)] if ys.size > 0 else []


def extract_pred_boxes(
    pred_mask: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
    min_pixels: int,
) -> Dict[int, List[Tuple[List[float], float]]]:
    out: Dict[int, List[Tuple[List[float], float]]] = {}

    for cid in range(1, num_classes):
        binary = pred_mask == cid
        comps = connected_components(binary)
        for ys, xs in comps:
            if ys.size < min_pixels:
                continue

            x1 = float(xs.min())
            y1 = float(ys.min())
            x2 = float(xs.max())
            y2 = float(ys.max())
            if x2 <= x1 or y2 <= y1:
                continue

            score = float(probs[cid, ys, xs].mean())
            out.setdefault(cid, []).append(([x1, y1, x2, y2], score))

    return out


def preprocess_image(img: Image.Image, img_size: int) -> torch.Tensor:
    img = img.resize((img_size, img_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).float()


def compute_segmentation_metrics(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    class_names: List[str],
) -> Dict:
    per_class: Dict[str, Dict[str, float]] = {}
    ious = []
    dices = []
    f1s = []

    for idx in range(1, len(class_names)):
        cls = class_names[idx]
        tpi = float(tp[idx])
        fpi = float(fp[idx])
        fni = float(fn[idx])

        iou = safe_div(tpi, tpi + fpi + fni)
        dice = safe_div(2.0 * tpi, 2.0 * tpi + fpi + fni)
        p, r, f1 = precision_recall_f1(tpi, fpi, fni)

        per_class[cls] = {
            "iou": iou,
            "dice": dice,
            "precision": p,
            "recall": r,
            "f1": f1,
        }

        ious.append(iou)
        dices.append(dice)
        f1s.append(f1)

    tp_sum = float(tp[1:].sum())
    fp_sum = float(fp[1:].sum())
    fn_sum = float(fn[1:].sum())
    _, _, micro_f1 = precision_recall_f1(tp_sum, fp_sum, fn_sum)

    return {
        "miou": float(np.mean(ious)) if ious else 0.0,
        "macro_dice": float(np.mean(dices)) if dices else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "micro_f1": micro_f1,
        "per_class": per_class,
    }


def compute_detection_metrics(
    class_names: List[str],
    all_gt_boxes: Dict[int, Dict[str, List[List[float]]]],
    all_pred_boxes: Dict[int, List[Dict]],
    y_true_presence: Dict[int, List[int]],
    y_score_presence: Dict[int, List[float]],
    conf_threshold: float,
) -> Dict:
    per_class: Dict[str, Dict] = {}
    roc_curves: Dict[str, Dict[str, List[float]]] = {}

    map50_values: List[float] = []
    map5095_values: List[float] = []
    f1_values: List[float] = []

    y_true_all = []
    y_pred_all = []

    for cid in range(1, len(class_names)):
        cls = class_names[cid]
        gt_class = {k: v for k, v in all_gt_boxes.get(cid, {}).items() if len(v) > 0}
        pred_class = all_pred_boxes.get(cid, [])

        ap_by_iou: Dict[str, Optional[float]] = {}
        ap_vals = []
        ap50 = None
        for thr in IOU_THRESHOLDS:
            ap = compute_ap(pred_class, gt_class, thr)
            ap_by_iou[f"{thr:.2f}"] = ap
            if ap is not None:
                ap_vals.append(ap)
            if abs(thr - 0.50) < 1e-9:
                ap50 = ap

        map5095 = float(np.mean(ap_vals)) if ap_vals else None
        if ap50 is not None:
            map50_values.append(ap50)
        if map5095 is not None:
            map5095_values.append(map5095)

        y_true = np.asarray(y_true_presence.get(cid, []), dtype=np.int32)
        y_score = np.asarray(y_score_presence.get(cid, []), dtype=np.float32)
        y_pred = (y_score >= conf_threshold).astype(np.int32)

        tp = float(np.logical_and(y_pred == 1, y_true == 1).sum())
        fp = float(np.logical_and(y_pred == 1, y_true == 0).sum())
        fn = float(np.logical_and(y_pred == 0, y_true == 1).sum())
        p, r, f1 = precision_recall_f1(tp, fp, fn)
        f1_values.append(f1)

        fpr, tpr, auc = roc_curve_and_auc(y_true, y_score)
        roc_curves[cls] = {"fpr": fpr, "tpr": tpr}

        y_true_all.extend(y_true.tolist())
        y_pred_all.extend(y_pred.tolist())

        per_class[cls] = {
            "precision": p,
            "recall": r,
            "f1": f1,
            "auc": auc,
            "ap50": ap50,
            "map50_95": map5095,
            "ap_by_iou": ap_by_iou,
            "num_gt_images": int(y_true.sum()),
            "num_pred_images": int(y_pred.sum()),
        }

    y_true_all_np = np.asarray(y_true_all, dtype=np.int32)
    y_pred_all_np = np.asarray(y_pred_all, dtype=np.int32)

    tp_m = float(np.logical_and(y_pred_all_np == 1, y_true_all_np == 1).sum())
    fp_m = float(np.logical_and(y_pred_all_np == 1, y_true_all_np == 0).sum())
    fn_m = float(np.logical_and(y_pred_all_np == 0, y_true_all_np == 1).sum())
    _, _, micro_f1 = precision_recall_f1(tp_m, fp_m, fn_m)

    return {
        "confidence_threshold": conf_threshold,
        "map50": float(np.mean(map50_values)) if map50_values else None,
        "map50_95": float(np.mean(map5095_values)) if map5095_values else None,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "micro_f1": micro_f1,
        "per_class": per_class,
        "roc_curves": roc_curves,
    }


def save_per_image_csv(rows: List[Dict], out_csv: Path, class_names: List[str], conf_threshold: float) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fields = ["image_stem"]
    for cls in class_names[1:]:
        fields.extend([f"{cls}_gt", f"{cls}_score", f"{cls}_pred"])

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = {"image_stem": row["image_stem"]}
            for cls in class_names[1:]:
                score = float(row[f"{cls}_score"])
                record[f"{cls}_gt"] = int(row[f"{cls}_gt"])
                record[f"{cls}_score"] = f"{score:.6f}"
                record[f"{cls}_pred"] = int(score >= conf_threshold)
            writer.writerow(record)


def save_roc_plot(metrics: Dict, out_png: Path, title: str) -> None:
    if not HAS_MATPLOTLIB:
        return

    plt.figure(figsize=(8, 6))
    has_curve = False

    for cls, info in metrics.get("per_class", {}).items():
        auc = info.get("auc")
        roc = metrics.get("roc_curves", {}).get(cls, {})
        fpr = roc.get("fpr", [])
        tpr = roc.get("tpr", [])

        if auc is None or len(fpr) == 0 or len(tpr) == 0:
            continue

        plt.plot(fpr, tpr, label=f"{cls} (AUC={auc:.3f})")
        has_curve = True

    if not has_curve:
        plt.close()
        return

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()


def resolve_device(device_arg: str) -> torch.device:
    arg = device_arg.strip().lower()
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def run_inference(args: argparse.Namespace) -> None:
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    images_dir = Path(args.images_dir)
    annos_dir = Path(args.annos_dir)
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not annos_dir.exists():
        raise FileNotFoundError(f"Annotations directory not found: {annos_dir}")

    label_mapping_path: Optional[Path] = None
    if args.label_mapping:
        label_mapping_path = Path(args.label_mapping)
    else:
        candidate = checkpoint_path.parent / "label_mapping.json"
        label_mapping_path = candidate if candidate.exists() else None

    class_names, num_classes, mapped_img_size, category_map = load_label_mapping(label_mapping_path)
    img_size = int(args.img_size) if args.img_size is not None else int(mapped_img_size)

    device = resolve_device(args.device)
    print(f"[info] device={device} | num_classes={num_classes} | img_size={img_size}")

    model = build_unet(num_classes, allow_fallback=bool(args.allow_fallback)).to(device)
    load_state_dict_robust(model, checkpoint_path, device)
    model.eval()

    image_files = find_image_files(images_dir)
    if args.max_images is not None:
        image_files = image_files[: int(args.max_images)]
    if not image_files:
        raise RuntimeError(f"No image files found in: {images_dir}")

    print(f"[info] evaluating {len(image_files):,} images")

    tp = np.zeros(num_classes, dtype=np.float64)
    fp = np.zeros(num_classes, dtype=np.float64)
    fn = np.zeros(num_classes, dtype=np.float64)

    all_gt_boxes: Dict[int, Dict[str, List[List[float]]]] = {i: {} for i in range(1, num_classes)}
    all_pred_boxes: Dict[int, List[Dict]] = {i: [] for i in range(1, num_classes)}
    y_true_presence: Dict[int, List[int]] = {i: [] for i in range(1, num_classes)}
    y_score_presence: Dict[int, List[float]] = {i: [] for i in range(1, num_classes)}

    per_image_rows: List[Dict] = []

    for idx, image_path in enumerate(image_files, start=1):
        stem = image_path.stem
        anno_path = annos_dir / f"{stem}.json"
        records = parse_records(anno_path, category_map)

        with Image.open(image_path) as im:
            img = im.convert("RGB")
        w, h = img.size

        gt_mask = draw_gt_mask(records, w, h, img_size)
        gt_boxes = extract_gt_boxes(records, w, h, img_size)

        inp = preprocess_image(img, img_size).unsqueeze(0).to(device, non_blocking=True)
        with torch.no_grad():
            with autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(inp)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

        pred_mask = probs.argmax(axis=0).astype(np.uint8)

        for cid in range(1, num_classes):
            p = pred_mask == cid
            t = gt_mask == cid
            tp[cid] += float(np.logical_and(p, t).sum())
            fp[cid] += float(np.logical_and(p, np.logical_not(t)).sum())
            fn[cid] += float(np.logical_and(np.logical_not(p), t).sum())

        pred_boxes = extract_pred_boxes(
            pred_mask=pred_mask,
            probs=probs,
            num_classes=num_classes,
            min_pixels=int(args.min_component_pixels),
        )

        row = {"image_stem": stem}

        for cid in range(1, num_classes):
            cls = class_names[cid]
            gt_for_class = gt_boxes.get(cid, [])
            pred_for_class = pred_boxes.get(cid, [])

            all_gt_boxes[cid][stem] = gt_for_class
            for box, score in pred_for_class:
                all_pred_boxes[cid].append(
                    {
                        "image_id": stem,
                        "bbox": box,
                        "score": float(score),
                    }
                )

            has_gt = 1 if len(gt_for_class) > 0 else 0
            max_score = float(max([s for _, s in pred_for_class], default=0.0))

            y_true_presence[cid].append(has_gt)
            y_score_presence[cid].append(max_score)

            row[f"{cls}_gt"] = has_gt
            row[f"{cls}_score"] = max_score

        per_image_rows.append(row)

        if args.log_every > 0 and (idx % int(args.log_every) == 0 or idx == len(image_files)):
            print(f"[progress] {idx:,}/{len(image_files):,}")

    seg_metrics = compute_segmentation_metrics(tp=tp, fp=fp, fn=fn, class_names=class_names)
    det_metrics = compute_detection_metrics(
        class_names=class_names,
        all_gt_boxes=all_gt_boxes,
        all_pred_boxes=all_pred_boxes,
        y_true_presence=y_true_presence,
        y_score_presence=y_score_presence,
        conf_threshold=float(args.conf_threshold),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "config": {
            "images_dir": str(images_dir),
            "annos_dir": str(annos_dir),
            "checkpoint": str(checkpoint_path),
            "label_mapping": str(label_mapping_path) if label_mapping_path else None,
            "device": str(device),
            "img_size": img_size,
            "num_images": len(image_files),
            "class_names": class_names,
            "conf_threshold": float(args.conf_threshold),
            "min_component_pixels": int(args.min_component_pixels),
            "iou_thresholds": IOU_THRESHOLDS,
            "has_scipy": HAS_SCIPY,
        },
        "segmentation": seg_metrics,
        "detection": det_metrics,
    }

    metrics_json = output_dir / "metrics.json"
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    scores_csv = output_dir / "per_image_scores.csv"
    save_per_image_csv(
        rows=per_image_rows,
        out_csv=scores_csv,
        class_names=class_names,
        conf_threshold=float(args.conf_threshold),
    )

    roc_png = output_dir / "detection_roc.png"
    save_roc_plot(
        metrics=det_metrics,
        out_png=roc_png,
        title="UNet Validation Detection ROC Curves",
    )

    print("\n=== Completed ===")
    print(f"metrics: {metrics_json}")
    print(f"scores : {scores_csv}")
    if roc_png.exists():
        print(f"roc    : {roc_png}")

    print("\nSegmentation summary")
    print(
        f"  mIoU={seg_metrics['miou']:.4f} | macro_Dice={seg_metrics['macro_dice']:.4f} "
        f"| macro_F1={seg_metrics['macro_f1']:.4f} | micro_F1={seg_metrics['micro_f1']:.4f}"
    )

    print("Detection summary")
    map50 = det_metrics["map50"]
    map5095 = det_metrics["map50_95"]
    map50_txt = "None" if map50 is None else f"{map50:.4f}"
    map5095_txt = "None" if map5095 is None else f"{map5095:.4f}"
    print(
        f"  mAP@0.50={map50_txt} | mAP@0.50:0.95={map5095_txt} "
        f"| macro_F1={det_metrics['macro_f1']:.4f} | micro_F1={det_metrics['micro_f1']:.4f}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UNet validation inference for top-5 classes")
    parser.add_argument(
        "--images-dir",
        type=str,
        default="validation/image",
        help="Validation images directory",
    )
    parser.add_argument(
        "--annos-dir",
        type=str,
        default="validation/annos",
        help="Validation annotations directory",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="trained_models/kaggle/working/Runs/unet/best_model.pth",
        help="Path to UNet checkpoint",
    )
    parser.add_argument(
        "--label-mapping",
        type=str,
        default=None,
        help="Optional path to label_mapping.json (default: alongside checkpoint)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="trained_models/kaggle/working/Runs/unet/inference_validation",
        help="Output directory for metrics/artifacts",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Inference image size (default: from label_mapping cfg.img_size or 384)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto | cuda | cpu | cuda:0",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.5,
        help="Threshold for detection-style binary decisions",
    )
    parser.add_argument(
        "--min-component-pixels",
        type=int,
        default=20,
        help="Minimum connected-component size (pixels) for predicted detections",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap for quick debug runs",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=250,
        help="Progress print interval in images",
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow fallback SmallUNet when segmentation_models_pytorch is unavailable (debug only)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_inference(args)


if __name__ == "__main__":
    main()
