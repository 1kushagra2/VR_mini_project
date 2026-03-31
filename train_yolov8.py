"""
train_yolov8.py
===============
Prepare YOLO labels from DeepFashion2-style annotations and train YOLOv8.

Expected dataset layout:
new_dataset_use/
  train/
    images/
    annotations/
  val/
    images/
    annotations/
  test/
    images/
    annotations/

This script:
1) Converts split annotations JSON -> YOLO txt labels
2) Writes dataset YAML
3) Trains YOLOv8 and evaluates on test split
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from PIL import Image


CATEGORY_MAP: Dict[str, int] = {
    "long sleeve top": 0,
    "short sleeve top": 1,
    "shorts": 2,
    "skirt": 3,
    "trousers": 4,
}

DEEPFASHION2_ID_TO_NAME: Dict[int, str] = {
    1: "short sleeve top",
    2: "long sleeve top",
    3: "short sleeve outwear",
    4: "long sleeve outwear",
    5: "vest",
    6: "sling",
    7: "shorts",
    8: "trousers",
    9: "skirt",
    10: "short sleeve dress",
    11: "long sleeve dress",
    12: "vest dress",
    13: "sling dress",
}

SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def normalize_category_name(raw: object) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    name = raw.strip().lower().replace("_", " ")
    name = " ".join(name.split())
    return name or None


def find_image_for_stem(images_dir: Path, stem: str) -> Optional[Path]:
    for ext in SUPPORTED_IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def iter_annotation_items(data: dict) -> Iterable[Tuple[str, List[float]]]:
    item_keys = sorted(
        [k for k in data.keys() if k.startswith("item")],
        key=lambda x: int(x[4:]) if x[4:].isdigit() else 9999,
    )

    for key in item_keys:
        item = data.get(key)
        if not isinstance(item, dict):
            continue

        category_name = normalize_category_name(item.get("category_name"))
        if category_name is None:
            cat_id = item.get("category_id")
            try:
                category_name = DEEPFASHION2_ID_TO_NAME.get(int(cat_id))
            except (TypeError, ValueError):
                category_name = None

        if category_name not in CATEGORY_MAP:
            continue

        bbox = item.get("bounding_box")
        if not isinstance(bbox, list) or len(bbox) < 4:
            continue

        try:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        except (TypeError, ValueError):
            continue

        yield category_name, [x1, y1, x2, y2]


def bbox_to_yolo(box: List[float], width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    x1, y1, x2, y2 = box
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))

    x1 = max(0.0, min(x1, float(width - 1)))
    x2 = max(0.0, min(x2, float(width)))
    y1 = max(0.0, min(y1, float(height - 1)))
    y2 = max(0.0, min(y2, float(height)))

    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1.0 or bh <= 1.0:
        return None

    cx = (x1 + x2) / 2.0 / float(width)
    cy = (y1 + y2) / 2.0 / float(height)
    nw = bw / float(width)
    nh = bh / float(height)
    return cx, cy, nw, nh


def prepare_split(dataset_root: Path, split: str, overwrite_labels: bool) -> Dict[str, int]:
    split_dir = dataset_root / split
    images_dir = split_dir / "images"
    ann_dir = split_dir / "annotations"
    labels_dir = split_dir / "labels"

    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"Missing annotations directory: {ann_dir}")

    if overwrite_labels and labels_dir.exists():
        shutil.rmtree(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "json_files": 0,
        "images_found": 0,
        "labels_written": 0,
        "objects_written": 0,
        "missing_images": 0,
        "invalid_json": 0,
        "empty_labels": 0,
    }

    for ann_path in sorted(ann_dir.glob("*.json")):
        stats["json_files"] += 1
        stem = ann_path.stem

        image_path = find_image_for_stem(images_dir, stem)
        if image_path is None:
            stats["missing_images"] += 1
            continue

        stats["images_found"] += 1

        try:
            data = json.loads(ann_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            stats["invalid_json"] += 1
            continue

        if not isinstance(data, dict):
            stats["invalid_json"] += 1
            continue

        with Image.open(image_path) as img:
            width, height = img.size

        lines: List[str] = []
        for cat_name, bbox in iter_annotation_items(data):
            yolo_box = bbox_to_yolo(bbox, width, height)
            if yolo_box is None:
                continue
            cls_id = CATEGORY_MAP[cat_name]
            cx, cy, bw, bh = yolo_box
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        label_path = labels_dir / f"{stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")

        stats["labels_written"] += 1
        stats["objects_written"] += len(lines)
        if len(lines) == 0:
            stats["empty_labels"] += 1

    return stats


def write_dataset_yaml(dataset_root: Path, yaml_path: Path) -> None:
    class_names = [name for name, _idx in sorted(CATEGORY_MAP.items(), key=lambda x: x[1])]

    lines = [
        "# Auto-generated for YOLOv8",
        f"path: {dataset_root.resolve().as_posix()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for i, name in enumerate(class_names):
        lines.append(f'  {i}: "{name}"')

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_dataset(dataset_root: Path, overwrite_labels: bool, yaml_path: Path) -> None:
    print(f"[INFO] Preparing YOLO dataset from: {dataset_root.resolve()}")
    for split in ("train", "val", "test"):
        s = prepare_split(dataset_root, split, overwrite_labels)
        print(
            f"[OK] {split:<5} "
            f"json={s['json_files']:,} images={s['images_found']:,} "
            f"labels={s['labels_written']:,} objects={s['objects_written']:,} "
            f"empty_labels={s['empty_labels']:,} missing_images={s['missing_images']:,} "
            f"invalid_json={s['invalid_json']:,}"
        )

    write_dataset_yaml(dataset_root, yaml_path)
    print(f"[OK] dataset yaml written: {yaml_path.resolve()}")


def run_training(args: argparse.Namespace, yaml_path: Path) -> None:
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError(
            "Ultralytics is not installed. Install with: pip install ultralytics"
        ) from e

    print("\n[INFO] Starting YOLOv8 training")
    print(f"[INFO] weights={args.weights} device={args.device} imgsz={args.imgsz} batch={args.batch}")

    model = YOLO(args.weights)
    train_results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        lr0=args.lr0,
        cache=args.cache,
        pretrained=True,
        verbose=True,
    )

    print("\n[INFO] Evaluating best checkpoint on val split")
    val_metrics = model.val(data=str(yaml_path), split="val", imgsz=args.imgsz, device=args.device)

    print("\n[INFO] Evaluating best checkpoint on test split")
    test_metrics = model.val(data=str(yaml_path), split="test", imgsz=args.imgsz, device=args.device)

    summary = {
        "weights": args.weights,
        "dataset_yaml": str(yaml_path.resolve()),
        "device": str(args.device),
        "train_run": getattr(train_results, "save_dir", None),
        "val_metrics": getattr(val_metrics, "results_dict", {}),
        "test_metrics": getattr(test_metrics, "results_dict", {}),
    }

    out_json = Path(args.project) / args.name / "summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Summary saved: {out_json.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on local DeepFashion-style dataset.")
    parser.add_argument("--dataset_root", default="new_dataset_use", help="Root folder with train/val/test subfolders")
    parser.add_argument("--yaml_path", default="Runs/yolov8/dataset.yaml", help="Path to write dataset YAML")
    parser.add_argument("--overwrite_labels", action="store_true", help="Delete existing split label folders before regeneration")
    parser.add_argument("--prepare_only", action="store_true", help="Only prepare labels + dataset YAML, skip training")

    # YOLO training args
    parser.add_argument("--weights", default="yolov8m.pt", help="YOLOv8 weights, e.g. yolov8n.pt/yolov8s.pt/yolov8m.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0", help="GPU id (e.g., 0) or cpu")
    parser.add_argument("--project", default="Runs/yolov8")
    parser.add_argument("--name", default="fashion_top5")
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--cache", default="disk", help="Use 'disk', 'ram', or False")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    yaml_path = Path(args.yaml_path)

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root.resolve()}")

    prepare_dataset(dataset_root, args.overwrite_labels, yaml_path)

    if args.prepare_only:
        print("[DONE] Preparation complete. Training skipped (--prepare_only).")
        return

    run_training(args, yaml_path)
    print("[DONE] YOLOv8 training pipeline complete.")


if __name__ == "__main__":
    main()
