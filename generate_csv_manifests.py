import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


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


def find_image_filename(images_dir: Path, stem: str) -> Optional[str]:
    for ext in SUPPORTED_IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate.name
    return None


def extract_categories(annotation_data: dict) -> List[Tuple[str, Optional[int]]]:
    categories: List[Tuple[str, Optional[int]]] = []

    item_keys = sorted(
        [k for k in annotation_data.keys() if k.startswith("item")],
        key=lambda x: int(x[4:]) if x[4:].isdigit() else 9999,
    )

    for key in item_keys:
        item = annotation_data.get(key)
        if not isinstance(item, dict):
            continue

        cat_name = item.get("category_name")
        cat_id_raw = item.get("category_id")
        cat_id: Optional[int] = None

        if cat_id_raw is not None:
            try:
                cat_id = int(cat_id_raw)
            except (TypeError, ValueError):
                cat_id = None

        if isinstance(cat_name, str) and cat_name.strip():
            categories.append((cat_name.strip(), cat_id))
        elif cat_id is not None:
            mapped = DEEPFASHION2_ID_TO_NAME.get(cat_id, f"category_{cat_id}")
            categories.append((mapped, cat_id))

    return categories


def build_split_rows(dataset_root: Path, split: str) -> Tuple[List[dict], dict]:
    ann_dir = dataset_root / split / "annotations"
    images_dir = dataset_root / split / "images"

    stats = {
        "split": split,
        "json_files": 0,
        "missing_images": 0,
        "invalid_json": 0,
        "no_category": 0,
        "rows": 0,
    }

    rows: List[dict] = []

    if not ann_dir.exists():
        raise FileNotFoundError(f"Missing annotations directory: {ann_dir}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")

    for ann_path in sorted(ann_dir.glob("*.json")):
        stats["json_files"] += 1
        stem = ann_path.stem

        image_filename = find_image_filename(images_dir, stem)
        if image_filename is None:
            stats["missing_images"] += 1
            continue

        try:
            data = json.loads(ann_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            stats["invalid_json"] += 1
            continue

        if not isinstance(data, dict):
            stats["invalid_json"] += 1
            continue

        categories = extract_categories(data)
        if not categories:
            stats["no_category"] += 1
            continue

        rel_image_path = (Path(split) / "images" / image_filename).as_posix()
        rel_ann_path = (Path(split) / "annotations" / ann_path.name).as_posix()

        for category_name, category_id in categories:
            rows.append(
                {
                    "image_stem": stem,
                    "image_path": rel_image_path,
                    "category_name": category_name,
                    "category_id": "" if category_id is None else category_id,
                    "annotation_path": rel_ann_path,
                }
            )

    stats["rows"] = len(rows)
    return rows, stats


def write_csv(csv_path: Path, rows: List[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_stem", "image_path", "category_name", "category_id", "annotation_path"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CSV manifests from DeepFashion2-style split folders.")
    parser.add_argument("--dataset_root", default="new_dataset_use", help="Dataset root containing train/val/test folders.")
    parser.add_argument("--output_dir", default=None, help="Output dir for CSVs. Default: <dataset_root>/annotations")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="Dataset splits to process.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir) if args.output_dir else dataset_root / "annotations"

    print(f"[INFO] dataset_root={dataset_root.resolve()}")
    print(f"[INFO] output_dir={output_dir.resolve()}")

    for split in args.splits:
        rows, stats = build_split_rows(dataset_root, split)
        csv_path = output_dir / f"{split}.csv"
        write_csv(csv_path, rows)
        print(
            f"[OK] {split}.csv rows={stats['rows']} "
            f"json_files={stats['json_files']} "
            f"missing_images={stats['missing_images']} "
            f"invalid_json={stats['invalid_json']} "
            f"no_category={stats['no_category']}"
        )

    print("[DONE] CSV manifest generation complete.")


if __name__ == "__main__":
    main()
