#!/usr/bin/env python3
"""
Convert a CSV of keypoints into COCO keypoints JSON.

Expected CSV columns:
- index, path_to_img, kp1x, kp1y, kp2x, kp2y, ... (any number of kps)
"""

import argparse
import csv
import json
import math
import os
import re
from typing import List, Tuple, Dict, Any

try:
    from PIL import Image
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False


def find_keypoint_columns(headers: List[str]) -> List[Tuple[str, str, int]]:
    """
    Find pairs like (kp1x, kp1y), returning list of (x_col, y_col, kp_index starting at 1).
    """
    # Map like {"kp1x": 1, "kp1y": 1, "kp2x": 2, ...}
    kp_map = {}
    pattern = re.compile(r"^kp(\d+)(x|y)$", re.IGNORECASE)
    for h in headers:
        m = pattern.match(h.strip())
        if m:
            idx = int(m.group(1))
            axis = m.group(2).lower()
            kp_map.setdefault(idx, {})[axis] = h

    # Sort by index and ensure both x and y present
    pairs = []
    for idx in sorted(kp_map.keys()):
        cols = kp_map[idx]
        if "x" in cols and "y" in cols:
            pairs.append((cols["x"], cols["y"], idx))
    return pairs


def read_image_size(path: str) -> Tuple[int, int]:
    """
    Return (width, height) for image. If not available, return (0, 0).
    """
    if PIL_AVAILABLE:
        try:
            with Image.open(path) as im:
                return im.width, im.height
        except Exception:
            return 0, 0
    return 0, 0


def safe_float(val: str) -> float:
    try:
        if val is None or val == "":
            return float("nan")
        return float(val)
    except Exception:
        return float("nan")


def compute_bbox_from_keypoints(kps_xyv: List[float], pad: float = 1.0) -> Tuple[float, float, float, float]:
    """
    Given flattened [x1, y1, v1, x2, y2, v2, ...], compute a tight bbox (x, y, w, h).
    Ignore points with v == 0 (unlabeled).
    """
    xs, ys = [], []
    for i in range(0, len(kps_xyv), 3):
        x, y, v = kps_xyv[i], kps_xyv[i + 1], kps_xyv[i + 2]
        if v > 0 and not (math.isnan(x) or math.isnan(y)):
            xs.append(x)
            ys.append(y)

    if not xs or not ys:
        return (0.0, 0.0, 0.0, 0.0)

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    x = xmin - pad
    y = ymin - pad
    w = (xmax - xmin) + 2 * pad
    h = (ymax - ymin) + 2 * pad
    return (float(x), float(y), float(w), float(h))


def main():
    ap = argparse.ArgumentParser(description="Convert keypoint CSV to COCO keypoints JSON.")
    ap.add_argument("--csv", required=True, help="Path to the input CSV file.")
    ap.add_argument("--out", required=True, help="Path to write COCO JSON.")
    ap.add_argument("--category-name", default="object", help="Category name for the annotations.")
    ap.add_argument("--category-id", type=int, default=1, help="Category ID for the annotations.")
    ap.add_argument("--visibility", type=int, default=2, choices=[0, 1, 2],
                    help="Default visibility flag v for labeled points (0,1,2). Default 2.")
    ap.add_argument("--no-image-size", action="store_true",
                    help="Do not attempt to read image sizes (width/height).")
    ap.add_argument("--kp-names", nargs="*", default=None,
                    help="Optional custom keypoint names list (e.g., kp1 kp2 ...). If not provided, auto-generate.")
    args = ap.parse_args()

    images = []
    annotations = []
    categories = []

    # Read CSV
    with open(args.csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        if "path_to_img" not in headers:
            raise ValueError('CSV must contain a "path_to_img" column.')

        # Detect keypoints
        kp_cols = find_keypoint_columns(headers)
        if not kp_cols:
            raise ValueError("No keypoint columns detected (expected kp1x,kp1y, kp2x,kp2y, ...).")

        # Build keypoint names
        num_kps = len(kp_cols)
        if args.kp_names:
            if len(args.kp_names) != num_kps:
                raise ValueError(f"--kp-names length ({len(args.kp_names)}) != detected keypoints ({num_kps}).")
            kp_names = args.kp_names
        else:
            kp_names = [f"kp{i}" for _, _, i in kp_cols]  # kp1, kp2, ...

        categories.append({
            "id": args.category_id,
            "name": args.category_name,
            "supercategory": "none",
            "keypoints": kp_names,
            "skeleton": []  # fill if you have edges between keypoints
        })

        ann_id = 0
        img_id = 0

        for row in reader:
            img_path = row["path_to_img"]
            width, height = read_image_size(img_path)

            images.append({
                "id": img_id,
                "file_name": img_path,
                "width": width,
                "height": height
            })

            # Flatten keypoints as [x1, y1, v1, x2, y2, v2, ...]
            keypoints = []
            num_keypoints_present = 0
            for x_col, y_col, _kp_idx in kp_cols:
                x = safe_float(row.get(x_col))
                y = safe_float(row.get(y_col))

                if math.isnan(x) or math.isnan(y):
                    # Not labeled
                    keypoints.extend([0.0, 0.0, 0])
                else:
                    v = args.visibility  # default visibility for labeled points
                    keypoints.extend([float(x), float(y), v])
                    if v > 0:
                        num_keypoints_present += 1

            bbox = compute_bbox_from_keypoints(keypoints)
            area = bbox[2] * bbox[3] if bbox[2] > 0 and bbox[3] > 0 else 0.0

            segmentation = []
            x, y, w, h = bbox
            if w > 0 and h > 0:
                x2, y2 = x + w, y + h
                segmentation = [[x, y, x2, y, x2, y2, x, y2]]
            else:
                # fallback to tiny rect
                x2, y2 = x + 1.0, y + 1.0
                segmentation = [[x, y, x2, y, x2, y2, x, y2]]

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": args.category_id,
                "iscrowd": 0,
                "keypoints": keypoints,
                "num_keypoints": num_keypoints_present,
                "bbox": list(bbox),
                "area": area,
                "segmentation": segmentation
            })

            ann_id += 1
            img_id += 1

    coco = {
        "info": {
            "description": "Converted from CSV to COCO keypoints",
            "version": "1.0",
            "year": 2025
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as wf:
        json.dump(coco, wf, indent=2)
    print(f"Wrote COCO keypoints JSON with {len(images)} images, {len(annotations)} annotations, "
          f"{len(categories)} categories to {args.out}")


if __name__ == "__main__":
    main()
