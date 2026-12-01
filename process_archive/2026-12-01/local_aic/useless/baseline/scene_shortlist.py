"""Rank training scenes resembling seven approved low-quality preview examples."""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
POSITIVE_NUMBERS = {1, 2, 3, 6, 16, 17, 20}


def candidate_group(ratios: np.ndarray) -> str | None:
    agricultural = float(ratios[7]) >= 0.20
    barren = float(ratios[5]) >= 0.05
    if agricultural and (not barren or ratios[7] >= ratios[5]):
        return "agricultural"
    if barren:
        return "barren"
    return None


def feature_distance(left: dict, right: dict) -> float:
    if left["mask"].shape != right["mask"].shape or left["hist"].shape != right["hist"].shape:
        raise ValueError("feature shapes do not match")
    mask = float(np.mean(np.abs(np.sqrt(left["mask"]) - np.sqrt(right["mask"]))))
    hist = float(np.sqrt(0.5 * np.sum(
        (np.sqrt(left["hist"]) - np.sqrt(right["hist"])) ** 2)))
    brightness = min(1.0, abs(math.log((left["brightness"] + 5) /
                                        (right["brightness"] + 5))) / 2)
    sharpness = min(1.0, abs(math.log((left["sharpness"] + 50) /
                                       (right["sharpness"] + 50))) / 3)
    return 0.55 * mask + 0.25 * hist + 0.10 * brightness + 0.10 * sharpness


def diverse_top(ranked: list[dict], count: int, gap: int = 8) -> list[dict]:
    result = []
    selected_numbers = []
    for row in ranked:
        stem = Path(row["name"]).stem
        number = int(stem) if stem.isdigit() else None
        if number is not None and any(abs(number - old) < gap for old in selected_numbers):
            continue
        result.append(row)
        if number is not None:
            selected_numbers.append(number)
        if len(result) == count:
            break
    return result


def mask_ratios(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.ndim != 2:
        raise ValueError(f"missing or invalid mask: {path}")
    reduced = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_NEAREST)
    return (np.bincount(reduced.ravel(), minlength=9)[:9] / reduced.size).astype(np.float32)


def image_feature(path: Path, ratios: np.ndarray) -> dict:
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise ValueError(f"missing image: {path}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel()
    hist = (hist / max(hist.sum(), 1)).astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {"mask": ratios[1:9].copy(), "hist": hist,
            "brightness": float(gray.mean()),
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var())}


def render_sheet(rows: list[dict], images: Path, output: Path) -> None:
    width, height = 5 * 220, math.ceil(len(rows) / 5) * 242
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    for index, row in enumerate(rows):
        image = cv2.imread(str(images / row["name"]), cv2.IMREAD_REDUCED_COLOR_4)
        if image is None:
            raise ValueError(f"missing image: {row['name']}")
        thumb = cv2.resize(image, (200, 200), interpolation=cv2.INTER_AREA)
        y, x = divmod(index, 5)[0] * 242, divmod(index, 5)[1] * 220
        canvas[y:y + 200, x:x + 200] = thumb
        line1 = f"{row.get('rank', '')} {row['name']} {row.get('status', '')}"
        line2 = (f"score {row['score']:.3f}  A{row['agricultural_ratio']:.2f} "
                 f"B{row['barren_ratio']:.2f}") if "score" in row else row["group"]
        cv2.putText(canvas, line1, (x + 2, y + 217), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (x + 2, y + 237), cv2.FONT_HERSHEY_SIMPLEX,
                    0.39, (30, 30, 30), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"failed to write {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset/scene_shortlist_v1")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    images = ROOT / "dataset/train/train/images"
    masks = ROOT / "dataset/train/train/masks"
    names = [line.strip() for line in (ROOT / "splits/v1/train.txt").read_text(
        encoding="utf-8-sig").splitlines() if line.strip()]
    examples = json.loads((ROOT / "dataset/low_quality_preview_v2/manifest.json").read_text(
        encoding="utf-8"))["samples"]
    positive_names = {example["name"] for number, example in enumerate(examples, 1)
                      if number in POSITIVE_NUMBERS}
    rejected_names = {example["name"] for number, example in enumerate(examples, 1)
                      if number not in POSITIVE_NUMBERS}
    if not positive_names <= set(names) or not rejected_names <= set(names):
        raise ValueError("reference samples must belong to training fold")

    positives = {"agricultural": [], "barren": []}
    negatives = {"agricultural": [], "barren": []}
    reference_rows = []
    for number, example in enumerate(examples, 1):
        name = example["name"]
        ratios = mask_ratios(masks / name)
        feature = image_feature(images / name, ratios)
        group = example["category"] if number in POSITIVE_NUMBERS else candidate_group(ratios)
        status = "selected" if number in POSITIVE_NUMBERS else "rejected"
        reference_rows.append({"name": name, "group": group or "other", "status": status,
                               "rank": f"#{number:02d}"})
        if group in positives:
            (positives if status == "selected" else negatives)[group].append((name, feature))
    if len(positives["agricultural"]) != 4 or len(positives["barren"]) != 3:
        raise ValueError("unexpected reference group counts")

    rows = []
    for index, name in enumerate(names, 1):
        ratios = mask_ratios(masks / name)
        group = candidate_group(ratios)
        if group is not None:
            feature = image_feature(images / name, ratios)
            positive_distances = [(feature_distance(feature, ref), ref_name)
                                  for ref_name, ref in positives[group]]
            positive_distance, nearest = min(positive_distances)
            negative_distance = min((feature_distance(feature, ref)
                                     for _, ref in negatives[group]), default=1.0)
            score = positive_distance + 0.20 * max(0.0, positive_distance - negative_distance)
            rows.append({"name": name, "group": group, "score": round(score, 6),
                         "nearest_reference": nearest,
                         "agricultural_ratio": round(float(ratios[7]), 4),
                         "barren_ratio": round(float(ratios[5]), 4),
                         "brightness": round(feature["brightness"], 2),
                         "sharpness": round(feature["sharpness"], 2),
                         "status": ("selected_reference" if name in positive_names else
                                    "rejected_reference" if name in rejected_names else "candidate")})
        if index % 1000 == 0:
            print(f"scanned {index}/{len(names)} training masks", flush=True)

    rows.sort(key=lambda row: (row["score"], row["name"]))
    output.mkdir(parents=True)
    fields = ["name", "group", "score", "nearest_reference", "agricultural_ratio",
              "barren_ratio", "brightness", "sharpness", "status"]
    with (output / "all_candidates.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    selected_references = [row for row in reference_rows if row["status"] == "selected"]
    render_sheet(selected_references, images, output / "selected_7.jpg")

    review_rows = []
    for group in positives:
        ranked = [row for row in rows if row["group"] == group and row["status"] == "candidate"]
        shortlist = diverse_top(ranked, 50)
        if len(shortlist) != 50:
            raise ValueError(f"fewer than 50 diverse candidates in {group}")
        for rank, row in enumerate(shortlist, 1):
            review_rows.append({**row, "rank": rank})
        for page in range(2):
            page_rows = [{**row, "rank": f"{rank:02d}"}
                         for rank, row in enumerate(shortlist[page * 25:(page + 1) * 25],
                                                    page * 25 + 1)]
            render_sheet(page_rows, images, output / f"{group}_top_{page + 1:02d}.jpg")
    with (output / "review_top100.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["rank", *fields])
        writer.writeheader()
        writer.writerows(review_rows)
    summary = {"train_fold_count": len(names), "initial_candidate_count": len(rows),
               "agricultural_candidates": sum(row["group"] == "agricultural" for row in rows),
               "barren_candidates": sum(row["group"] == "barren" for row in rows),
               "review_count": len(review_rows), "positive_preview_numbers": sorted(POSITIVE_NUMBERS),
               "selection": "mask gate followed by visual and mask similarity to selected examples",
               "status": "for human review; no candidate images changed"}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
