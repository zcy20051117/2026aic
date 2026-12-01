"""Process approved training-scene shortlist locally, preserving original data."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .low_quality_preview import ROOT, comparison, degrade_image, image_metrics


def build_jobs(rows: list[dict], train_names: set[str]) -> list[dict]:
    jobs = []
    seen_names = set()
    seen_ranks = set()
    group_counts = {"agricultural": 0, "barren": 0}
    for row in rows:
        name = row["name"]
        group = row["group"]
        if name not in train_names:
            raise ValueError(f"image outside training fold: {name}")
        if group in group_counts:
            group_counts[group] += 1
        rank = int(row.get("rank") or group_counts.get(group, 0))
        if group not in ("agricultural", "barren") or rank < 1:
            raise ValueError(f"invalid group or rank: {group}, {rank}")
        if name in seen_names or (group, rank) in seen_ranks:
            raise ValueError(f"duplicate image or rank: {name}")
        seen_names.add(name)
        seen_ranks.add((group, rank))
        severity = "heavy"
        jobs.append({**row, "rank": rank, "severity": severity,
                     "output_name": f"{group}_{Path(name).stem}_{severity}.png"})
    return jobs


def write_contact_sheet(jobs: list[dict], image_dir: Path, output: Path) -> None:
    canvas = np.full((((len(jobs) + 4) // 5) * 230, 5 * 400, 3),
                     245, dtype=np.uint8)
    for index, job in enumerate(jobs):
        original = cv2.imread(str(image_dir / job["name"]), cv2.IMREAD_REDUCED_COLOR_4)
        processed = cv2.imread(str(output.parent / "images" / job["output_name"]),
                               cv2.IMREAD_REDUCED_COLOR_4)
        if original is None or processed is None:
            raise ValueError(f"missing contact-sheet image: {job['name']}")
        pair = np.concatenate((cv2.resize(original, (200, 200)),
                               cv2.resize(processed, (200, 200))), axis=1)
        row, col = divmod(index, 5)
        y, x = row * 230, col * 400
        canvas[y:y + 200, x:x + 400] = pair
        caption = f"{job['group']} #{job['rank']:02d} {job['name']} {job['severity']}"
        cv2.putText(canvas, caption, (x + 5, y + 221), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (30, 30, 30), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise OSError(f"failed to save {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shortlist", type=Path,
                        default=ROOT / "dataset/scene_shortlist_v1/all_candidates.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "dataset/scene_processed_all_v1")
    parser.add_argument("--profile", choices=("v1", "v2"), default="v2")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    with args.shortlist.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    train_names = set((ROOT / "splits/v1/train.txt").read_text(
        encoding="utf-8-sig").splitlines())
    val_names = set((ROOT / "splits/v1/val.txt").read_text(
        encoding="utf-8-sig").splitlines())
    jobs = build_jobs(rows, train_names)
    if not jobs:
        raise ValueError("candidate list is empty")
    if any(job["name"] in val_names for job in jobs):
        raise ValueError("validation image appeared in shortlist")

    source_dir = ROOT / "dataset/train/train/images"
    mask_dir = ROOT / "dataset/train/train/masks"
    for job in jobs:
        if not (source_dir / job["name"]).is_file() or not (mask_dir / job["name"]).is_file():
            raise FileNotFoundError(f"missing training image or mask: {job['name']}")
    (output / "images").mkdir(parents=True)
    (output / "comparisons").mkdir()

    manifest_rows = []
    for index, job in enumerate(jobs, 1):
        original = cv2.imread(str(source_dir / job["name"]), cv2.IMREAD_COLOR)
        if original is None or original.shape != (1024, 1024, 3):
            raise ValueError(f"unexpected source image: {job['name']}")
        seed = int.from_bytes(hashlib.sha256(job["name"].encode("ascii")).digest()[:8], "big")
        processed = degrade_image(original, job["severity"], seed, profile=args.profile)
        image_file = output / "images" / job["output_name"]
        comparison_file = output / "comparisons" / f"{Path(job['output_name']).stem}.jpg"
        if not cv2.imwrite(str(image_file), processed):
            raise OSError(f"failed to save {image_file}")
        caption = f"{job['group']} #{job['rank']:02d} {job['name']} {job['severity']}"
        if not cv2.imwrite(str(comparison_file), comparison(original, processed, caption),
                           [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f"failed to save {comparison_file}")
        before, after = image_metrics(original), image_metrics(processed)
        manifest_rows.append({"source_name": job["name"], "group": job["group"],
                              "selection_status": job.get("status", "candidate"),
                              "rank": job["rank"], "severity": job["severity"],
                              "processed_file": str(image_file.relative_to(output)),
                              "comparison_file": str(comparison_file.relative_to(output)),
                              "source_mask": str(mask_dir / job["name"]),
                              "brightness_before": before["brightness"],
                              "brightness_after": after["brightness"],
                              "sharpness_before": before["laplacian_variance"],
                              "sharpness_after": after["laplacian_variance"]})
        if index % 20 == 0:
            print(f"processed {index}/{len(jobs)}", flush=True)

    for group in ("agricultural", "barren"):
        group_jobs = sorted((job for job in jobs if job["group"] == group),
                            key=lambda job: job["rank"])
        for page in range((len(group_jobs) + 24) // 25):
            write_contact_sheet(group_jobs[page * 25:(page + 1) * 25], source_dir,
                                output / f"{group}_comparison_{page + 1:02d}.jpg")

    with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    summary = {"source_shortlist": str(args.shortlist.resolve()),
               "profile": args.profile, "processed_count": len(jobs),
               "medium_count": sum(job["severity"] == "medium" for job in jobs),
               "heavy_count": sum(job["severity"] == "heavy" for job in jobs),
               "groups": {group: sum(job["group"] == group for job in jobs)
                          for group in ("agricultural", "barren")},
               "original_images_and_masks_modified": False}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
