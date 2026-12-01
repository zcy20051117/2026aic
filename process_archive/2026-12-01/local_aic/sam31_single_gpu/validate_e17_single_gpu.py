"""E17 validation on one GPU; optional explicitly untrained memory profiling."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import sys
import time

PROJECT = Path(__file__).resolve().parent
BUNDLE = PROJECT / "aic_e17_model_and_training_code"
sys.path.insert(0, str(BUNDLE / "code"))
CLASS_NAMES = ["Background", "Building", "Road", "Water", "Barren", "Vegetation", "Agricultural", "Vehicle"]
BASE_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=PROJECT/"model/sam3.1_multiplex.pt")
    p.add_argument("--adapter", type=Path, default=BUNDLE/"artifacts/checkpoint_best.pt")
    p.add_argument("--prompts-json", type=Path, default=BUNDLE/"configs/aic_sam31_prompts_final.json")
    p.add_argument("--dataset-root", type=Path, default=Path("/root"))
    p.add_argument("--val-split", type=Path, default=Path("/root/splits/v1/val.txt"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-images", type=int)
    p.add_argument("--profile-only-untrained-base", action="store_true",
                   help="Memory/shape test ONLY: explicitly initialize missing base weights; never report validation scores.")
    p.add_argument("--preflight-only", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Invalid batch size or worker count")
    if args.max_images is not None and args.max_images < 1:
        raise ValueError("max-images must be positive")
    if args.profile_only_untrained_base and (args.max_images is None or args.max_images > 16):
        raise ValueError("Untrained profiling requires --max-images between 1 and 16")
    required = [args.adapter, args.prompts_json, args.val_split]
    if not args.profile_only_untrained_base:
        required.append(args.checkpoint)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        print(json.dumps({"status": "missing_inputs", "paths": missing,
                          "note": "E17 checkpoint_best.pt contains partial trained parameters; a SAM3.1 base checkpoint is also required."}, indent=2), flush=True)
        return 2
    names = [n.strip() for n in args.val_split.read_text().splitlines() if n.strip()]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate names in validation split")
    for name in names:
        if Path(name).name != name:
            raise ValueError(f"Invalid image name: {name}")
        for sub in ("images", "masks"):
            path = args.dataset_root/"train"/sub/name
            if not path.is_file():
                raise FileNotFoundError(path)
    historic = set((BUNDLE/"configs/val.txt").read_text().splitlines())
    overlap = len(set(names)&historic)
    print(f"Validation records={len(names)}, overlap with archived E17 TRAINING set={overlap}", flush=True)
    if args.preflight_only:
        return 0
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output_dir}")
    if not args.profile_only_untrained_base:
        print("Checking SAM3.1 base checkpoint SHA256...", flush=True)
        digest = hashlib.sha256()
        with args.checkpoint.open("rb") as f:
            for block in iter(lambda: f.read(8*1024*1024), b""):
                digest.update(block)
        if digest.hexdigest() != BASE_SHA256:
            raise ValueError("Base checkpoint hash differs from the base recorded by the E17 bundle")
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from train_sam31_aic import AICSupervisedModel, load_prompts, move_batch
    from aic_closed_set import AICClosedSetLoss, new_metric_state, update_metrics, finalize_metrics
    from aic_semantic_dataset import AICSemanticDataset, aic_collate
    from sam3.model_builder import build_sam3_image_model
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    args.output_dir.mkdir(parents=True)
    report = {"mode": "UNTRAINED_BASE_MEMORY_PROFILE" if args.profile_only_untrained_base else "PRETRAINED_E17_VALIDATION",
              "batch_size": args.batch_size, "gpu": torch.cuda.get_device_name(0),
              "split": str(args.val_split), "split_count": len(names),
              "overlap_with_historical_e17_training": overlap,
              "independent_validation": overlap == 0, "adapter": str(args.adapter),
              "base_checkpoint": None if args.profile_only_untrained_base else str(args.checkpoint)}
    try:
        checkpoint = torch.load(args.adapter, map_location="cpu", weights_only=True)
        cfg = checkpoint["args"]
        print("Building model:", report["mode"], flush=True)
        base = build_sam3_image_model(device="cpu", eval_mode=True, load_from_HF=False,
                    checkpoint_path=None if args.profile_only_untrained_base else str(args.checkpoint), compile=False)
        if args.profile_only_untrained_base:
            from sam3.model.text_encoder_ve import TextTransformer
            for m in base.modules():
                if isinstance(m, TextTransformer):
                    torch.nn.init.normal_(m.positional_embedding, std=0.01)
                    if isinstance(m.text_projection, torch.nn.Parameter):
                        torch.nn.init.normal_(m.text_projection, std=m.width**-0.5)
        model = AICSupervisedModel(base, **{k: bool(cfg.get(k, False)) for k in
                    ["use_fpn_context", "use_deep_fpn_refiner", "use_direct_semantic_head", "use_highres_refiner"]})
        loaded = model.load_state_dict(checkpoint["model"], strict=False)
        if loaded.unexpected_keys:
            raise RuntimeError(f"Unexpected E17 state keys: {loaded.unexpected_keys}")
        report["e17_loaded_tensors"] = len(checkpoint["model"])
        report["base_only_state_tensors"] = len(loaded.missing_keys)
        report["checkpoint_epoch"] = checkpoint["epoch"]
        del checkpoint, base
        model = model.to("cuda").eval()
        loss_fn = AICClosedSetLoss(stage=cfg.get("loss_stage", "stage2"),
                     class_weight_profile=cfg.get("class_weight_profile", "sqrt_inv"),
                     hard_pixel_fraction=cfg.get("hard_pixel_fraction", 1.0),
                     **{k:cfg[k] for k in ["ce_weight", "dice_weight", "binary_weight", "presence_weight", "lovasz_weight", "boundary_weight"] if cfg.get(k) is not None}).to("cuda")
        ds = AICSemanticDataset(dataset_root=args.dataset_root, split_file=args.val_split,
                 prompts=load_prompts(args.prompts_json), training=False, augment=False,
                 augmentation_profile="none", max_images=args.max_images)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                  num_workers=args.num_workers, collate_fn=aic_collate, pin_memory=True)
        state = new_metric_state(device="cuda")
        loss_sums = {}; seen = 0; times = []
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with torch.inference_mode():
            bar = tqdm(loader, desc="MEMORY PROFILE (untrained base)" if args.profile_only_untrained_base else "E17 validation", dynamic_ncols=True)
            for batch in bar:
                tick = time.monotonic()
                batch = move_batch(batch, torch.device("cuda"))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, masks, presence = model(batch)
                    losses = loss_fn(logits, masks, presence, batch.aic_labels,
                                     supervised_classes=batch.aic_supervised_classes)
                if not all(torch.isfinite(x).all() for x in (logits, masks, presence, losses["loss"])):
                    raise FloatingPointError("Non-finite model outputs or loss")
                size = len(batch.aic_names)
                if not args.profile_only_untrained_base:
                    update_metrics(state, logits, batch.aic_metric_labels)
                    for key, value in losses.items():
                        if key.startswith("loss"):
                            loss_sums[key] = loss_sums.get(key, 0.0)+float(value)*size
                seen += size
                torch.cuda.synchronize(); times.append(time.monotonic()-tick)
                bar.set_postfix(images=seen, peak_GiB=f"{torch.cuda.max_memory_allocated()/1024**3:.2f}")
                del batch, logits, masks, presence, losses
        report.update(status="passed", processed_images=seen, elapsed_seconds=time.monotonic()-start,
                      batch_seconds=times, peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
                      device_total_gib=torch.cuda.get_device_properties(0).total_memory/1024**3)
        if not args.profile_only_untrained_base:
            metrics = finalize_metrics(state)
            report["metrics"] = metrics
            report["losses"] = {k:v/seen for k,v in loss_sums.items()}
            with (args.output_dir/"per_class_metrics.csv").open("w", newline="") as f:
                w=csv.writer(f); w.writerow(["class_id", "class", "IoU", "Precision", "Recall"])
                for i,name in enumerate(CLASS_NAMES,1):
                    vals=[metrics[k][str(i)] for k in ["per_class_iou", "per_class_precision", "per_class_recall"]]
                    w.writerow([i,name,*vals]); print(name, "IoU / Precision / Recall:", *[f"{v:.6f}" for v in vals], flush=True)
            np.savetxt(args.output_dir/"confusion_matrix.csv", np.asarray(metrics["confusion_matrix"]), fmt="%d", delimiter=",")
            print(f"val_loss={report['losses']['loss']:.6f} mIoU={metrics['miou']:.6f}", flush=True)
    except torch.cuda.OutOfMemoryError:
        report.update(status="oom", peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
        (args.output_dir/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report, indent=2), flush=True)
        return 3
    (args.output_dir/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
