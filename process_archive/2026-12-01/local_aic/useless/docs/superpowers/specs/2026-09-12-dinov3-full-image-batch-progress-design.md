# DINOv3 Full-Image Batched Evaluation Design

## Goal

Replace the interrupted 512-resize sliding-window evaluation with direct 1024x1024 full-image inference, batch four original images per model forward, and expose live Fold0 progress and running metrics.

## Confirmed protocol

- Input images and masks are the fixed AIC Fold0 set of 1399 1024x1024 pairs.
- Each original image is normalized with ImageNet mean/std without resize or crop.
- The DINOv3 ViT-L/16 plus official DINO.txt text head remains frozen and runs under `torch.inference_mode()`.
- The eight class names and all 80 official text templates remain unchanged; text features are encoded once.
- Original-image batch size defaults to 4 and is configurable with `--batch-size` for smoke diagnostics.
- Patch logits are bilinearly restored to 1024x1024 and scored by the existing official `common.metrics` implementation. Official ID 0 remains ignored.
- No training, backward pass, optimizer, TTA, ensemble, Test1 inference, or AIC-derived prototype is allowed.

## Runtime visibility

The evaluator prints flushed phase markers before preflight/hash verification, model loading, text encoding, and image inference. During image inference a `tqdm` bar counts original images and shows the current accumulated official mIoU, pixel accuracy, throughput, and peak allocated GPU memory. Every 50 processed images and at completion, a compact eight-class accumulated IoU line is emitted without corrupting the progress bar.

## Batched execution

The evaluator manually groups consecutive dataset indices into batches so the existing PIL-backed dataset does not require a multiprocessing DataLoader. It transforms and stacks RGB images as `[B, 3, 1024, 1024]`, performs one DINO.txt image forward, produces `[B, 8, 64, 64]` cosine logits, upsamples the batch to `[B, 8, 1024, 1024]`, and updates per-image and cumulative metrics. The final short batch may contain fewer than four images.

No automatic OOM fallback is used because silently changing the batch protocol makes runtime comparisons ambiguous. The 8-image smoke test must establish whether batch 4 fits the 32 GB RTX 4080 SUPER; if it fails, rerun explicitly with batch 2.

## Outputs and preservation

- Preserve the interrupted `dinov3_vitl16_zero_v1` directory unchanged.
- Formal output is fixed to `dinov3_vitl16_zero_v2_full1024_b4`.
- Smoke output names include the limit, input protocol, and batch size so batch experiments cannot overwrite one another.
- `resolved_config.yaml`, `runtime.json`, model metadata, and the Markdown report record full-image 1024 input and the effective batch size.

## Verification

- CPU tests prove the transform preserves 1024x1024 geometry, batched full-image prediction preserves the batch dimension, final partial batches are generated correctly, output paths are versioned, and running progress values come from the cumulative confusion matrix.
- Existing CPU safety, mapping, metrics, and preflight tests remain green.
- Server smoke evaluates 8 images with batch 4, verifies finite `[B, 8, 1024, 1024]` restored logits, output artifacts, snapshots, throughput, and peak VRAM before a formal run is started.
