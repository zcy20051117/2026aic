# Requirements Verification

## Competition evidence

The locally available five-page PDF `无人机低空航拍图像语义分割-2.pdf` was read on 2026-09-16.

- Page 2: source images are unified `1024x1024` patches; the training set has 6996 images; labels contain nine semantic IDs including Background and Ignore; masks are single-channel grayscale ID images.
- Page 3: the primary accuracy metric is mean intersection-over-union with Ignore excluded; only publicly available academic pretrained weights may be fine-tuned; model ensembles are prohibited; results must be reproducible.
- Page 4: extra datasets are prohibited; one model must produce the result. Prediction PNG filenames must match inputs, IDs must be in `0..8`, output must be single-channel (not RGB or palette), and resolution must remain `1024x1024`.
- Page 5: mismatched sizes/formats are invalid; training/validation code, reproducible scripts, environment, and instructions are required in later stages.

Local `Label.txt` confirms: `0 Ignore`, `1 Background`, `2 Building`, `3 Road`, `4 Water`, `5 Barren`, `6 Vegetation`, `7 Agricultural`, `8 Vehicle`.

The PDF is available locally but was not found under the inspected server project root. It is used only as rule evidence; no claim is made that a separate server copy was reread.

## Project protocol evidence

- Frozen split root: `/root/autodl-tmp/aic/splits/v1`.
- `fold_assignment.csv` SHA-256: `6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`.
- `train.txt`: 5597 rows, SHA-256 `7b86a65875cfdb0585beecb4e6ace55e9608ec5d8c4a3e8e8673e7c03a51000f`.
- `val.txt`: 1399 rows, SHA-256 `9f13f36ba314bf2ee8e2d4ccefa36b7d061334347b8ea4cf6f688a41febc78b2`.
- Server image and mask directories each contain 6996 top-level files.
- Internal mapping is official `0 -> 255` and official `1..8 -> 0..7`. Background remains a normal supervised/scored class.
- Validation accumulates one int64 `8x8` confusion matrix over all 1399 Fold0 images, then computes float64 per-class IoU and their arithmetic mean. No per-image/batch IoU averaging is accepted.

## Baseline v1 experiment choices

These are experiment settings, not competition rules: frozen DINOv3 ViT-L/16 LVD-1689M; trainable spatial/multi-scale adapter; 256-dimensional Mask2Former with 100 queries and nine actual decoder layers; no image augmentation; AdamW; BF16 mixed precision when CUDA is available; effective batch target 8; 150 epochs maximum; validation every epoch; patience 20; and no LoRA/DINO.txt/Test1/submission.
