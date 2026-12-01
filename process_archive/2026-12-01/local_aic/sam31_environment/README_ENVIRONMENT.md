# SAM3.1 environment and E17 reproduction inventory

Project: `/root/autodl-tmp/aic/code4/sam3.1`

## Activate

```bash
cd /root/autodl-tmp/aic/code4/sam3.1
source env.sh
python check_environment.py
```

`.venv` uses Python 3.12.3 with `--system-site-packages`: it reuses the existing
PyTorch 2.8.0+cu128 / torchvision 0.23.0+cu128 / Triton 3.4.0 installation.
New dependencies and NumPy 1.26.4 are installed inside `.venv`; the base NumPy
and DINO environments are not changed. This environment depends on the host
`/root/miniconda3` installation and is not a self-contained portable bundle.

`sam3-main` is copied from `D:/aic/sam3.1/sam3-main` and installed editable.
Source archive SHA256:
`9e390af13c7f381bb20830f2c2259f2441b55de52ec4bc72a9d629e0d617ff98`.

The installation script is `setup_environment.sh`. Installation log:
`logs/environment_install.log`. Resolved packages: `requirements.lock.txt`.
Machine-readable environment checks: `logs/environment_check.json`.

Verified on 2026-10-26: pip check passes; SAM image and training modules import;
CUDA BF16 matrix multiplication and torchvision ROIAlign forward/backward pass;
the image model runs image/text-prompt inference with finite logits, masks and
boxes. The synthetic model smoke peaked at 5089.62 MiB allocated GPU memory.
Both archived E17 training and inference entry points pass `--help` import
checks. This is not a pretrained E17 end-to-end prediction or training test.
The host NumPy remains 2.3.2, torch 2.8.0+cu128 and torchvision 0.23.0+cu128.
The project venv occupies approximately 597 MiB, excluding shared packages.

## Runtime checks and limits

```bash
python check_environment.py --model-smoke
```

Without `--checkpoint`, the model test uses randomly initialized weights and
only verifies the image model's execution; it does not verify model accuracy or
successful pretrained checkpoint loading. It never downloads weights.
Once the base checkpoint is supplied, test with
`--checkpoint /absolute/path/to/sam3.1_multiplex.pt`.

FlashAttention 3, cc_torch, torchcodec and decord are optional and are not installed.
The published decord 0.6.0 wheel has a Python 3.6 internal compatibility tag;
it was removed from this Python 3.12 image-task environment after pip check.
The image
model uses the standard attention path. SAM3.1 multiplex video inference is
not covered by the image smoke test; on this RTX 3090, use the non-FA3 path
(`use_fa3=False`) and validate the video workload separately.

The synthetic smoke test explicitly initializes the two TextTransformer
parameters that the source otherwise leaves as `torch.empty` for checkpoint
loading. This applies only when no checkpoint is provided and does not modify
the SAM source or any saved weights.

## What is present

- E17 code, prompt configuration, training arguments, logs and historical
  submission: `aic_e17_model_and_training_code/`.
- E17 partial model checkpoint:
  `aic_e17_model_and_training_code/artifacts/checkpoint_best.pt`.
  The bundle's SHA256 checks pass. The checkpoint contains 497 state tensors,
  including trained backbone layers and added heads; it does not contain a
  complete pretrained model or optimizer state.
- All 1399 images and masks referenced by the bundled split are present under
  `/root/train/images` and `/root/train/masks`.
- All pseudo-label source images are present: 499 Test1 images under
  `/root/test_1/images` and 1297 Test2 images under
  `/root/test_2/test_2/images` (the latter folder contains all 1300 Test2 images).
- `/root/test_3/images` contains 3594 images.

## Missing for E17 inference

Update 2026-10-26: the SAM3.1 base checkpoint is now present at
`model/sam3.1_multiplex.pt`, and its SHA256 has been verified against the bundle:
`0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`.

E17 inference requires loading this base first, then the provided E17 partial
checkpoint. The existing `checkpoint_best.pt` cannot replace the base file.
Prompts must point to the bundled `configs/aic_sam31_prompts_final.json`.
Real-weight image inference smoke tests passed at batch sizes 1, 2 and 4;
batch 4 peaked at 14.88 GiB allocated / 16.19 GiB reserved on the RTX 3090.
See `README_SINGLE_GPU.md` for the test3 entry point.

## Additional items missing for reproducing the original E17 training run

1. E09 initialization checkpoint `checkpoint_calibrated.pt`.
   Expected SHA256 from the bundle:
   `63ac591c6a79ea7243b97d06e7145029ce806de4d68f5c427b9aa8c3787df765`.
2. The exact 1796 high-confidence pseudo masks listed in
   `configs/train_manifest.jsonl`: 499 Test1 and 1297 Test2 masks. The manifest
   is present, but its mask files were not found. The README's statement that
   only Test1 is involved is incomplete; the manifest itself includes Test2.
   The original pseudo masks use IDs 1..8 and 255 for ignored pixels. A final
   submission ZIP is not a substitute for these confidence-filtered labels.
3. Launcher path adaptation. The archived shell scripts use the original
   `/mlx_devbox/users/fansijun/playground` layout and four GPUs. This server has
   one RTX 3090. Their paths, GPU process count, batch/accumulation and schedule
   must be deliberately adapted before starting any new training run.
4. The original optimizer/scheduler state is absent (`--no-save-optimizer` was
   used). The E17 weights can initialize a new run after supplying the base,
   but cannot restore the original optimizer state for exact continuation.

No training or full-dataset inference is started by this environment setup.

## Validation caveat in the supplied experiment

The original launcher uses the same `configs/val.txt` set of 1399 images for
both training and validation. It contains all 1368 images in the current DINO
validation split. The reported E17 local mIoU of about 0.80193 is therefore not
an independent generalization estimate. A fresh experiment should use a
proper independent validation split; that would be a changed experiment,
not an exact replay of the archived E17 run.

Re-run the read-only inventory with `python audit_reproduction.py`; results
are saved to `logs/reproduction_audit.json`.
