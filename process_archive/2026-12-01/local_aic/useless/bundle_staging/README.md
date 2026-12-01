# DINOv3 ViT-L + Mask2Former V4 deployment bundle

This is an isolated copy of `barren_clean_hard_v4` from the source server. The
original project is not changed. It includes the ViT-L/16 pretrained `.pth`,
the DINOv3 Python source, V4 train/evaluate/predict code, split lists, and a
version-pinned `requirements.txt`. It does **not** include training images,
masks, processed hard images, or a trained Mask2Former checkpoint.

The copied `project/configs/baseline_v1.yaml`, `project/env.sh`, and
`project/scripts/launch_formal.sh` are original source snapshots with old
absolute paths. Use the bundle's top-level scripts below; they generate
`project/configs/portable_runtime.yaml` for the destination server without
changing the source configuration or training hyperparameters.

## Target requirements

- Linux x86_64, Python 3.12, internet access for installing pip packages.
- NVIDIA GPU/driver compatible with the pinned PyTorch 2.8.0 CUDA 12.8 wheel.
- For training/validation, external data layout under `AIC_DATA_ROOT`:
  `train/images`, `train/masks`, and `trainadd`.
- The split lists are supplied in `splits/` and are checked by the training
  code. Keep this directory with the bundle.

## Install and verify

```bash
cd /path/to/barren_clean_hard_v4_bundle
bash install.sh
AIC_DATA_ROOT=/path/to/aic bash verify.sh
```

If the data is at `/root/autodl-tmp/aic`, `AIC_DATA_ROOT` may be omitted.
`verify.sh` runs unit tests and import/path checks; it does not start training
or allocate the full model on GPU.

## Train and test

```bash
AIC_DATA_ROOT=/path/to/aic bash run_train.sh
AIC_DATA_ROOT=/path/to/aic bash run_evaluate.sh
AIC_DATA_ROOT=/path/to/aic bash run_predict.sh \
  project/outputs/dinov3_vitl16_m2f_barren_clean_hard_v4/checkpoints/best.pth \
  /path/to/test_images
```

`run_train.sh` forwards optional training CLI arguments such as
`--end-epoch 10`. To resume, pass `--resume` with the checkpoint path.
`run_evaluate.sh` accepts optional checkpoint and output-directory paths.
`run_predict.sh` accepts checkpoint, test-image directory, and optional
output-directory paths. Prediction writes PNG masks and a sibling `.zip`
containing flat PNG filenames. Outputs must remain under `project/outputs/`
because the V4 project enforces its own output boundary.

The default V4 settings are retained: frozen DINOv3 ViT-L/16 backbone,
trainable adapter and Mask2Former, Barren semantic weight 1.5, physical and
effective batch size 3, up to 50 epochs, tqdm for training/validation, and
train/validation losses in the epoch metrics. Moving the bundle after a
checkpoint has been created changes the absolute-path-based config hash and
can prevent loading that checkpoint. Choose its final location before
training.

Verify downloaded bundle integrity with `sha256sum -c SHA256SUMS` before
installation. The DINOv3 upstream license is in `third_party/LICENSE.md`.
