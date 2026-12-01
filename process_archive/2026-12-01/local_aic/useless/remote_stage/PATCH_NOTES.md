# Patch Notes

## Environment bootstrap

- The official Sa2VA project requires Python `>=3.11,<3.12`; the existing YOLO environment uses Python 3.12.3. A project-local Python 3.11.16 environment was created instead of modifying the YOLO environment.
- `releases.astral.sh` could not resolve from the AutoDL instance. The bootstrap therefore installs `uv` from reachable PyPI inside the project environment, then runs the official locked `uv sync --extra latest` workflow.
- Direct `huggingface.co:443` access timed out while `hf-mirror.com` returned the official model API. `HF_ENDPOINT` is pinned to the mirror as transport only; the model identity remains `ByteDance/Sa2VA-Qwen3-VL-4B-SAM3`, revision `3f2bec126b22761a4607eec674781c138f9f9cca`.

## GPU gate

- The current AutoDL boot mode has no GPU device. Both the existing YOLO PyTorch environment and the new Sa2VA environment report CUDA unavailable, so this is an instance-state gate rather than a Sa2VA dependency defect.
- Zero-shot inference, real loss/gradient validation, tiny-overfit, and throughput measurement remain blocked until the instance is restarted with a GPU.

## Pretrained checkpoint gate

- The pinned ByteDance composite checkpoint is 21.2 GB. The data disk currently has only 20.6 GiB free, so the guarded preparation script refuses to begin a download that could fill the disk.
- Training uses a zero-copy Qwen3-VL view over the composite snapshot and streams only SAM3/bridge weights into the official training model; this avoids creating the additional full-size converted `.pth` file suggested by the generic upstream conversion guide.
- At least 25 GiB free space is required before `scripts/prepare_pretrained.py` is run. No existing project or user data was deleted to make room.

## Ignore-safe segmentation loss

- The official `Sa2VA/projects/sa2va/models/sa2va.py` is patched to accept an optional `valid_masks` tensor alongside `g_masks`.
- `valid_masks` follows the same video-frame selection and nearest-neighbor resize path as the ground-truth mask. Ignore pixels therefore contribute exactly zero to point-sampled BCE and Dice losses.
- If `valid_masks` is absent, the original official loss path is preserved. The tracked patch is stored in `patches/sa2va_valid_mask.patch` so the ignored, pinned official checkout can be reproduced.
- The same patch also preserves `valid_masks` through the official collate function and permits streaming auxiliary weights from the pinned sharded Hugging Face snapshot without duplicating it as a large `.pth` file.

## BF16 and launch safety

- The official Qwen3-VL LoRA adapter is patched so the PEFT k-bit preparation helper runs only for an actually 4-bit/8-bit model. The normal unquantized path remains BF16 and enables input gradients directly.
- Training and trainable-model validation run inside CUDA BF16 autocast. Before transfer to CUDA, the runner rejects any frozen Qwen language or visual parameter that was unexpectedly expanded to FP32.
- Formal launch requires machine-readable PASS artifacts from both tiny-overfit and validation-throughput gates. Resume also verifies model identity, pinned revisions, split hashes, and resolved configuration hashes before loading any weights or optimizer state.

## Pinned Hugging Face checkpoint loading

- Transformers 4.57 does not stage the second layer of flat relative imports used by the local SAM3 remote-code snapshot. The loader now copies all 27 vendored Python modules from the pinned snapshot into the project-local dynamic-module cache before loading; no stale cache is required.
- The composite ByteDance checkpoint stores Qwen tensors below an extra `model.` prefix inside the safetensors shards. Training now loads the pinned composite model and extracts its already-loaded Qwen module in memory, avoiding both random Qwen initialization and a duplicate rewritten checkpoint on disk.
- HF SAM3's two ConvNeXt layer-scale keys use `g_weight`; the official training tree uses `gamma`. Auxiliary streaming maps those keys explicitly and rejects every unexpected key.
- The existing `[SEG]` token is retained from the official tokenizer. Full `embed_tokens`/`lm_head` copies are not trained; only LoRA, the text bridge, and the SAM3 mask decoder remain trainable.
