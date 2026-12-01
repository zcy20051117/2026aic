# Sa2VA-Qwen3-VL-4B-SAM3 Baseline V1

This project implements the reviewed positive-only AIC semantic-segmentation baseline on the pinned ByteDance Sa2VA source and model revision. It never reads Test1 and never writes to the protected `train`, `test_1`, `splits`, `code`, or `backups` trees.

## Current gates

- CPU unit/integration tests: implemented.
- Dataset sanity gate: PASS on 16 deterministic training samples; source hashes and mtimes unchanged.
- GPU-dependent gates: BLOCKED because the instance was booted without a GPU.
- Pretrained checkpoint: BLOCKED because the 21.2 GB snapshot needs at least 25 GiB free, while 20.6 GiB was available at preflight.
- Formal training has not been launched.

## After switching to a GPU instance and providing disk space

```bash
cd /root/autodl-tmp/aic/code2/sa2va_qwen3vl4b_sam3_v1
source env.sh
python scripts/prepare_pretrained.py
python scripts/run_zero_shot.py --count 32 --seed 42 --all-prompts
python scripts/check_loss_and_gradients.py --config configs/sa2va_aic_v1.py
python scripts/run_tiny_overfit.py --images 64 --epochs 3
python scripts/measure_validation_throughput.py --images 64 --all-prompts
```

Only after those gates pass, launch the formal maximum-eight-epoch run:

```bash
bash scripts/run_formal.sh
```

Resume an interrupted formal run with:

```bash
bash scripts/resume_formal.sh
```

Attach with `tmux attach -t aic_sa2va_v1`; the log is `runs/formal_v1/train.log`. Existing formal artifacts are never silently overwritten. `run_formal.sh --archive-existing` explicitly moves an old run into a timestamped project-local archive before starting a new one.

The 32-image zero-shot result is an engineering diagnostic only. Formal selection uses the full 1399-image Fold0 mIoU after each epoch. Prediction fusion is fixed: raw logits are sigmoided exactly once, seven prompt probabilities use a global 0.5 threshold, below-threshold pixels become Background ID 1, otherwise the maximum prompt maps to IDs 2–8, and Ignore ID 0 is never predicted.
