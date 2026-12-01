#!/usr/bin/env bash
# One visible RTX 3090. Training defaults preserve the original effective batch:
# old: 4 GPUs * 1 image * 4 accumulation = 16; new: 1 GPU * 1 * 16 = 16.
export SAM31_GPU="${SAM31_GPU:-0}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
export GRAD_ACCUM="${GRAD_ACCUM:-16}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1}"
export NUM_WORKERS="${NUM_WORKERS:-2}"
export CUDA_VISIBLE_DEVICES="$SAM31_GPU"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ "$SAM31_GPU" == *,* ]]; then
  echo 'SAM31_GPU must identify exactly one GPU.' >&2
  return 1
fi
