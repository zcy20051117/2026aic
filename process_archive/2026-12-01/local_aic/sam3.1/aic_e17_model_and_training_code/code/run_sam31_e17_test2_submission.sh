#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/mlx_devbox/users/fansijun/playground
cd "$PROJECT_ROOT"

ADAPTER="$PROJECT_ROOT/outputs/aic_sam31_optimization/e17_pseudo_aggressive/checkpoint_best.pt"
IMAGE_DIR="$PROJECT_ROOT/data/test2/images"
OUTPUT_DIR="$PROJECT_ROOT/outputs/aic_sam31_optimization/e17_test_2_submission"
ARCHIVE_NAME=sam31_e17_test2_submission
SHARDS=4

if [[ ! -f "$ADAPTER" ]]; then
  echo "Missing E17 checkpoint: $ADAPTER" >&2
  exit 1
fi
if [[ ! -d "$IMAGE_DIR" ]]; then
  echo "Missing test2 image directory: $IMAGE_DIR" >&2
  exit 1
fi
if [[ -e "$OUTPUT_DIR" ]]; then
  echo "Refusing to overwrite existing output: $OUTPUT_DIR" >&2
  exit 1
fi

shopt -s nullglob
images=("$IMAGE_DIR"/*.png)
if [[ ${#images[@]} -ne 1300 ]]; then
  echo "Expected 1300 test2 PNGs, found ${#images[@]}" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/masks"
for ((shard = 0; shard < SHARDS; shard++)); do
  mkdir -p "$OUTPUT_DIR/input_shards/$shard"
done
for index in "${!images[@]}"; do
  shard=$((index % SHARDS))
  image=${images[$index]}
  ln -s "$image" "$OUTPUT_DIR/input_shards/$shard/${image##*/}"
done

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT_ROOT/data/aic"

pids=()
cleanup_children() {
  for pid in "${pids[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup_children INT TERM

for ((shard = 0; shard < SHARDS; shard++)); do
  CUDA_VISIBLE_DEVICES="$shard" \
    python data/aic/infer_sam31_aic_test.py \
      --adapter "$ADAPTER" \
      --image-dir "$OUTPUT_DIR/input_shards/$shard" \
      --output-dir "$OUTPUT_DIR/shard_$shard" \
      --archive-name "shard_${shard}_masks" \
      --num-workers 2 \
      >"$OUTPUT_DIR/logs/shard_$shard.log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
trap - INT TERM
if [[ $failed -ne 0 ]]; then
  echo "At least one inference shard failed; inspect $OUTPUT_DIR/logs" >&2
  exit 1
fi

for ((shard = 0; shard < SHARDS; shard++)); do
  shard_masks=("$OUTPUT_DIR/shard_$shard/masks/"*.png)
  if [[ ${#shard_masks[@]} -ne 325 ]]; then
    echo "Shard $shard produced ${#shard_masks[@]} masks, expected 325" >&2
    exit 1
  fi
  mv "${shard_masks[@]}" "$OUTPUT_DIR/masks/"
done

rm -rf "$OUTPUT_DIR/input_shards"
for ((shard = 0; shard < SHARDS; shard++)); do
  rm -rf "$OUTPUT_DIR/shard_$shard"
done

CUDA_VISIBLE_DEVICES=0 \
  python data/aic/infer_sam31_aic_test.py \
    --adapter "$ADAPTER" \
    --image-dir "$IMAGE_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --archive-name "$ARCHIVE_NAME" \
    --resume \
    --num-workers 2
