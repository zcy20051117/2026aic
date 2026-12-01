# SAM3 Fold0 Zero-shot v1 Design

## Objective

Build a reproducible, strictly zero-shot SAM3 semantic-segmentation evaluation
on the fixed AIC Fold0 validation set (1,399 images).  The experiment uses
only the `Justin331/sam3` Hugging Face snapshot and no training, tuning,
external data, Test1 inference, or modification of the frozen AIC/YOLO assets.

## Boundaries

- Download the complete `Justin331/sam3` `main` snapshot into
  `/root/autodl-tmp/aic/code2/models/sam3_justin331_main` and record its
  resolved commit and SHA-256 inventory.
- All new source and results live under `/root/autodl-tmp/aic/code2/zero`.
- Reuse `code/common/metrics.py` as the evaluator source without changing its
  formulas.  GT ID 0 is ignored; predictions are exclusively IDs 1..8.
- Use the exact frozen prompt order: background, building, road, water,
  barren land, vegetation, agricultural land, vehicle.  Internal indices 0..7
  map to official prediction IDs 1..8 by adding one.
- Process the model's own processor and post-processing as discovered from the
  downloaded snapshot.  Do not substitute a hand-written preprocessing path.

## API-dependent gate

The snapshot inspection determines the inference adapter; it is not a source
of model-selection freedom:

1. If the model exposes native semantic scores, use its documented processor
   and post-processing.
2. If text prompts expose masks and comparable scores, follow any snapshot
   aggregation implementation; otherwise use the frozen per-prompt maximum of
   `mask_probability * confidence` only after the code and smoke numerics prove
   the meanings and scale are comparable.
3. If cross-prompt score comparison cannot be justified, preserve logs and a
   minimal reproduction and stop before the 1,399-image run.  Do not calibrate
   against Fold0 GT or replace the model.

## Runtime protocol

Freeze the snapshot/revision, split hash, prompt YAML, fusion YAML, processor
settings, and dtype before inference.  Run a deterministic 16-image smoke
test first.  It must validate loading, native output semantics, score-map
comparison, restoration to 1024x1024, official IDs, evaluator integration,
speed, VRAM, and disk projection.  Only then run the fixed 1,399-image Fold0
with atomic progress/resume checks.  Store all final uint8 predictions, but
only retain score maps for smoke and deterministic visualization samples.

## Deliverables

The formal output is `/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1`.
It includes the manifest, environment/provenance, frozen configs and hashes,
runtime statistics, predictions, sampled score maps, official-style metrics,
fixed visualizations, and a README/report with the YOLO fine-tuned comparison
and an explicit safety audit.
