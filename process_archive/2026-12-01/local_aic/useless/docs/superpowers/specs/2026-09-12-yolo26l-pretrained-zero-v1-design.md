# YOLO26l-sem Pretrained Zero-shot Evaluation v1 Design

## Objective

Evaluate the untouched official Cityscapes-pretrained `yolo26l-sem.pt` on the fixed AIC Fold0 validation set without training, fine-tuning, resume, test-time adaptation, Test1 evaluation, or mutation of model/data/split/baseline artifacts. The experiment is a closed-vocabulary pretrained-transfer baseline, not an open-vocabulary segmentation claim.

## Verified Inputs and Precedence

- Project root: `/root/autodl-tmp/aic`
- Code root: `/root/autodl-tmp/aic/code`
- Original checkpoint: `/root/autodl-tmp/aic/code/models/yolo26l-sem.pt`
- Recorded checkpoint SHA-256: `e4dfbd78b4bd54cbcb984aef035248af7e2559d227dc8fbf41b4f1864bc2cd21`
- Fixed split: `/root/autodl-tmp/aic/splits/v1`
- Fold assignment SHA-256: `6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`
- Validation list: 1399 unique filenames in `val.txt`; training list: 5597 filenames in `train.txt`
- Official metric implementation: `common.metrics.confusion_from_official`, `metrics_from_confusion`, and `save_metrics`
- Formal fine-tuned comparison: read `/root/autodl-tmp/aic/code/outputs/train/yolo26l_sem_baseline_v1/best_metrics.json` at report time. The currently verified record is best epoch 118, mIoU 0.8133, and takes precedence over values copied into the task prompt.

The implementation must independently recompute and enforce the checkpoint SHA, fold-assignment SHA, validation count, uniqueness, and legal mask IDs before formal inference. It must load the checkpoint and treat the actual `model.names`, task, parameter count, and installed Ultralytics version as authoritative.

## Architecture

All new code and generated artifacts live under `code/zero/`. A standalone inspection command verifies checkpoint identity and emits its metadata. A standalone evaluation command loads the same frozen checkpoint, resolves a predeclared YAML mapping against the actual source class names, streams Fold0 images through `YOLO.predict` under inference mode, maps Cityscapes IDs to AIC official IDs, and feeds the mapped masks into the existing official confusion-matrix implementation.

The evaluator accumulates only aggregate confusion and per-image statistics. It does not save all 1399 prediction masks. A small deterministic sample set may be rendered for qualitative inspection. The implementation does not import or invoke training, optimizer, resume, backward, Test1, submission, or pseudo-label entry points.

## Files and Responsibilities

- `zero/inspect_pretrained_classes.py`: load the frozen checkpoint and report path, SHA-256, Ultralytics version, task, parameters, and exact `model.names`; fail unless it is the expected 19-class semantic checkpoint.
- `zero/zero_class_mapping.yaml`: immutable semantic source-to-target policy expressed by source class name, plus explicit AIC classes with no source class.
- `zero/evaluate_yolo26l_pretrained_zero.py`: validate identities and paths, resolve mapping, run smoke/formal inference, accumulate metrics/timing/VRAM, render the confusion matrix and optional samples, and write the report.
- `zero/tests/test_zero_evaluation.py`: pure tests for mapping resolution, unmapped AIC classes, official-ID output, Ignore exclusion, shared metrics, per-image aggregation, checkpoint/split guards, output containment, and required report fields.
- `zero/README.md`: reproducible commands, safety constraints, mapping explanation, metric definitions, and interpretation boundaries.
- `zero/outputs/yolo26l_sem_pretrained_zero_v1/`: formal outputs only.

## Fixed Class Mapping

The mapping is declared before any scored run and resolved strictly by actual checkpoint class name:

- `building` -> AIC 2 Building
- `road` -> AIC 3 Road
- `vegetation` -> AIC 6 Vegetation
- `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle` -> AIC 8 Vehicle
- `sidewalk`, `wall`, `fence`, `pole`, `traffic light`, `traffic sign`, `terrain`, `sky`, `person`, `rider` -> AIC 1 Background

AIC Water (4), Barren (5), and Agricultural (7) have no direct source class. The evaluator must never synthesize source support for them, and predicted pixel counts for those targets must remain zero. `person` and `rider` are not mapped to Vehicle. If the real `model.names` differs from the expected set, the run stops rather than silently changing semantics.

## Data and Inference Flow

1. Capture pre-run identities for the original checkpoint, fold assignment, validation list, official data manifest, baseline checkpoint, and baseline metrics.
2. Load `yolo26l-sem.pt` with task `semantic`; verify exact class vocabulary and record metadata.
3. Read the existing `val.txt`; require exactly 1399 unique entries for a formal run.
4. Resolve image paths through the existing split view and GT paths through the official training masks. Reject Test1 paths.
5. Run deterministic inference with `imgsz=1024`, device 0, single model, single scale, `augment=False`, TTA disabled, and `torch.inference_mode()` or the equivalent Ultralytics inference context.
6. Begin with a deterministic 8-16 image smoke run. Use batch 8 on the 32 GB RTX 4080 SUPER; if and only if smoke inference raises a CUDA out-of-memory error, retry smoke with batch 4 and use that fixed batch for the formal run.
7. Require one semantic ID mask per input. Resize only with nearest-neighbor when needed and require final 1024x1024 predictions containing only AIC IDs 1-8.
8. Exclude GT ID 0 only inside metric computation. Accumulate the existing official 8x8 confusion matrix and per-image metrics.
9. Run the complete 1399-image Fold0 once after smoke acceptance, without changing mapping or any score-dependent setting.
10. Record total inference wall time, milliseconds per image, peak allocated GPU memory, batch, image size, model parameters, and exact evaluated image count.
11. Recompute protected identities and reject the result if the checkpoint, split, official data manifest, or baseline artifacts changed.

## Metrics and Outputs

Formal output must contain:

- `metrics.json`
- `per_class_iou.csv`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `zero_class_mapping_resolved.yaml`
- `per_image_metrics.csv`
- `ZERO_SHOT_REPORT.md`

`metrics.json` and the report include all eight official per-class IoUs, official eight-class mIoU, pixel accuracy, shared-foreground mIoU over Building/Road/Vegetation/Vehicle, and a separately named Background-plus-shared mIoU. Zero-union behavior follows the existing official metric implementation. The report compares every class against the current formal fine-tuned baseline and shows `Zero-shot - Fine-tuned` deltas.

The report explicitly separates three effects: missing target vocabulary (Water/Barren/Agricultural), UAV-versus-Cityscapes domain shift, and the gain attributable to AIC fine-tuning. It does not infer architectural unsuitability for absent source classes and does not claim fairness against open-vocabulary systems such as SAN or SAM-family models.

## Error Handling and Safety Gates

The runner fails before inference for checkpoint/split hash mismatch, wrong source vocabulary, wrong validation count, duplicate filenames, missing files, GT IDs outside 0-8, paths under Test1, output paths outside `code/zero/outputs`, or a non-empty formal output directory unless an explicit same-run recovery mode is designed and documented. It fails during inference for absent semantic masks, mismatched result counts, illegal prediction IDs, non-nearest resizing, or accidental predictions of unsupported AIC classes.

No training API is instantiated. No weight is saved. No official image/mask/split/baseline file is opened for writing. No Test1 full inference or submission generation exists in the code path.

## Testing and Acceptance

Development follows red-green-refactor. Pure tests are written and observed failing before production functions are added. The smoke run verifies checkpoint load, source IDs, fixed mapping, output shape, evaluator integration, unsupported-class zero predictions, and absence of training behavior.

Formal acceptance requires fresh evidence that:

- all zero-module tests pass;
- inspection reports the actual 19-class semantic checkpoint;
- smoke evaluation completes on 8-16 Fold0 images;
- formal evaluation processes exactly 1399 unique Fold0 images;
- every required artifact exists and is internally consistent with the confusion matrix;
- Water/Barren/Agricultural predicted pixel totals are zero;
- the shared and official mIoUs independently recompute from per-class values;
- pre/post protected hashes and manifests match;
- no Test1 prediction, submission, optimizer, backward, resume, or training process/artifact was created.

## Final Safety Statement

The final report must state:

```text
Training executed: NO
Weights modified: NO
Test1 full inference executed: NO
Official dataset modified: NO
Split modified: NO
```
