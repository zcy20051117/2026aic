# SAM3 Official Training Code Review

**Scope and safety.** This is an evidence-based, read-only review completed on 2026-09-14. No training, fine-tuning, backward pass, optimizer step, weight update, data/split modification, Test1 inference, submission, or new full Fold0 run was performed. Local source is the primary implementation source; server facts are from read-only SSH inspection.

## 1. Source Identity

- Local source inspected: `D:\aic\sam3-main`; the directory exists, but has no `.git`, so **revision unavailable**. It contains `README_TRAIN.md`, `sam3/train/`, `sam3/train/configs/`, `sam3/model_builder.py`, model code, transforms, losses, and evaluators.
- Main training files: `sam3/train/train.py`, `sam3/train/trainer.py`; example recipes include `sam3/train/configs/odinw13/odinw_text_only_train.yaml` and `roboflow_v100/roboflow_v100_full_ft_100_images.yaml`.
- Server implementation mirror: `/root/autodl-tmp/aic/code2/models/sam3-main`. Server weight snapshot: `/root/autodl-tmp/aic/code2/models/sam3_justin331_main`, HF source recorded as `Justin331/sam3`, local size 6.5G. Recorded SHA-256: `sam3.pt` `9999e...c9e`, `model.safetensors` `6d06...14a` (full values in the existing zero-shot provenance).

## 2. Training Entry Points

- `README_TRAIN.md:15` identifies Hydra training; `sam3/train/train.py:57-58` instantiates `cfg.trainer` and calls `trainer.run()`. `train.py:86-116` also has a Submitit runner; its CLI handles local/cluster launch.
- `sam3/train/trainer.py:143+` implements `Trainer`; it configures distributed state, model/loss/data, optimizer, train loop, validation, checkpointing, AMP, and gradient accumulation.
- The ODinW recipe configures `_target_: sam3.train.trainer.Trainer` (`odinw_text_only_train.yaml:260-281`) and model target `sam3.model_builder.build_sam3_image_model` (`:349-354`). Hydra fields are the intended override mechanism.
- Single GPU is supported operationally: DDP setup exists but is configuration/launcher controlled. The sample recipe uses `accelerator: cuda`, `backend: nccl`; it is not evidence that multiple GPUs are mandatory.

## 3. Model Components and Trainability

`sam3/model_builder.py` constructs a ViT visual backbone (`_create_vit_backbone`, lines 77-106), ViT neck, VE text encoder, fusion encoder, transformer decoder, mask/segmentation head and presence components. The default builder does not set a general global freeze.

- Recipe evidence for full FT: `odinw_text_only_train.yaml:168-175` has `freeze_text_tower: False`, `freeze_image_tower: NoFreeze`, and activation checkpointing enabled for vision/text/encoder/decoder. This supports an unfrozen recipe, but it is not an executed AIC gradient audit.
- `model_builder.py:157` and `:192` set transformer encoder/decoder `frozen=False` in the builder. Future AIC configuration must inspect the exact model object after construction and perform a one-batch backward grad census; this review deliberately did not backpropagate.
- Even with every parameter `requires_grad=True`, semantic-only forward may leave detector/box/instance branches with `grad=None` because they are not activated by semantic loss. Do not equate `requires_grad=True` with observed gradient coverage.

## 4. Official Dataset Representation

`sam3/train/data/sam3_image_dataset.py` defines one `Datapoint` containing `images` and `find_queries` (`:125-130`). A `FindQuery` has `query_text`, `image_id`, `object_ids_output`, `is_exhaustive`, optional geometry, optional `semantic_target`, and optional `is_pixel_exhaustive` (`:57-87`). Thus an image can have multiple text queries; each query identifies an image and may map to zero or more objects.

`Object.segment` accepts a binary tensor or COCO RLE (`:96-110`). Bbox and object IDs exist in the generic object path, but a direct `semantic_target` is also explicitly represented. The collator appends `q.semantic_target` to `semantic_segments` (`sam3/train/data/collator.py:323-325`). Therefore semantic-only supervision is represented internally, but the bundled COCO loader/recipe is instance-oriented and is not an out-of-the-box reader for AIC palette masks.

## 5. Text Query Representation

`FindQuery.query_text` is a string. The server's zero-shot implementation proves the official collator mapping can represent eight queries against one image: `img_ids=[0,0,0,0,0,0,0,0]`, `text_ids=[0..7]`; source: `/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1_batched/README.md`.

For AIC, one image plus the fixed queries `background`, `building`, `road`, `water`, `barren land`, `vegetation`, `agricultural land`, `vehicle` is structurally compatible. It must be implemented as eight `FindQuery` records each carrying its own binary semantic target and the same `image_id`.

## 6. Semantic Mask Path

`InstanceToSemantic` (`sam3/train/transforms/segmentation.py:14-70`) unions all object masks selected by a query into one binary `semantic_target`; disconnected regions are naturally supported. It also creates an all-zero target when `object_ids_output` is empty (`:43-53`). `SemanticSegCriterion.get_loss` consumes `targets["semantic_masks"]` directly when present (`loss_fns.py:1032-1054`), otherwise derives semantic masks from instance masks (`:1055-1076`).

This is the correct official semantic route for AIC. It does **not** require synthetic boxes, fake instances, or RLE if an adapter produces tensors directly. RLE is accepted but optional.

## 7. Negative / Empty Queries

Empty target behavior is present in source: `InstanceToSemantic` builds a zero mask for a query with zero output objects. `SemanticSegCriterion` derives `presence_target = semantic_targets.flatten(1).any(-1)` (`loss_fns.py:1119-1125`) and computes BCE presence loss when enabled. It then excludes negative queries from semantic BCE/Dice reduction (`:1141-1149`) while preserving presence supervision.

`FilterEmptyTargets` (`filter_query_transforms.py:277-289`) removes *zero-area objects*, not a query merely because it has an empty `object_ids_output`. It must nevertheless be omitted/reviewed in the new AIC semantic pipeline so the adapter's absent-class query contract is tested rather than assumed. Preserve absent AIC classes as `semantic_target=zeros(H,W)` with the query retained.

## 8. Ignore Pixel Support

**Conclusion: NO native per-pixel Ignore support in the inspected semantic criterion.** `SemanticSegCriterion` accepts only outputs, semantic masks, focal/presence/downsample controls; it has no `ignore_index`, valid-pixel mask, or masked-reduction input (`loss_fns.py:1008-1159`). It interpolates targets, computes BCE/focal and Dice over all pixels, and computes mIoU without a validity mask.

`is_pixel_exhaustive` is query-level annotation completeness, not a pixel mask: the definition says whether the union covers every pixel of that target class (`sam3_image_dataset.py:84-87`); `FilterNonExhaustiveFindQueries` may drop whole queries (`filter_query_transforms.py:292-325`). It cannot replace AIC pixel value 0 Ignore.

Do **not** map Ignore=0 to Background. The minimal correct future adapter is a `valid_pixel_mask = (aic_label != 0)` propagated alongside each semantic target, with masked BCE/focal, masked Dice, and masked semantic mIoU. Presence target should be computed over valid pixels only; if all pixels are ignored, define and test an explicit exclusion policy. This is a minimal adaptation to loss/evaluator plumbing, not a new task loss.

## 9. Official Losses

| Loss/path | Source | Role | AIC semantic-only applicability |
|---|---|---|---|
| semantic BCE or focal | `loss_fns.py:1088-1106` | binary per-query semantic mask | Yes, but needs Ignore masking |
| semantic Dice | `loss_fns.py:1108-1113` | binary semantic mask overlap | Yes, but needs Ignore masking |
| semantic presence BCE | `loss_fns.py:1119-1139` | class/query present vs absent | Yes; retain empty queries |
| box L1/GIoU | ODinW config `:87-91` | instance bbox supervision | No; no AIC boxes required |
| IABCEMdetr class/presence | ODinW config `:92-103` | instance/query detection path | No for semantic-only baseline |
| Hungarian matching | ODinW config `:208-217` | matches boxes/instances | No for direct semantic route |

Bundled ODinW text-only recipe sets `loss_fn_semantic_seg: null` (`:105`), so it is evidence for the framework but not a ready AIC semantic recipe. AIC must explicitly enable segmentation and instantiate the existing semantic criterion; no made-up bbox supervision is justified.

## 10. Full Fine-tuning Behavior

The official recipe exposes no-freeze settings above and distinct optimizer groups for transformer, vision backbone, and language backbone. Full FT remains a **configuration intent verified from source, not actual gradient coverage verified**. Before any formal run, use exactly one sanctioned training batch later to report total parameters, `requires_grad` parameters, nonzero-grad, zero-grad, and `grad=None` parameter counts by module. This review performed no backward call.

## 11. 1024×1024 Compatibility

**Conclusion: NO — not native under the task definition (no model logic modification).** This is stronger than “official recipe defaults to 1008.”

- The train model target calls `build_sam3_image_model` (`odinw...yaml:349-354`). Its builder hard-codes ViT `img_size=1008`, patch size 14 (`model_builder.py:77-96`), decoder `resolution=1008, stride=14` (`:182-199`), and position precompute resolution 1008 at other builder sites.
- Recipe `scratch.resolution:1008` controls transforms (`odinw...yaml:31-44`, `:60-74`, `:221`), but changing that field alone does not replace builder constants.
- ViT patch embed is a stride-14 convolution (`vitdet.py:871-876`). 1024 is not divisible by 14; its patch grid would floor to 73×73 (covering 1022 pixels) instead of 72×72 at 1008. The ViT can interpolate/tile absolute positions (`:879-894`, `:987-994`) and RoPE supports interpolation, but that does not remove decoder/builder resolution assumptions or validate output alignment.

Classification: **C — requires explicit model/path changes and GPU smoke verification**, not a config-only transform change. Do not silently resize AIC to 1008 if 1024 preservation is a hard baseline requirement. When GPU is available, a single `model.eval()` + `torch.inference_mode()` forward on a fixed validation image may validate a proposed implementation; it is not authorized now and would not replace source changes.

## 12. Official Transforms / Augmentations

ODinW train recipe: `RandomizeInputBbox` (random geometry), `DecodeRle`, `RandomResizeAPI` with random scale, `PadToSizeAPI`, tensor conversion, normalization, and empty-target/query filtering (`odinw...yaml:21-58`). Validation uses deterministic resize-to-resolution, tensor conversion, normalization (`:60-74`).

For an AIC no-random-augmentation baseline: remove `RandomizeInputBbox`, `RandomResizeAPI` random sizing, horizontal/color/geometric random transforms, and filters that would delete absent-class queries. Retain only deterministic image/mask alignment, tensor conversion, normalization `[.5,.5,.5]`, and any necessary fixed padding/resize only after the 1024 design decision. At present there is no evidence for a native no-resize 1024 official pipeline.

## 13. Optimizer / Scheduler / Precision

Official ODinW example: AdamW (`:381-383`), BF16 AMP (`:376-379`), grad clip norm 0.1 (`:384-387`), vision layer decay 0.9 (`:389-397`), inverse-square-root schedules (`:399-421`), weight decay 0.1 except biases/LayerNorm (`:423-432`). With `lr_scale=.1`, base LRs are transformer `8e-5`, vision `2.5e-5`, language `5e-6` (`:242-250`). These are source facts, not a recommended final AIC hyperparameter set. Activation checkpointing is a memory strategy (`:171-175`), not a freeze mode.

## 14. Checkpoint / Resume

`Trainer.save_checkpoint` writes model, optimizer, loss, epoch/step and scaler state (`trainer.py:343-385`); resume loading restores model/optimizer/loss/epoch/steps/scaler (`:406-470`). Periodic names follow `save_freq`/`save_list`; best names can be driven by tracked meters in the validation logic (`:994-1019`). The sample recipe sets `save_freq:0`, documented as last checkpoint only (`odinw...yaml:434-436`). AIC `best.pt` by Fold0 8-class mIoU requires a dedicated tracked metric/callback, not an assumption that stock detection metric selection is mIoU.

## 15. Validation / Metrics

Trainer accepts validation data and `val_epoch_freq` (`trainer.py:156-190`) and runs validation around its configured meters. The example's evaluator is COCO detection (`odinw...yaml:356-374`), not semantic 8-class mIoU. The right AIC design is an independent official-style AIC evaluator/callback on the full fixed Fold0 each epoch, with Ignore-masked confusion matrix and mIoU; do not alter the semantic loss to obtain a metric.

## 16. Server Environment

Read-only current inspection: `/root/autodl-tmp/aic` exists; splits are 5,597 train / 1,399 val, disjoint according to `splits/v1/split_config.json`. Model snapshot is present. **Current readiness: PARTIAL/NO for training:** `/dev/nvidia*` is absent, `nvidia-smi` is not executable, the default shell has no `python`, and `code2/.venv_sam3` does not exist. Hence no GPU smoke was attempted.

Historical zero-shot artifact records a prior RTX 4080 SUPER (32,760 MiB), Python 3.12.3, PyTorch 2.8.0+cu128, CUDA 12.8, BF16. This is provenance for that completed run, not proof that the presently unallocated container is ready.

## 17. Existing SAM3 Zero-shot Baseline

Verified artifact: `/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1_batched/README.md`.

- Fold0=1,399; Training/Fine-tuning/Prompt tuning/Threshold tuning/Test1: none/not run.
- Eight fixed prompts; one visual pass and batched text/grounding call; processor resized source 1024→1008 and output maps back to 1024.
- mIoU **0.415286**; IoUs: Background 0.013173, Building 0.708018, Road 0.385638, Water 0.693504, Barren 0.000001, Vegetation 0.659931, Agricultural 0.404279, Vehicle 0.457744.
- Full loop 639.334 s, mean core inference 0.321201 s/image, recorded peak VRAM 7,443.94 MiB. Model/protocol hashes and SHA values are retained in artifact metadata.

## 18. Proposed AIC Data Adapter

Proposed (not implemented) datapoint contract:

```text
one RGB AIC image (1024×1024)
+ 8 FindQuery records sharing image_id=0
+ fixed query text
+ 8 binary semantic_target tensors (class-id equality; never include Ignore)
+ valid_pixel_mask = label != 0, carried per semantic target/batch
+ is_pixel_exhaustive=True for fully labelled valid pixels
```

The representation is compatible with the internal `Datapoint`/`FindQuery`/collator semantic path. No COCO RLE, bbox, or fake instance is intrinsically required. Retain all eight queries every image; an absent class has zero target and trains presence, subject to explicit adapter tests. The blocking adapter work is (1) construct these objects from raster labels; (2) retain a valid-pixel mask through transforms/collation; (3) mask semantic BCE/focal, Dice, mIoU, and presence handling; (4) configure the semantic head/loss instead of ODinW instance losses.

## 19. Blocking Issues

1. Native no-code-change 1024 is unsupported by static builder/decoder/patch-grid evidence.
2. Ignore=0 lacks native semantic loss/metric masking.
3. No ready-made AIC raster-label adapter or AIC semantic evaluator exists in the reviewed official recipe.
4. Current server has no allocated GPU device and no validated Python virtual environment.
5. Full-FT gradient coverage is unverified until a future one-batch backward audit.

## 20. Facts Needed for Baseline Design

Decide whether to permit the minimal 1024 model-path change, or accept official 1008 resizing; specify an Ignore all-invalid-image policy; define the AIC callback's exact checkpoint and early-stop rules; and after GPU allocation verify environment/imports, then perform only authorized smoke and later gradient checks. The official source does not establish final AIC batch size, accumulation, epoch count, patience, or learning-rate choice.
