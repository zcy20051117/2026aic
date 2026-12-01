# SAM3 Full Fine-tuning Baseline v1 — Evidence Handoff

下面内容来自 Codex 对 `D:\aic\sam3-main` 官方源码和 AutoDL 服务器真实环境的只读验收；请仅基于这些事实设计 SAM3 Full Fine-tuning Baseline v1。

## A. Official training facts

- Entry: `sam3/train/train.py` uses Hydra and instantiates `cfg.trainer`; `sam3/train/trainer.py` owns DDP, AMP, accumulation, train/val/checkpoint lifecycle.
- Model: recipe targets `sam3.model_builder.build_sam3_image_model`; ODinW full-style config sets `freeze_text_tower: False`, `freeze_image_tower: NoFreeze`; encoder/decoder builder flags are unfrozen. Actual semantic-only gradient coverage is still unverified and needs a later one-batch backward census.
- Datapoint: one `Datapoint` may contain an image plus multiple `FindQuery`s. Query fields include `query_text`, `image_id`, `object_ids_output`, `semantic_target`, `is_pixel_exhaustive`. The collator collects `semantic_target`.
- Semantic route: `InstanceToSemantic` unions instance masks, can form an empty binary target, and `SemanticSegCriterion` directly consumes `semantic_masks`. Thus a direct semantic target is officially represented; fake bbox/instances/RLE are not intrinsically required.
- Negative query: an empty binary target produces `presence_target=False`; presence BCE trains it, while semantic BCE/Dice are excluded for negative queries when presence-head mode is used. Keep absent classes; do not use a transform that deletes their queries.
- Ignore: **no native pixel ignore** was found in `SemanticSegCriterion`: no ignore index/valid mask/masked reduction. `is_pixel_exhaustive` is query annotation completeness, not pixel Ignore. AIC 0 must not become Background.
- Official example optimizer: AdamW; BF16 AMP; 0.1 grad clip; LR groups transformer `8e-5`, vision `2.5e-5`, language `5e-6` after example `lr_scale=.1`; inverse-square-root schedule; wd .1 except bias/LayerNorm; activation checkpointing enabled. These are reference facts, not final AIC prescriptions.
- Resume checkpoints include model, optimizer, loss, epoch/step, and AMP scaler. Stock evaluator example is COCO detection, not AIC mIoU; AIC needs an independent Fold0 semantic callback.

## B. 1024 conclusion

**Native 1024 without model-logic modification: NO.** `build_sam3_image_model` hard-codes 1008 in the ViT builder and decoder resolution; recipe resize resolution is separately configurable but does not override those constants. The vision patch stride is 14, and 1024 is not divisible by 14. Although position embedding/RoPE contain interpolation support, static evidence does not validate end-to-end 1024 masks or remove hard-coded 1008 paths.

Therefore choose explicitly:

1. permit a small, evidence-led model-path adaptation plus later one-image inference smoke; or
2. retain official 1008 resize recipe.

Do not label an edit to only transform `resolution` as native 1024 support.

## C. AIC data-adapter conclusion

Recommended adapter target (not implemented):

```text
one 1024×1024 RGB image
+ eight fixed queries: background, building, road, water, barren land,
  vegetation, agricultural land, vehicle
+ eight binary semantic_target masks
+ valid_pixel_mask = (label != 0)
```

This is structurally compatible with official datapoint/query/collator/semantic-loss flow. An absent class remains a retained query with an all-zero target. No bbox, pseudo-instance, or RLE is required for the direct semantic path. Required minimal adapter changes: raster label reader; propagation of validity mask; masked semantic BCE/focal, Dice, semantic mIoU; and defined presence behavior on valid pixels. Do not map Ignore to Background.

## D. Server constraints

- Data/split verified: Train Fold1–4 **5,597**, Val Fold0 **1,399**, no overlap; split acceptance checks report all classes in every fold.
- Weights verified at `/root/autodl-tmp/aic/code2/models/sam3_justin331_main`; recorded zero-shot parameter count **840,509,750**.
- Current container: **no GPU device nodes**, `nvidia-smi` unavailable, default shell has no Python, and `/root/autodl-tmp/aic/code2/.venv_sam3` is absent. Training readiness now is **PARTIAL/NO** until a GPU is allocated and a verified environment is selected.
- Historical zero-shot provenance (not current readiness) records RTX 4080 SUPER 32,760 MiB, Python 3.12.3, PyTorch 2.8.0+cu128, CUDA 12.8, BF16.

## E. Existing zero-shot result

Artifact: `/root/autodl-tmp/aic/code2/zero/outputs/sam3_zero_v1_batched/README.md`.

- Training: none. Fold0: 1,399. Test1: not run.
- Eight prompts, one visual pass, batched text/grounding; historical processor resized 1024→1008 then maps back to original 1024.
- mIoU **0.415286**. IoUs: Background .013173; Building .708018; Road .385638; Water .693504; Barren .000001; Vegetation .659931; Agricultural .404279; Vehicle .457744.
- Mean core inference .321201 s/image; peak recorded VRAM 7,443.94 MiB.

## F. Real unresolved items

1. Whether the project permits the necessary 1024 model-path adaptation, versus 1008 resize.
2. Exact masked-loss/evaluator contract for Ignore and all-ignore images.
3. AIC semantic head/loss config and direct raster adapter implementation.
4. GPU allocation and validated Python environment.
5. Post-GPU forward smoke and later full-FT gradient census.
6. Final batch size/accumulation, LR, epochs, patience, checkpoint convention — official source does not choose these for AIC.

## G. Request to ChatGPT

请根据以上事实，为我设计一个 SAM3 Full Fine-tuning Baseline v1。

实验原则：

1. 使用现有 pretrained SAM3；
2. Full fine-tuning，不冻结；
3. 不使用 LoRA；
4. 不做小样本特殊 sampling；
5. 不加额外 class weighting；
6. 不主动加入额外自定义 loss，优先沿用 SAM3 官方 semantic loss；
7. 第一版不做随机数据增强；
8. 优先保持 AIC 原始 1024×1024 输入，但仅在官方代码验证支持或明确、最小化修改后；
9. Train=Fold1–4 5597，Val=Fold0 1399；
10. 每 epoch 用固定 8 prompts 在完整 Fold0 计算官方式 8-class mIoU；
11. best checkpoint 按 AIC mIoU；
12. Test1 暂不参与。

重点设计：data adapter、Ignore、absent-class query、full-FT 梯度范围、batch/accumulation、optimizer/LR、epoch/patience、每 epoch validation、checkpoint、smoke/overfit/gradient sanity、显存/速度、可复现方案。明确区分“已证实事实”和“需实验确认的建议”。
