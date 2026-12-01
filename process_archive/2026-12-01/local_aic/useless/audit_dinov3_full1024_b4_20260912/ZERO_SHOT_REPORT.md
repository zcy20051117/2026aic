# DINOv3 ViT-L/16 DINO.txt Zero-shot Evaluation

## Model Identity

- Model: `facebook/dinov3-vitl16-pretrain-lvd1689m`
- Architecture: `ViT-L/16`
- Pretraining: `LVD-1689M`
- Zero-shot extension: `dinov3_vitl16_dinotxt_tet1280d20h24l`
- Repository: `/root/autodl-tmp/aic/code3/models/dinov3-main`
- Repository commit: `None`

## Dataset and Protocol

- Split: Fold0 (1399 images)
- Scoring: arithmetic mean IoU over 8 effective classes; Official ID 0 excluded
- Class names: `['background', 'building', 'road', 'water', 'barren land', 'vegetation', 'agricultural land', 'vehicle']`
- Templates: 80 official templates
- Input: original 1024x1024 image; no resize or crop
- Original-image batch size: 4
- Output restoration: patch logits bilinearly upsampled to 1024x1024, then argmax

## Metrics

- Background IoU: 0.08957311
- Building IoU: 0.47315004
- Road IoU: 0.30311999
- Water IoU: 0.65767857
- Barren IoU: 0.16208035
- Vegetation IoU: 0.31310948
- Agricultural IoU: 0.50783252
- Vehicle IoU: 0.37620336
- mIoU: 0.36034343
- Pixel Accuracy: 0.50483620

## Runtime

- Total inference: 513.956903 s
- Seconds/image: 0.360627
- Images/second: 2.772945
- Peak VRAM: 4770267136 bytes

## YOLO Reference

DINOv3 uses zero AIC training while YOLO26l-sem used 5597 AIC training images; this is not a matched training comparison.
- YOLO fine-tuned mIoU: 0.8133

## Safety

- Training executed: NO
- Backward executed: NO
- Weights modified: NO
- Test1 full inference: NO
- Official dataset modified: NO
- Split modified: NO
- YOLO baseline modified: NO
