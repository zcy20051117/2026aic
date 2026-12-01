# SAM3 Fold0 Strict Zero-shot Report

```text
Experiment: sam3_zero_v1_batched
Task: strict zero-shot prompt-based semantic segmentation
Validation: Fold0, 1399 images
Training: NONE
Prompt tuning: NONE
Threshold tuning: NONE
Test1: NOT RUN
```

## Model

- HF source: `Justin331/sam3`
- Requested revision: `main`
- Resolved revision: unavailable because the snapshot was downloaded manually; revision traceability was explicitly waived by the user
- Local weights: `/root/autodl-tmp/aic/code2/models/sam3_justin331_main`
- Checkpoint used: `sam3.pt`
- `sam3.pt` SHA-256: `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`
- `model.safetensors` SHA-256: `6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a`
- Parameters: 840,509,750
- Implementation: uploaded official Meta SAM3 repository at `/root/autodl-tmp/aic/code2/models/sam3-main`
- `trust_remote_code`: false

No alternate checkpoint or model source was used. The official repository is the implementation reference; all model weights are from the specified `Justin331/sam3` snapshot.

## Prompt and execution protocol

The frozen class concepts are:

1. `background`
2. `building`
3. `road`
4. `water`
5. `barren land`
6. `vegetation`
7. `agricultural land`
8. `vehicle`

For each image, the visual backbone is evaluated once. All eight text concepts are encoded in one `forward_text([...])` call and processed in one batched grounding call using the official training collator mapping:

```text
img_ids  = [0, 0, 0, 0, 0, 0, 0, 0]
text_ids = [0, 1, 2, 3, 4, 5, 6, 7]
```

SAM3 internal concept index `0..7` is converted to AIC Official prediction ID `1..8`. GT ID 0 is only an ignored metric region and is not Background.

## Processor

- Source image: RGB `1024x1024`
- Official processor resize: bilinear to `1008x1008`
- Input conversion: float32 scaled tensor
- Normalization: mean `[0.5, 0.5, 0.5]`, standard deviation `[0.5, 0.5, 0.5]`
- CUDA inference: BF16 autocast
- Output mask resize: bilinear to the original `1024x1024`
- `align_corners=false`
- Native confidence threshold: `0.0`, fixed before Fold0 and not tuned using GT

## Score construction and fusion

SAM3 returns sigmoid mask probabilities and detector scores multiplied by the sigmoid presence score. No second sigmoid or calibration is applied.

```text
one concept: pixelwise max(mask probability * detector/presence score)
eight concept maps: pixelwise argmax
tie: lower internal index
official prediction ID: internal index + 1
```

`"background"` is an abstract open-vocabulary concept and should not be assumed equivalent to closed-set semantic Background.

## Smoke test

- Images: 16, selected uniformly from sorted Fold0 filenames
- Status: PASS
- Failed images: 0
- Mean core inference: 0.353810 seconds/image
- Median core inference: 0.321660 seconds/image
- Peak allocated GPU memory: 7,443.94 MiB
- Smoke mIoU: 0.431543
- Smoke Pixel Accuracy: 0.662460

The batched one-call protocol was approximately 20.6 times faster than the earlier sequential eight-call probe. Because BF16 batching changes numerical execution order, the two paths were not bit-identical; the batched protocol was versioned separately and frozen before the formal run.

## Full Fold0 results

Validation images: 1,399

| Official ID | Class | IoU |
|---:|---|---:|
| 1 | Background | 0.013173 |
| 2 | Building | 0.708018 |
| 3 | Road | 0.385638 |
| 4 | Water | 0.693504 |
| 5 | Barren | 0.000001 |
| 6 | Vegetation | 0.659931 |
| 7 | Agricultural | 0.404279 |
| 8 | Vehicle | 0.457744 |

- Official 8-class mIoU: **0.415286**
- Pixel Accuracy: **0.629074**
- Evaluated non-ignore pixels: 1,446,960,471

Global metrics were accumulated with the previously independently accepted evaluator at `/root/autodl-tmp/aic/code/common/metrics.py`.

## Runtime

- Model load: 20.328 seconds
- Complete inference/evaluation loop: 639.334 seconds
- Mean core inference: 0.321201 seconds/image
- Median core inference: 0.321046 seconds/image
- Core throughput: 11,207.93 images/hour
- Peak allocated GPU memory: 7,443.94 MiB
- Full raw float32 score maps were not saved
- Saved fixed score-map samples: 32, as compressed float16 NPZ
- Saved fixed visualizations: 32
- Saved final uint8 Official-ID predictions: 1,399

## Comparison with YOLO26l-sem fine-tuning

YOLO26l-sem was fully fine-tuned on 5,597 AIC training images, whereas SAM3 used no AIC training. This is not a fair architecture-only comparison.

| Class | SAM3 zero-shot IoU | YOLO fine-tuned IoU | Delta |
|---|---:|---:|---:|
| Background | 0.013173 | 0.768493 | -0.755320 |
| Building | 0.708018 | 0.886361 | -0.178343 |
| Road | 0.385638 | 0.863746 | -0.478108 |
| Water | 0.693504 | 0.903854 | -0.210350 |
| Barren | 0.000001 | 0.526626 | -0.526625 |
| Vegetation | 0.659931 | 0.908942 | -0.249011 |
| Agricultural | 0.404279 | 0.791965 | -0.387686 |
| Vehicle | 0.457744 | 0.856404 | -0.398660 |
| mIoU | 0.415286 | 0.813300 | -0.398014 |

## Interpretation

SAM3 shows substantial zero-shot semantic transfer for Building, Water, and Vegetation. Agricultural, Vehicle, and Road are recognized but remain much weaker than the fine-tuned YOLO baseline. Barren is effectively absent, and the abstract `background` prompt is the largest failure mode.

The result supports proceeding to SAM3 fine-tuning: the model already transfers several useful concepts without AIC training, while the dominant errors—Background semantics, Barren/Agricultural confusion, thin Road structures, and small Vehicles—are exactly the kinds of domain-specific behavior that supervised adaptation can address.

## Safety

```text
Training executed: NO
Fine-tuning executed: NO
Backward executed: NO
Optimizer created: NO
Weights modified: NO
Test1 full inference executed: NO
Submission generated: NO
Official Train modified: NO
Official Masks modified: NO
Split modified: NO
Existing YOLO code modified: NO
Other SAM3 checkpoint used: NO
Fold0 GT used for prompt/fusion tuning: NO
```
