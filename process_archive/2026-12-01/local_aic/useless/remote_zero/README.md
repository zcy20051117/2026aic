# YOLO26l-sem pretrained zero-shot evaluation v1

This isolated directory evaluates the untouched official Cityscapes-pretrained
`models/yolo26l-sem.pt` on the fixed 1399-image AIC Fold0 validation set. It is
an inference-only, closed-vocabulary transfer baseline.

## Frozen identities

- Checkpoint SHA-256: `e4dfbd78b4bd54cbcb984aef035248af7e2559d227dc8fbf41b4f1864bc2cd21`
- Fold assignment SHA-256: `6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a`
- Formal validation count: 1399 unique images
- Inference: image size 1024, device 0, single model/scale, no TTA, no augmentation

## Commands

Run from `/root/autodl-tmp/aic/code`:

```bash
. env.sh
python -m unittest -v zero.tests.test_zero_evaluation
python zero/inspect_pretrained_classes.py --checkpoint models/yolo26l-sem.pt
python zero/evaluate_yolo26l_pretrained_zero.py --mode smoke --limit 16 --batch 8
python zero/evaluate_yolo26l_pretrained_zero.py --mode formal
```

The standalone formal evaluator keeps the existing `train/evaluate_val.py`
default of batch 1. The runner writes an absolute-path source text file under
its own output directory so this Ultralytics version uses its file loader; a
Python list of 1399 paths is otherwise converted to an in-memory image list and
would defeat batching. Mapping and every other inference setting stay fixed
before the first scored run.

## Mapping

| Cityscapes source | AIC target |
|---|---|
| building | Building |
| road | Road |
| vegetation | Vegetation |
| car, truck, bus, train, motorcycle, bicycle | Vehicle |
| sidewalk, wall, fence, pole, traffic light, traffic sign, terrain, sky, person, rider | Background |

Water, Barren, and Agricultural have no direct source class. The code refuses
to emit their AIC IDs. `person` and `rider` map to Background, not Vehicle.

Official mIoU is the mean over all eight AIC classes. Shared foreground mIoU is
reported separately over Building, Road, Vegetation, and Vehicle. Background
plus those four classes is also separately named and never presented as the
official competition metric.

## Safety and interpretation

The runner accepts no Test1 source, has no training/resume/optimizer/backward or
submission path, writes only under `zero/outputs`, and compares protected
pre/post fingerprints. It does not modify the pretrained checkpoint, baseline,
official masks/images, or fixed split.

Low or zero Water/Barren/Agricultural IoU reflects missing source vocabulary.
Shared-class performance additionally reflects Cityscapes-to-UAV domain shift.
The gap to the formal AIC fine-tuned baseline quantifies the value of adaptation
under that baseline recipe. This result is not a fair substitute for evaluating
an open-vocabulary model such as SAN or a SAM-family system.
