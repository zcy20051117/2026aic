"""Dataset-pooled eight-class metrics, official ID 0 ignored."""
from __future__ import annotations
import numpy as np

MODELS = ('sam', 'dino', 'fusion')
CLASSES = ('Background', 'Building', 'Road', 'Water', 'Barren', 'Vegetation', 'Agricultural', 'Vehicle')


def confusion(target, prediction):
    target, prediction = np.asarray(target), np.asarray(prediction)
    if target.shape != prediction.shape or target.ndim != 2:
        raise ValueError('Target and prediction shapes differ')
    if target.min() < 0 or target.max() > 8 or prediction.min() < 1 or prediction.max() > 8:
        raise ValueError('Expected official labels 0..8 and predictions 1..8')
    valid = target != 0
    encoded = (target[valid].astype(np.int64) - 1) * 8 + prediction[valid].astype(np.int64) - 1
    return np.bincount(encoded, minlength=64).reshape(8, 8)


def metrics(matrix):
    cm = np.asarray(matrix, dtype=np.int64)
    if cm.shape != (8, 8) or (cm < 0).any():
        raise ValueError('Invalid confusion matrix')
    tp = cm.diagonal().astype(np.float64)
    gt, pred = cm.sum(1), cm.sum(0)
    union = gt + pred - tp
    def ratio(a, b):
        return np.divide(a, b, out=np.full(8, np.nan), where=b > 0)
    iou, precision, recall = ratio(tp, union), ratio(tp, pred), ratio(tp, gt)
    def clean(values):return [None if not np.isfinite(x) else float(x) for x in values]
    return {'miou': float(np.nanmean(iou)) if (union > 0).any() else None,
            'pixel_accuracy': float(tp.sum()/cm.sum()) if cm.sum() else None,
            'valid_pixels': int(cm.sum()), 'class_names': list(CLASSES),
            'iou': clean(iou), 'precision': clean(precision), 'recall': clean(recall),
            'f1': clean(ratio(2 * tp, gt + pred)), 'gt_pixels': gt.tolist(),
            'pred_pixels': pred.tolist(), 'confusion_matrix': cm.tolist()}


def complementarity(target, sam, dino, fused):
    valid = target != 0
    sc, dc, fc = sam == target, dino == target, fused == target
    tests = {'sam_correct_dino_wrong': sc & ~dc,
             'sam_wrong_dino_correct': ~sc & dc, 'both_correct': sc & dc,
             'both_wrong': ~sc & ~dc, 'disagree': sam != dino,
             'fusion_fixes_sam': ~sc & fc, 'fusion_breaks_sam': sc & ~fc,
             'fusion_fixes_dino': ~dc & fc, 'fusion_breaks_dino': dc & ~fc}
    return {key: int(np.count_nonzero(value & valid)) for key, value in tests.items()}
