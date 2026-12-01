"""Evaluate two full-data checkpoints on v2 clean/degraded diagnostic subsets."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aic_dual_m2f.data.constants import CLASS_NAMES
from aic_dual_m2f.data.dataset import AICDataset, read_names
from aic_dual_m2f.engine.checkpoint import frozen_weight_keys, load_downstream, sha256
from aic_dual_m2f.engine.loop import make_loader
from aic_dual_m2f.metrics.confusion import ConfusionMatrix8
from aic_dual_m2f.models.postprocess import semantic_scores
from aic_dual_m2f.runtime import build_model, seed_all
from aic_dual_m2f.train import json_safe, write_json


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/full25_vs_full35_v2_diagnostic'


def log(event, **values):
    print(json.dumps(json_safe({'event': event, **values}), ensure_ascii=False), flush=True)


def csv_write(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(json_safe(rows))


def metrics(matrix):
    cm = ConfusionMatrix8()
    cm.matrix = matrix.copy()
    result = cm.compute(require_all_classes=False)
    result['confusion'] = matrix.tolist()
    result['gt_present_classes'] = [CLASS_NAMES[i] for i in np.flatnonzero(matrix.sum(1))]
    result['averaged_classes'] = [CLASS_NAMES[i] for i in np.flatnonzero(matrix.sum(0) + matrix.sum(1))]
    return result


def records(names, image_root):
    result = [(str(image_root / n), str(Path('/root/train/masks') / n), 'original') for n in names]
    for image, mask, _ in result:
        if not Path(image).is_file() or not Path(mask).is_file():
            raise FileNotFoundError((image, mask))
    return result


@torch.inference_mode()
def evaluate(model, config, subsets, paired, epoch):
    model.eval()
    model.assert_frozen()
    folder = OUT / f'epoch{epoch:03d}'
    folder.mkdir()
    summary = {}
    all_rows = []
    paired_cm = np.zeros((8, 8), dtype=np.int64)
    started = time.monotonic()
    for split, recs in subsets.items():
        total = np.zeros((8, 8), dtype=np.int64)
        loader = make_loader(AICDataset(recs, image_size=1024), batch_size=1, workers=4,
                             seed=config['seed'] + 100000, shuffle=False)
        for index, batch in enumerate(loader, 1):
            image = batch['image'].cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=config['training']['bf16']):
                output = model(image)
            scores = semantic_scores(output['pred_logits'], output['pred_masks'], output_size=(1024, 1024),
                                     query_chunk=config['validation']['query_chunk'])
            pred = scores.argmax(1)[0].cpu().numpy()
            truth = batch['semantic'][0].numpy()
            cm = ConfusionMatrix8()
            cm.update(truth, pred)
            total += cm.matrix
            name = batch['filename'][0]
            if split == 'val' and name in paired:
                paired_cm += cm.matrix
            result = metrics(cm.matrix)
            all_rows.append({'split': split, 'filename': name, 'miou': result['miou'],
                             'pixel_accuracy': result['pixel_accuracy'], 'confusion': cm.matrix.tolist()})
            if index % 25 == 0 or index == len(recs):
                log('evaluation_progress', epoch=epoch, split=split, done=index, total=len(recs),
                    elapsed_seconds=round(time.monotonic() - started, 1))
            del output, scores, image
        assert index == len(recs)
        summary[split] = {'count': len(recs), **metrics(total)}
        np.savetxt(folder / f'{split}_confusion.csv', total, fmt='%d', delimiter=',',
                   header=','.join(CLASS_NAMES), comments='')
    assert np.array_equal(paired_cm.sum(1), np.asarray(summary['valadd']['confusion']).sum(1))
    summary['paired_clean'] = {'count': len(paired), **metrics(paired_cm)}
    np.savetxt(folder / 'paired_clean_confusion.csv', paired_cm, fmt='%d', delimiter=',',
               header=','.join(CLASS_NAMES), comments='')
    # Identical GT support makes clean/degraded robustness comparisons comparable.
    support = paired_cm.sum(1) > 0
    summary['paired_clean_gt_support_miou'] = float(np.asarray(summary['paired_clean']['per_class_iou'])[support].mean())
    summary['valadd_gt_support_miou'] = float(np.asarray(summary['valadd']['per_class_iou'])[support].mean())
    summary['paired_degradation_drop'] = summary['paired_clean_gt_support_miou'] - summary['valadd_gt_support_miou']
    summary['epoch'] = epoch
    summary['seconds'] = time.monotonic() - started
    write_json(folder / 'metrics.json', summary)
    write_json(folder / 'per_image.json', all_rows)
    csv_write(folder / 'per_image.csv', [{k: v for k, v in row.items() if k != 'confusion'} for row in all_rows])
    log('checkpoint_complete', epoch=epoch, **{k: summary[k]['miou'] for k in subsets},
        paired_clean=summary['paired_clean']['miou'], paired_drop=summary['paired_degradation_drop'])
    return summary


def main():
    OUT.mkdir(exist_ok=False)
    lists = {key: Path('/root/splits/v2') / name for key, name in
             [('train', 'train.txt'), ('trainadd', 'trainadd.txt'), ('val', 'test.txt'), ('valadd', 'test_trainadd.txt')]}
    names = {key: read_names(path) for key, path in lists.items()}
    assert {k: len(v) for k, v in names.items()} == {'train': 6632, 'trainadd': 994, 'val': 200, 'valadd': 30}
    assert not set(names['train']) & set(names['val'])
    assert set(names['trainadd']) <= set(names['train'])
    assert set(names['valadd']) <= set(names['val'])
    assert not set(names['trainadd']) & set(names['valadd'])
    original = Path('/root/train/images')
    degraded = Path('/root/trainadd')
    future_records = records(names['train'], original) + records(names['trainadd'], degraded)
    subsets = {'val': records(names['val'], original), 'valadd': records(names['valadd'], degraded)}
    paths = {25: ROOT / 'outputs/dino_single_full35/last_epoch025_before_resume.pth',
             35: ROOT / 'outputs/dino_single_full35/last.pth'}
    payload = torch.load(paths[25], map_location='cpu', weights_only=False)
    config = payload['config']
    frozen_hashes = {key: payload['signature']['file_sha256'][key] for key in frozen_weight_keys(config)}
    assert payload['epoch'] == 25 and config['data']['split_mode'] == 'full'
    assert config['model']['encoder'] == 'dino' and not config['model'].get('fft', {}).get('enabled', False)
    for key in frozen_weight_keys(config):
        assert sha256(config['model'][key]) == payload['signature']['file_sha256'][key]
    original_union = set(read_names(config['data']['train_list'])) | set(read_names(config['data']['val_list']))
    assert set(names['val']) <= original_union and len(original_union) == 6832
    manifest = {'purpose': 'diagnostic evaluation of previously seen validation scenes, not independent generalization',
                'model': config['model'], 'checkpoint_paths': {str(k): str(v) for k, v in paths.items()},
                'checkpoint_sha256': {str(k): sha256(v) for k, v in paths.items()},
                'lists': {k: {'path': str(p), 'count': len(names[k]), 'sha256': sha256(p)} for k, p in lists.items()},
                'all_val_originals_seen_by_both_checkpoints': True,
                'evaluation': {'size': 1024, 'batch_size': 1, 'bf16': config['training']['bf16'],
                               'tta': False, 'augmentation': False, 'ignore_official_id': 0,
                               'dataset_miou': 'pool pixel confusion matrices, then mean per-class IoU'},
                'future_training': {'split_mode': 'holdout', 'train': 6632, 'trainadd': 994,
                                    'total_records': len(future_records), 'trainadd_weight': .5,
                                    'val': 200, 'valadd': 30, 'training_started': False}}
    write_json(OUT / 'manifest.json', manifest)
    seed_all(config['seed'])
    torch.set_num_threads(4)
    model = build_model(config).cuda().eval()
    reports = {}
    for epoch in (25, 35):
        if epoch != 25:
            payload = torch.load(paths[epoch], map_location='cpu', weights_only=False)
        assert payload['format'] == 'aic_dual_m2f_v1' and payload['epoch'] == epoch
        assert payload['config']['model'] == config['model']
        for key in frozen_weight_keys(config):
            assert payload['signature']['file_sha256'][key] == frozen_hashes[key]
        # Full strict downstream loading; only frozen backbone keys may be absent.
        load_downstream(model, payload['downstream'])
        del payload
        write_json(OUT / 'status.json', {'state': 'running', 'active_checkpoint_epoch': epoch})
        reports[epoch] = evaluate(model, config, subsets, set(names['valadd']), epoch)
    overall, per_class = [], []
    for split in ('val', 'paired_clean', 'valadd'):
        a, b = reports[25][split], reports[35][split]
        overall.append({'split': split, 'count': a['count'], 'epoch25_miou': a['miou'],
                        'epoch35_miou': b['miou'], 'delta_35_minus_25': b['miou'] - a['miou']})
        for i, name in enumerate(CLASS_NAMES):
            row = {'split': split, 'class': name}
            for epoch in (25, 35):
                for metric in ('iou', 'precision', 'recall'):
                    row[f'epoch{epoch}_{metric}'] = reports[epoch][split][f'per_class_{metric}'][i]
            row['delta_iou_35_minus_25'] = row['epoch35_iou'] - row['epoch25_iou']
            per_class.append(row)
    csv_write(OUT / 'comparison.csv', overall)
    csv_write(OUT / 'per_class_comparison.csv', per_class)
    write_json(OUT / 'comparison.json', {'overall': overall, 'per_class': per_class,
               'paired_drop': {str(k): v['paired_degradation_drop'] for k, v in reports.items()},
               'caveat': manifest['purpose']})
    write_json(OUT / 'status.json', {'state': 'complete', 'checkpoint_epochs': [25, 35]})
    log('comparison_complete', overall=overall)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if OUT.is_dir() and not (OUT / 'comparison.json').exists():
            write_json(OUT / 'failure.json', {'error': repr(error)})
        raise
