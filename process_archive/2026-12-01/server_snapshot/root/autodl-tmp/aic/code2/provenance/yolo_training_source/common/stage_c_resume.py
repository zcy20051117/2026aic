from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from common.stage_c_trainer import StageCTrainer


def check_history(output: Path, completed: int):
    with (output / 'epoch_metrics.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    if [int(r['epoch']) for r in rows] != list(range(1, completed + 1)):
        raise RuntimeError('Checkpoint and epoch history disagree; preserve files and investigate')
    if not rows or any(not math.isfinite(float(r['miou'])) for r in rows):
        raise RuntimeError('Missing or non-finite mIoU history')
    best_row = max(rows, key=lambda r: float(r['miou']))
    best = json.loads((output / 'best_metrics.json').read_text())
    if (best['best_epoch'] != int(best_row['epoch'])
            or abs(best['best_miou'] - float(best_row['miou'])) > 1e-6):
        raise RuntimeError('Best metrics disagree with history')
    audits = [json.loads(s) for s in (output / 'hard_epoch_stats.jsonl').read_text().splitlines()]
    if ([a['epoch'] for a in audits] != list(range(1, completed + 1))
            or any(a['samples'] != 6157 or a['actual_crops'] != 0
                   or a['visit_kinds'] != dict(base=5597, barren=280, hard=224, fill=56)
                   for a in audits)):
        raise RuntimeError('Sampling audit disagrees with completed epochs')
    return rows, best


def restore_history(trainer, completed, best):
    if trainer.start_epoch != completed or trainer.epochs != 80:
        raise RuntimeError('Resume must continue after the saved epoch, with 80 total epochs')
    if abs(float(trainer.best_fitness) - best['best_miou']) > 1e-6:
        raise RuntimeError('Restored checkpoint fitness disagrees with history')
    trainer.stopper.best_fitness = best['best_miou']
    trainer.stopper.best_epoch = best['best_epoch']
    trainer.stopper.possible_stop = completed - best['best_epoch'] >= trainer.stopper.patience - 1
    if trainer.scheduler.last_epoch != completed - 1:
        raise RuntimeError('Restored cosine schedule has the wrong epoch')


class ResumingStageCTrainer(StageCTrainer):
    def check_resume(self, overrides):
        super().check_resume(overrides)
        if self.resume:
            # get_cfg may discard save_dir overrides; bind explicitly to the checkpoint run.
            self.args.save_dir = str(Path(self.args.resume).resolve().parent.parent)
