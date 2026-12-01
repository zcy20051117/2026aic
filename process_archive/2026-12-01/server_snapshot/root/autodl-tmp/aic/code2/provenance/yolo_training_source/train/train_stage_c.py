from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from common.custom_semantic import attach_epoch_logger, attach_resolved_config
from common.stage_c_trainer import StageCTrainer
from common.paths import CODE_ROOT
from scripts.run_stage_c import ROOT, verify_manifest, verify_partition
from scripts.run_stage_b import sha
from train.train_yolo26l_sem import check_fitness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    check_fitness()
    verify_manifest()
    cfg = yaml.safe_load(args.config.read_text())
    options = cfg.pop('experiment')
    stage = cfg.pop('stage_c')
    partition = json.loads(Path(stage['partition']).read_text())
    verify_partition(partition)
    if Path(cfg['project'], cfg['name']).exists():
        raise FileExistsError('Training output already exists')
    if stage['role'] == 'final':
        integrity = json.loads((ROOT / 'mining_integrity.json').read_text())
        if sha(ROOT / 'mining_report.json') != integrity['report_sha256']:
            raise RuntimeError('Mining report checksum changed')
        mining = json.loads((ROOT / 'mining_report.json').read_text())
        stage['hard_names'] = mining['hard_names']
        if len(stage['hard_names']) != 224 or len(set(stage['hard_names'])) != 224:
            raise RuntimeError('Unexpected hard pool size')
    trainer = StageCTrainer(overrides=cfg, experiment_options=options, stage_c=stage)
    trainer.add_callback('on_train_start', attach_resolved_config)
    if stage['role'] == 'final':
        trainer.add_callback('on_fit_epoch_end', attach_epoch_logger)
    trainer.train()


if __name__ == '__main__':
    main()
