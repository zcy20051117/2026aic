"""Meaningful CPU checks; run explicitly after the user releases the server."""
from collections import Counter
from pathlib import Path
import copy
import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from aic_dual_m2f.data.dataset import targets_from_semantic
from aic_dual_m2f.engine.checkpoint import restore_checkpoint, save_checkpoint
from aic_dual_m2f.engine.optim import PolynomialWarmupScheduler
from aic_dual_m2f.losses.criterion import SourceWeightedSetCriterion
from loveda.data import MixedDataset, prepare_manifest
from loveda.losses import FourSourceCriterion
from loveda.sampler import FourSourceSampler, SOURCES
from loveda.train import train_epoch

WEIGHTS = dict(zip(SOURCES, (.35, .7, .5, 1.)))


@pytest.fixture(autouse=True)
def cpu_threads(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


def test_real_counts_complete_coverage_and_all_four_sources_per_update():
    counts = dict(zip(SOURCES, (5037, 1795, 1024, 1669)))
    sources = [source for source, count in counts.items() for _ in range(count)]
    expected = dict(zip(SOURCES, (5041, 1795, 1215, 1669)))
    previous = None
    for epoch in range(10):
        sampler = FourSourceSampler(sources, seed=42 + epoch)
        assert sampler.steps == 1215 and len(sampler) == 9720
        assert sampler.source_counts == expected
        assert set(sampler) == set(range(9525))
        assert all(len(w) == len(set(w)) == 8 and {sources[i] for i in w} == set(SOURCES)
                   for w in sampler.windows)
        assert sampler.indices == FourSourceSampler(sources, seed=42 + epoch).indices
        assert sampler.indices != previous
        previous = sampler.indices
    assert sampler.normalizer(WEIGHTS) == pytest.approx(0.5449948559670782)


class FirstMatch(nn.Module):
    def forward(self, outputs, targets, **kwargs):
        return [(torch.arange(len(t['labels'])), torch.arange(len(t['labels']))) for t in targets]


def loss_kwargs():
    return dict(num_classes=8, matcher=FirstMatch(), class_weight=2., mask_weight=5., dice_weight=5.,
                no_object_weight=.1, num_points=8, oversample_ratio=3., importance_sample_ratio=.75,
                semantic_class_weights=[.535, .662, .948, 1.129, 2.09, .528, 1.062, 3.],
                expected_source_weight=.545)


@pytest.mark.parametrize('source', SOURCES)
def test_full_main_and_auxiliary_gradients_obey_source_weights(source):
    torch.manual_seed(7)
    out = {'pred_logits': torch.randn(1, 3, 9, requires_grad=True),
           'pred_masks': torch.randn(1, 3, 8, 8, requires_grad=True),
           'aux_outputs': [{'pred_logits': torch.randn(1, 3, 9, requires_grad=True),
                            'pred_masks': torch.randn(1, 3, 8, 8, requires_grad=True)}]}
    # No vehicle target: LoveDA must still take the identical ordinary loss path.
    targets = targets_from_semantic(torch.zeros(1, 8, 8, dtype=torch.long))
    reference = SourceWeightedSetCriterion(**loss_kwargs())
    mixed = FourSourceCriterion(source_weights=WEIGHTS, **loss_kwargs())
    base = reference(out, targets, ['original'], training=False, generator=torch.Generator().manual_seed(4))
    weighted = mixed(out, targets, [source], generator=torch.Generator().manual_seed(4))
    factor = WEIGHTS[source] / .545
    torch.testing.assert_close(weighted['loss_total'], base['loss_total'] * factor)
    tensors = [out['pred_logits'], out['pred_masks'], out['aux_outputs'][0]['pred_logits'], out['aux_outputs'][0]['pred_masks']]
    a = torch.autograd.grad(base['loss_total'], tensors, retain_graph=True)
    b = torch.autograd.grad(weighted['loss_total'], tensors)
    for old, new in zip(a, b):
        torch.testing.assert_close(new, old * factor)


def test_four_microbatches_equal_one_weighted_eight_image_gradient():
    torch.manual_seed(3)
    model = nn.Linear(3, 1)
    x = torch.randn(8, 3)
    weights = torch.tensor([.35, .7, .35, .5, .35, 1., .35, .7])
    normalizer = .545
    ((model(x).flatten().square() * weights).mean() / normalizer).backward()
    expected = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    for start in range(0, 8, 2):
        loss = (model(x[start:start + 2]).flatten().square() * weights[start:start + 2]).mean() / normalizer
        (loss / 4).backward()
    for p, gradient in zip(model.parameters(), expected):
        torch.testing.assert_close(p.grad, gradient)


def test_prepare_keeps_exact_old_manifest_and_distinguishes_loveda_names(tmp_path):
    def pair(directory, name, car=False):
        directory.mkdir(parents=True, exist_ok=True)
        image, mask = directory / (name + '_image.png'), directory / (name + '_mask.png')
        Image.new('RGB', (1024, 1024)).save(image)
        labels = np.ones((1024, 1024), dtype=np.uint8)
        if car:
            labels[0, 0] = 8
        Image.fromarray(labels).save(mask)
        return str(image), str(mask)
    a, b = pair(tmp_path / 'old', 'a'), pair(tmp_path / 'old', 'b', car=True)
    extra = pair(tmp_path / 'old', 'not_in_old_list', car=True)
    hard = pair(tmp_path / 'hard', 'a')
    old_manifest = tmp_path / 'old.json'
    old_manifest.write_text(json.dumps({'training_records': [[*a, 'original'], [*b, 'original'], [*hard, 'trainadd']]}))
    for area in ('Rural', 'Urban'):
        for sub in ('images_png', 'masks_png'):
            directory = tmp_path / 'LoveDA' / area / sub
            directory.mkdir(parents=True)
            Image.new('RGB' if sub == 'images_png' else 'L', (1024, 1024), 1).save(directory / 'same.png')
    config = {'loveda': {'original_manifest': str(old_manifest), 'root': str(tmp_path / 'LoveDA'),
                         'prepared_manifest': str(tmp_path / 'prepared.json')}}
    data = prepare_manifest(config)
    assert data['counts'] == {'train_no_car': 1, 'train_car': 1, 'trainadd': 1, 'loveda': 2}
    assert extra[0] not in {r['image'] for r in data['records']}
    assert len({r['id'] for r in data['records']}) == 5
    dataset = MixedDataset(data)
    assert dataset[1]['source'] == 'train_car' and dataset[1]['vehicle_after_augmentation']
    assert dataset[1]['semantic'][0, 0] == 7
    assert prepare_manifest(config) == data


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(1, 1)
        self.backbone.requires_grad_(False)
        self.classifier = nn.Linear(3, 27)
        self.masks = nn.Conv2d(3, 3, 1)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def assert_frozen(self):
        assert all(not p.requires_grad and p.grad is None for p in self.backbone.parameters())
        assert not self.backbone.training

    def forward(self, x):
        return {'pred_logits': self.classifier(x.mean((2, 3))).reshape(-1, 3, 9), 'pred_masks': self.masks(x)}


class TinyDataset:
    def __init__(self, sources):
        self.sources = sources

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, i):
        source = self.sources[i]
        has_car = source == 'train_car'
        return {'image': torch.full((3, 8, 8), (i + 1) / 100.),
                'semantic': torch.full((8, 8), 7 if has_car else 0, dtype=torch.long),
                'source': source, 'vehicle_after_augmentation': has_car}


def test_engine_accumulation_and_checkpoint_resume_match_uninterrupted(tmp_path):
    sources = [s for s, n in zip(SOURCES, (12, 4, 4, 4)) for _ in range(n)]
    dataset = TinyDataset(sources)
    config = {'seed': 42, 'training': {'physical_batch_size': 2, 'target_effective_batch': 8,
        'num_workers': 0, 'bf16': False, 'gradient_clip_norm': 1., 'log_every_steps': 100},
        'loveda': {'source_weights': WEIGHTS}}
    def setup():
        model = TinyModel().train()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        scheduler = PolynomialWarmupScheduler(optimizer, total_steps=6, warmup_steps=1,
            warmup_start_factor=.1, power=.9, min_learning_rate=1e-6)
        criterion = FourSourceCriterion(source_weights=WEIGHTS, **loss_kwargs())
        return model, optimizer, scheduler, criterion
    model, optimizer, scheduler, criterion = setup()
    result = train_epoch(config, model, dataset, FourSourceSampler(sources, seed=43), criterion,
                         optimizer, scheduler, torch.device('cpu'), epoch=1, global_step=0)
    assert result['global_step'] == scheduler.step_count == 3
    path = tmp_path / 'last.pt'
    signature = {'test': 'resume'}
    save_checkpoint(path, model, config=config, signature=signature, epoch=1, global_step=3,
        best_miou=None, best_epoch=None, bad_epochs=0, optimizer=optimizer, scheduler=scheduler)
    result = train_epoch(config, model, dataset, FourSourceSampler(sources, seed=44), criterion,
                         optimizer, scheduler, torch.device('cpu'), epoch=2, global_step=3)
    restored, opt2, sch2, crit2 = setup()
    restore_checkpoint(path, restored, signature=signature, optimizer=opt2, scheduler=sch2)
    resumed = train_epoch(config, restored, dataset, FourSourceSampler(sources, seed=44), crit2,
                          opt2, sch2, torch.device('cpu'), epoch=2, global_step=3)
    assert result['global_step'] == resumed['global_step'] == sch2.step_count == 6
    assert resumed['loss_total'] == pytest.approx(result['loss_total'])
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
    assert resumed['source_counts'] == dict(Counter(sources))


def test_main_writes_only_last_and_resumes_without_epoch_snapshots(tmp_path, monkeypatch):
    import signal
    import sys
    import loveda.train as training
    sources = [s for s in SOURCES for _ in range(4)]
    config = {'seed': 42, 'training': {'output_dir': str(tmp_path), 'initial_checkpoint': 'test_epoch25',
        'physical_batch_size': 2, 'target_effective_batch': 8, 'max_epochs': 2,
        'num_workers': 0, 'bf16': False, 'gradient_clip_norm': 1., 'log_every_steps': 100,
        'patience': None, 'learning_rate': 1e-3, 'weight_decay': .05, 'warmup_steps': 1,
        'warmup_start_factor': .1, 'poly_power': .9, 'min_learning_rate': 1e-6},
        'model': {'encoder': 'dino'}, 'validation': {'enabled': False}, 'augmentation': {},
        'loveda': {'source_weights': WEIGHTS, 'diagnostic_steps_per_epoch': None}}
    manifest = {'records': [{'source': s} for s in sources]}
    monkeypatch.setattr(training, 'load_config', lambda path: copy.deepcopy(config))
    monkeypatch.setattr(training, 'prepare_manifest', lambda *a, **kw: manifest)
    monkeypatch.setattr(training, 'make_signature', lambda c: {'test': 'last-only'})
    monkeypatch.setattr(training, 'build_model', lambda c: TinyModel())
    monkeypatch.setattr(training, 'load_epoch25', lambda *a: {'epoch': 25})
    monkeypatch.setattr(training, 'MixedDataset', lambda *a, **kw: TinyDataset(sources))
    monkeypatch.setattr(training, 'make_criterion', lambda c, normalizer:
        FourSourceCriterion(source_weights=WEIGHTS, **{**loss_kwargs(), 'expected_source_weight': normalizer}))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    old_signals = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        monkeypatch.setattr(sys, 'argv', ['train', '--device', 'cpu', '--stop-after-epoch', '1'])
        training.main()
        first = torch.load(tmp_path / 'last.pt', map_location='cpu', weights_only=False)
        assert first['epoch'] == 1 and first['global_step'] == 2 and 'optimizer' in first
        del first
        monkeypatch.setattr(sys, 'argv', ['train', '--device', 'cpu', '--resume', str(tmp_path / 'last.pt')])
        training.main()
    finally:
        for s, handler in old_signals.items():
            signal.signal(s, handler)
    final = torch.load(tmp_path / 'last.pt', map_location='cpu', weights_only=False)
    assert final['epoch'] == 2 and final['global_step'] == final['scheduler']['step_count'] == 4
    assert [p.name for p in tmp_path.glob('*.pt')] == ['last.pt']
    assert not list(tmp_path.glob('*.pth'))
    assert json.loads((tmp_path / 'status.json').read_text())['state'] == 'complete'
