import pytest
import torch

from aic_dino_m2f.engine.optim import PolynomialWarmupScheduler
from aic_dino_m2f.pseudo_full_v7 import (
    combine_source_losses,
    epoch_source_indices,
    grouped_criterion_losses,
    select_hard_names,
    pseudo_weight_at_step,
    should_stop_after_epoch,
)


def test_all_originals_and_valid_hard_variants_are_kept():
    train = ["a.png", "b.png", "c.png"]
    hard = select_hard_names(train, ["b.png", "c.png", "bad.png"], ["v.png"])
    assert hard == ["b.png", "c.png"]
    assert len(train) + len(hard) == 5
    with pytest.raises(ValueError, match="validation"):
        select_hard_names(train, ["v.png"], ["v.png"])


def test_epoch_uses_every_record_once_with_deterministic_shuffle():
    first = epoch_source_indices(1280, 5464, 1024, seed=42, epoch=1)
    second = epoch_source_indices(1280, 5464, 1024, seed=42, epoch=2)
    assert len(first) == 7768
    assert set(first) == set(range(7768))
    assert first == epoch_source_indices(1280, 5464, 1024, seed=42, epoch=1)
    assert first != second


def test_pseudo_weight_warmup_endpoints():
    assert pseudo_weight_at_step(0, warmup_steps=5180) == pytest.approx(.5)
    assert pseudo_weight_at_step(2590, warmup_steps=5180) == pytest.approx(1.25)
    assert pseudo_weight_at_step(5180, warmup_steps=5180) == pytest.approx(2.0)
    assert pseudo_weight_at_step(20000, warmup_steps=5180) == pytest.approx(2.0)


def test_pseudo_only_batch_retains_weight_in_gradient():
    value = torch.tensor(1.0, requires_grad=True)
    mu = (6488 + 1280 * 2.0) / 7768
    loss = combine_source_losses({"pseudo": (value, 3)}, pseudo_weight=2.0,
                                 pseudo_count=1280, labeled_count=6488)
    loss.backward()
    assert value.grad.item() == pytest.approx(2.0 / mu)


def test_mixed_batch_scales_each_source_by_global_normalizer():
    pseudo = torch.tensor(2.0, requires_grad=True)
    aic = torch.tensor(3.0, requires_grad=True)
    hard = torch.tensor(5.0, requires_grad=True)
    mu = (6488 + 1280 * 2.0) / 7768
    loss = combine_source_losses({"pseudo": (pseudo, 1), "aic": (aic, 1), "hard": (hard, 1)},
                                 pseudo_weight=2.0, pseudo_count=1280, labeled_count=6488)
    assert loss.item() == pytest.approx((4 + 3 + 5) / (3 * mu))
    loss.backward()
    assert pseudo.grad.item() == pytest.approx(2 / (3 * mu))
    assert aic.grad.item() == pytest.approx(1 / (3 * mu))
    assert hard.grad.item() == pytest.approx(1 / (3 * mu))


def test_grouped_criterion_preserves_all_sources():
    logits = torch.tensor([[2.0], [4.0], [6.0]], requires_grad=True)
    outputs = {"pred_logits": logits, "aux_outputs": [{"pred_logits": logits * 2}]}

    def criterion(group, targets):
        assert group["aux_outputs"][0]["pred_logits"].shape[0] == len(targets)
        return {"loss_total": group["pred_logits"].mean()}

    losses, source_losses = grouped_criterion_losses(
        outputs, [{}, {}, {}], ["pseudo", "aic", "hard"], criterion,
        pseudo_weight=2.0, pseudo_count=1280, labeled_count=6488,
    )
    assert source_losses == {"pseudo": 2.0, "aic": 4.0, "hard": 6.0}
    losses["loss_total"].backward()
    mu = (6488 + 1280 * 2.0) / 7768
    assert logits.grad[:, 0].tolist() == pytest.approx([2 / (3 * mu), 1 / (3 * mu), 1 / (3 * mu)])


def test_early_stopping_waits_until_epoch_four_and_two_bad_epochs():
    assert not should_stop_after_epoch(epoch=3, bad_epochs=2, patience=2, min_epochs=4)
    assert not should_stop_after_epoch(epoch=4, bad_epochs=1, patience=2, min_epochs=4)
    assert should_stop_after_epoch(epoch=4, bad_epochs=2, patience=2, min_epochs=4)


def test_learning_rate_warmup_and_decay_endpoints():
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.AdamW([parameter], lr=1e-5)
    scheduler = PolynomialWarmupScheduler(
        optimizer, total_steps=15540, warmup_steps=2590,
        warmup_start_factor=.1, power=.9, min_learning_rate=1e-6,
    )
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-6)
    scheduler.set_step_count(1295)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(5.5e-6)
    scheduler.set_step_count(2590)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-5)
    scheduler.set_step_count(15540)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-6)
