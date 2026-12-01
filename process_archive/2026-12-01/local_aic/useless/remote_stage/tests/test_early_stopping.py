from __future__ import annotations

from aic_sa2va.run_state import EarlyStopping


def test_patience_counts_scores_below_minimum_delta() -> None:
    stopping = EarlyStopping(patience=2, min_delta=0.001)
    assert stopping.update(0.30) == (True, False)
    assert stopping.update(0.3005) == (False, False)
    assert stopping.update(0.3007) == (False, True)
    assert stopping.best_score == 0.30


def test_real_improvement_resets_counter() -> None:
    stopping = EarlyStopping(patience=2, min_delta=0.001)
    stopping.update(0.30)
    stopping.update(0.3005)
    assert stopping.update(0.302) == (True, False)
    assert stopping.best_score == 0.302
    assert stopping.non_improving_epochs == 0
