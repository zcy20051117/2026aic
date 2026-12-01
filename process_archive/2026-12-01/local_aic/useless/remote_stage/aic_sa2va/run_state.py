from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class RunState:
    epoch: int = 0
    global_step: int = 0
    best_miou: float = float("-inf")
    best_epoch: int = -1
    non_improving_epochs: int = 0
    samples_seen: int = 0

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, int | float]) -> "RunState":
        return cls(**values)


class EarlyStopping:
    def __init__(
        self,
        *,
        patience: int,
        min_delta: float,
        best_score: float = float("-inf"),
        non_improving_epochs: int = 0,
    ) -> None:
        if patience < 1:
            raise ValueError("patience must be positive")
        if min_delta < 0:
            raise ValueError("min_delta must be non-negative")
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = best_score
        self.non_improving_epochs = non_improving_epochs

    def update(self, score: float) -> tuple[bool, bool]:
        improved = self.best_score == float("-inf") or score >= self.best_score + self.min_delta
        if improved:
            self.best_score = float(score)
            self.non_improving_epochs = 0
        else:
            self.non_improving_epochs += 1
        return improved, self.non_improving_epochs >= self.patience
