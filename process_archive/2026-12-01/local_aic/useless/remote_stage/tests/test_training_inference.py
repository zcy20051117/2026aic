from __future__ import annotations

from types import SimpleNamespace

import torch

from aic_sa2va.training_inference import extract_seg_hidden_states


def test_extract_seg_hidden_states_matches_generated_seg_tokens() -> None:
    # Four generation steps, one layer per step, batch size one, hidden width two.
    hidden_states = tuple(
        (torch.tensor([[[float(step), float(step + 10)]]]),)
        for step in range(4)
    )
    output = SimpleNamespace(
        hidden_states=hidden_states,
        sequences=torch.tensor([[9, 7, 5, 7, 2]]),
    )
    selected = extract_seg_hidden_states(output, seg_token_id=7)
    torch.testing.assert_close(selected, torch.tensor([[1.0, 11.0], [3.0, 13.0]]))
