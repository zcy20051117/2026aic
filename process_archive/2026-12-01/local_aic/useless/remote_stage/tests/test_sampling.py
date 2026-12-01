from __future__ import annotations

import pytest

from aic_sa2va.sampling import select_positive_class


def test_positive_selection_is_deterministic_and_present() -> None:
    present = (2, 3, 6, 8)
    selected = select_positive_class("0912.png", 3, present)
    assert selected in present
    assert selected == select_positive_class("0912.png", 3, present)
    assert len({select_positive_class("0912.png", epoch, present) for epoch in range(20)}) > 1


def test_selection_is_independent_of_present_id_order() -> None:
    assert select_positive_class("0912.png", 3, (8, 2, 6, 3)) == select_positive_class(
        "0912.png", 3, (2, 3, 6, 8)
    )


@pytest.mark.parametrize("present", [(), (1,), (0, 1), (9,)])
def test_selection_rejects_images_without_valid_foreground(present: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="foreground"):
        select_positive_class("empty.png", 0, present)

