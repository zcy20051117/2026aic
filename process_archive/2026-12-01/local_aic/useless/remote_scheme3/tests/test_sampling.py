from __future__ import annotations

import pytest

from aic_sa2va.sampling import select_positive_class, select_training_query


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


def test_training_query_prioritizes_present_foreground() -> None:
    query = select_training_query("mixed.png", 0, (2, 7), has_background=True)
    assert query.class_id in (2, 7)
    assert query.positive is True
    assert query.mode == "foreground_positive"


def test_pure_background_query_alternates_deterministically() -> None:
    queries = [
        select_training_query("bg.png", epoch, (), has_background=True)
        for epoch in range(8)
    ]
    assert {query.mode for query in queries[:2]} == {
        "background_positive",
        "foreground_absent",
    }
    assert all(query.class_id == 1 for query in queries if query.positive)
    absent = [query.class_id for query in queries if not query.positive]
    assert all(class_id in range(2, 9) for class_id in absent)
    assert len(set(absent)) > 1
    assert queries == [
        select_training_query("bg.png", epoch, (), has_background=True)
        for epoch in range(8)
    ]


def test_training_query_rejects_ignore_only_and_invalid_foreground_ids() -> None:
    with pytest.raises(ValueError, match="no valid training pixels"):
        select_training_query("ignore.png", 0, (), has_background=False)
    with pytest.raises(ValueError, match="foreground"):
        select_training_query("invalid.png", 0, (9,), has_background=True)
    with pytest.raises(ValueError, match="non-negative"):
        select_training_query("bg.png", -1, (), has_background=True)
