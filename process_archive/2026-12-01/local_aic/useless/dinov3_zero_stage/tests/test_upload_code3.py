from __future__ import annotations

from pathlib import PurePosixPath

import pytest

import upload_code3
from upload_code3 import resolve_remote


def test_resolve_remote_stays_inside_zero_root() -> None:
    assert resolve_remote("tests/test_preflight.py") == PurePosixPath(
        "/root/autodl-tmp/aic/code3/zero/tests/test_preflight.py"
    )


@pytest.mark.parametrize("value", ["/tmp/file.py", "../models/file.py", "tests/../../file.py"])
def test_resolve_remote_rejects_escape(value: str) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        resolve_remote(value)


def test_resolve_backup_stays_inside_zero_root_and_uses_timestamp() -> None:
    remote = resolve_remote("evaluate_zero.py")
    backup = upload_code3.resolve_backup(remote, "20260912T193000")
    assert backup == PurePosixPath(
        "/root/autodl-tmp/aic/code3/zero/evaluate_zero.py.bak-20260912T193000"
    )
