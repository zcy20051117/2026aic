from pathlib import Path

from upload_clean_hard_v4 import source_files


def test_source_files_excludes_copied_git_metadata(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret-ish metadata")
    (tmp_path / "aic_dino_m2f").mkdir()
    (tmp_path / "aic_dino_m2f" / "train.py").write_text("pass")

    assert [path.relative_to(tmp_path).as_posix() for path in source_files(tmp_path)] == [
        "aic_dino_m2f/train.py"
    ]
