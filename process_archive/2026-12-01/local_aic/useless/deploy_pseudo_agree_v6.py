from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import stat
import sys

import paramiko

HELPER_DIR = Path(r"D:\dt_xh03\scripts")
if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))
from ssh_readonly_probe import parse_credentials  # noqa: E402


LOCAL_ROOT = Path(__file__).parent / "pseudo_agree_v6_staging"
REMOTE_ROOT = PurePosixPath("/root/autodl-tmp/aic/code3/baseline_v1/pseudo_agree_v6")
EXTERNAL_ZIP = Path(r"D:\1User\AIC-2026-55632427_111_AIC-算法挑战赛（赛马制）_无人机低空航拍图像语义分割 (1).zip")
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", "outputs", "logs"}


def files_to_upload() -> list[Path]:
    return sorted(
        path for path in LOCAL_ROOT.rglob("*")
        if path.is_file()
        and not any(part in SKIP_DIRS for part in path.relative_to(LOCAL_ROOT).parts)
        and path.suffix != ".pyc"
        and ".bak." not in path.name
    )


def ensure_dir(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
    current = PurePosixPath("/")
    for part in path.parts[1:]:
        current /= part
        try:
            attrs = sftp.stat(str(current))
        except FileNotFoundError:
            sftp.mkdir(str(current))
        else:
            if not stat.S_ISDIR(attrs.st_mode):
                raise ValueError(f"Remote parent is not a directory: {current}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload isolated pseudo-agreement V6 code")
    parser.add_argument("credentials", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replace", action="store_true", help="Back up existing V6 files before replacing them")
    parser.add_argument("--skip-existing", action="store_true", help="Only fill missing V6 files")
    parser.add_argument("--item", action="append", help="Upload only this relative V6 path; repeat as needed")
    args = parser.parse_args()
    files = files_to_upload()
    if args.item:
        requested = set(args.item)
        files = [path for path in files if path.relative_to(LOCAL_ROOT).as_posix() in requested]
        if len(files) != len(requested):
            raise ValueError(f"Unknown deployment item: {sorted(requested - {path.relative_to(LOCAL_ROOT).as_posix() for path in files})}")
    print(f"LOCAL_FILES={len(files)} REMOTE_ROOT={REMOTE_ROOT}")
    print(f"EXTERNAL_ZIP_BYTES={EXTERNAL_ZIP.stat().st_size}")
    if args.dry_run:
        return
    hostname, port, username, password = parse_credentials(args.credentials)
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    known_hosts = Path.home() / ".ssh" / "known_hosts"
    if known_hosts.is_file():
        client.load_host_keys(str(known_hosts))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(
            hostname=hostname, port=port, username=username, password=password,
            timeout=20, banner_timeout=20, auth_timeout=20,
            look_for_keys=False, allow_agent=False,
        )
        with client.open_sftp() as sftp:
            ensure_dir(sftp, REMOTE_ROOT)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            for local in files:
                remote = REMOTE_ROOT / PurePosixPath(local.relative_to(LOCAL_ROOT).as_posix())
                ensure_dir(sftp, remote.parent)
                try:
                    sftp.stat(str(remote))
                except FileNotFoundError:
                    pass
                else:
                    if args.skip_existing:
                        continue
                    if not args.replace:
                        raise FileExistsError(f"Refusing to overwrite: {remote}")
                    sftp.rename(str(remote), f"{remote}.bak.{stamp}")
                sftp.put(str(local), str(remote))
            external_remote = REMOTE_ROOT / "inputs" / "submission_70_4.zip"
            ensure_dir(sftp, external_remote.parent)
            try:
                sftp.stat(str(external_remote))
            except FileNotFoundError:
                sftp.put(str(EXTERNAL_ZIP), str(external_remote))
            else:
                print(f"EXTERNAL_ZIP_ALREADY_PRESENT={external_remote}")
    finally:
        client.close()
    print(f"UPLOADED_FILES={len(files)} PLUS_EXTERNAL_ZIP=1")


if __name__ == "__main__":
    main()
