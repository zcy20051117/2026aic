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


REMOTE_ROOT = PurePosixPath("/root/autodl-tmp/aic/code3/baseline_v1/barren_clean_hard_v4")
IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".cache", "outputs", "logs"}


def source_files(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and not any(part in IGNORED_DIRS for part in path.relative_to(root).parts)
        and path.suffix != ".pyc"
    )


def ensure_dir(sftp: paramiko.SFTPClient, destination: PurePosixPath) -> None:
    current = PurePosixPath("/")
    for part in destination.parts[1:]:
        current /= part
        try:
            attrs = sftp.stat(str(current))
        except FileNotFoundError:
            sftp.mkdir(str(current))
        else:
            if not stat.S_ISDIR(attrs.st_mode):
                raise ValueError(f"Remote parent is not a directory: {current}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy isolated clean/hard V4 code")
    parser.add_argument("credentials", type=Path)
    parser.add_argument("--replace", action="store_true", help="Back up existing V4 files before replacement")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    local_root = Path(__file__).parent / "barren_clean_hard_v4_staging"
    files = source_files(local_root)
    if not files:
        raise RuntimeError("No local V4 files found")
    print(f"LOCAL_FILES={len(files)} REMOTE_ROOT={REMOTE_ROOT}")
    if args.dry_run:
        return
    hostname, port, username, password = parse_credentials(args.credentials)
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    user_known_hosts = Path.home() / ".ssh" / "known_hosts"
    if user_known_hosts.is_file():
        client.load_host_keys(str(user_known_hosts))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(
            hostname=hostname, port=port, username=username, password=password,
            timeout=20, banner_timeout=20, auth_timeout=20,
            look_for_keys=False, allow_agent=False,
        )
        with client.open_sftp() as sftp:
            ensure_dir(sftp, REMOTE_ROOT)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            for local in files:
                relative = PurePosixPath(local.relative_to(local_root).as_posix())
                remote = REMOTE_ROOT / relative
                ensure_dir(sftp, remote.parent)
                try:
                    sftp.stat(str(remote))
                except FileNotFoundError:
                    pass
                else:
                    if not args.replace:
                        raise FileExistsError(f"Refusing to overwrite: {remote}")
                    sftp.rename(str(remote), f"{remote}.bak.{timestamp}")
                sftp.put(str(local), str(remote))
    finally:
        client.close()
    print(f"UPLOADED_FILES={len(files)}")


if __name__ == "__main__":
    main()
