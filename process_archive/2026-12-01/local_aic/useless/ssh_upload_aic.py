from __future__ import annotations

import argparse
import stat
from pathlib import Path, PurePosixPath

import paramiko


ALLOWED_ROOT = PurePosixPath("/root/autodl-tmp/aic/code2")


def parse_credentials(path: Path) -> tuple[str, int, str, str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    parts = lines[0].split()
    port = int(parts[parts.index("-p") + 1])
    username, hostname = parts[-1].split("@", 1)
    return hostname, port, username, lines[1]


def ensure_directory(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
    current = PurePosixPath("/")
    for part in path.parts[1:]:
        current /= part
        try:
            attrs = sftp.stat(str(current))
            if not stat.S_ISDIR(attrs.st_mode):
                raise ValueError(f"Remote path is not a directory: {current}")
        except FileNotFoundError:
            sftp.mkdir(str(current))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("credentials", type=Path)
    parser.add_argument("local", type=Path)
    parser.add_argument("remote", type=PurePosixPath)
    args = parser.parse_args()

    local = args.local.resolve()
    remote = args.remote
    if not local.is_file():
        raise FileNotFoundError(local)
    if not remote.is_absolute() or (remote != ALLOWED_ROOT and ALLOWED_ROOT not in remote.parents):
        raise ValueError(f"Remote destination must stay below {ALLOWED_ROOT}")

    hostname, port, username, password = parse_credentials(args.credentials)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            hostname=hostname,
            port=port,
            username=username,
            password=password,
            timeout=12,
            banner_timeout=12,
            auth_timeout=12,
            look_for_keys=False,
            allow_agent=False,
        )
        with client.open_sftp() as sftp:
            ensure_directory(sftp, remote.parent)
            sftp.put(str(local), str(remote))
            print(f"UPLOADED: {remote}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
