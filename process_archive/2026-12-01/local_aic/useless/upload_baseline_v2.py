from __future__ import annotations

import argparse
import stat
from pathlib import Path, PurePosixPath

import paramiko


REMOTE_ROOT = PurePosixPath(
    "/root/autodl-tmp/aic/code3/baseline_v1/barren_weight_v2"
)


def parse_credentials(path: Path) -> tuple[str, int, str, str]:
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    parts = lines[0].split()
    port = int(parts[parts.index("-p") + 1])
    username, hostname = parts[-1].split("@", 1)
    return hostname, port, username, lines[1]


def ensure_directory(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
    current = PurePosixPath("/")
    for part in path.parts[1:]:
        current /= part
        try:
            attributes = sftp.stat(str(current))
        except FileNotFoundError:
            sftp.mkdir(str(current))
        else:
            if not stat.S_ISDIR(attributes.st_mode):
                raise ValueError(f"Remote parent is not a directory: {current}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("credentials", type=Path)
    parser.add_argument("local_root", type=Path)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    local_root = args.local_root.resolve(strict=True)
    files = sorted(path for path in local_root.rglob("*") if path.is_file())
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
            for local in files:
                relative = PurePosixPath(local.relative_to(local_root).as_posix())
                if ".." in relative.parts:
                    raise ValueError(f"Unsafe relative path: {relative}")
                remote = REMOTE_ROOT / relative
                ensure_directory(sftp, remote.parent)
                try:
                    sftp.stat(str(remote))
                except FileNotFoundError:
                    pass
                else:
                    if not args.replace:
                        raise FileExistsError(f"Refusing overwrite: {remote}")
                sftp.put(str(local), str(remote))
            print(f"UPLOADED_FILES={len(files)}")
            print(f"REMOTE_ROOT={REMOTE_ROOT}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
