from __future__ import annotations

import argparse
import stat
import sys
import uuid
from pathlib import Path, PurePosixPath

import paramiko


REMOTE_ROOT = PurePosixPath("/root/autodl-tmp/aic/code3/baseline_v1")
HELPER_DIR = Path(r"D:\dt_xh03\scripts")
if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))

from ssh_readonly_probe import parse_credentials  # noqa: E402


def resolve_remote(relative_text: str) -> PurePosixPath:
    relative = PurePosixPath(relative_text)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Unsafe upload destination: {relative_text}")
    return REMOTE_ROOT / relative


def ensure_remote_dir(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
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
    parser = argparse.ArgumentParser(description="Strict-host upload limited to baseline_v1")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("credential_file", type=Path)
    parser.add_argument("mapping", nargs="+", help="local_path::baseline_relative_path")
    args = parser.parse_args()

    mappings: list[tuple[Path, PurePosixPath]] = []
    for raw in args.mapping:
        local_text, relative_text = raw.split("::", 1)
        local = Path(local_text).resolve()
        if not local.is_file():
            raise FileNotFoundError(local)
        mappings.append((local, resolve_remote(relative_text)))

    hostname, port, username, password = parse_credentials(args.credential_file)
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    known_hosts = Path.home() / ".ssh" / "known_hosts"
    if known_hosts.is_file():
        client.load_host_keys(str(known_hosts))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())

    try:
        client.connect(
            hostname=hostname,
            port=port,
            username=username,
            password=password,
            timeout=20,
            banner_timeout=20,
            auth_timeout=20,
            look_for_keys=False,
            allow_agent=False,
        )
        with client.open_sftp() as sftp:
            for local, remote in mappings:
                ensure_remote_dir(sftp, remote.parent)
                try:
                    sftp.stat(str(remote))
                except FileNotFoundError:
                    pass
                else:
                    if not args.replace:
                        raise FileExistsError(f"Refusing to overwrite remote file: {remote}")
                    temporary = remote.with_name(f".{remote.name}.uploading-{uuid.uuid4().hex}")
                    sftp.put(str(local), str(temporary))
                    sftp.posix_rename(str(temporary), str(remote))
                    print(f"REPLACED: {remote}")
                    continue
                sftp.put(str(local), str(remote))
                print(f"UPLOADED: {remote}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
