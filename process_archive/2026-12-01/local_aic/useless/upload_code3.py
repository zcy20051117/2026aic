"""Upload explicit files only to the dedicated remote code3/zero workspace."""

from __future__ import annotations

import argparse
import stat
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path, PurePosixPath


REMOTE_ROOT = PurePosixPath("/root/autodl-tmp/aic/code3/zero")


def resolve_remote(relative_text: str) -> PurePosixPath:
    relative = PurePosixPath(relative_text)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Unsafe upload destination: {relative_text}")
    return REMOTE_ROOT / relative


def resolve_backup(remote: PurePosixPath, timestamp: str) -> PurePosixPath:
    if remote == REMOTE_ROOT or REMOTE_ROOT not in remote.parents:
        raise ValueError(f"Unsafe backup source: {remote}")
    if not timestamp or any(character not in "0123456789TZ" for character in timestamp):
        raise ValueError(f"Unsafe backup timestamp: {timestamp}")
    return remote.with_name(f"{remote.name}.bak-{timestamp}")


def _credential_parser():
    helper = Path(r"D:\dt_xh03\scripts\ssh_readonly_probe.py")
    spec = spec_from_file_location("ssh_readonly_probe", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load credentials parser: {helper}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse_credentials


def _ensure_remote_dir(sftp, path: PurePosixPath) -> None:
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
    import paramiko

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replace",
        action="store_true",
        help="rename each existing remote file to a timestamped backup before upload",
    )
    parser.add_argument("credential_file", type=Path)
    parser.add_argument("mapping", nargs="+", help="local_path::zero_relative_path")
    args = parser.parse_args()
    mappings: list[tuple[Path, PurePosixPath]] = []
    for raw in args.mapping:
        if "::" not in raw:
            raise ValueError(f"Invalid upload mapping: {raw}")
        local_text, relative_text = raw.split("::", 1)
        local = Path(local_text).resolve()
        if not local.is_file():
            raise FileNotFoundError(local)
        mappings.append((local, resolve_remote(relative_text)))

    hostname, port, username, password = _credential_parser()(args.credential_file)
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
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        with client.open_sftp() as sftp:
            for local, remote in mappings:
                _ensure_remote_dir(sftp, remote.parent)
                try:
                    sftp.stat(str(remote))
                except FileNotFoundError:
                    pass
                else:
                    if not args.replace:
                        raise FileExistsError(f"Refusing to overwrite remote file: {remote}")
                    backup = resolve_backup(remote, timestamp)
                    try:
                        sftp.stat(str(backup))
                    except FileNotFoundError:
                        pass
                    else:
                        raise FileExistsError(f"Backup already exists: {backup}")
                    sftp.rename(str(remote), str(backup))
                    print(f"BACKED_UP: {remote} -> {backup}")
                sftp.put(str(local), str(remote))
                print(f"UPLOADED: {remote}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
