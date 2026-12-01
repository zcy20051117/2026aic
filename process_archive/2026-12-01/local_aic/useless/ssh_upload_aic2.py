from __future__ import annotations

import argparse
import stat
from pathlib import Path, PurePosixPath

import paramiko

from importlib.util import module_from_spec, spec_from_file_location


def load_credential_parser():
    helper = Path(r"D:\dt_xh03\scripts\ssh_readonly_probe.py")
    spec = spec_from_file_location("ssh_readonly_probe", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load credential helper: {helper}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse_credentials


REMOTE_ROOT = PurePosixPath("/root/autodl-tmp/aic/code")


def ensure_dir(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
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
    parser.add_argument("credential_file", type=Path)
    parser.add_argument("mapping", nargs="+", help="local_path::remote_relative_path")
    args = parser.parse_args()
    mappings: list[tuple[Path, PurePosixPath]] = []
    for raw in args.mapping:
        local_text, remote_text = raw.split("::", 1)
        local = Path(local_text).resolve()
        relative = PurePosixPath(remote_text)
        if not local.is_file() or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe upload mapping: {raw}")
        mappings.append((local, REMOTE_ROOT / relative))
    hostname, port, username, password = load_credential_parser()(args.credential_file)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(hostname=hostname, port=port, username=username, password=password,
                       timeout=12, banner_timeout=12, auth_timeout=12,
                       look_for_keys=False, allow_agent=False)
        with client.open_sftp() as sftp:
            for local, remote in mappings:
                ensure_dir(sftp, remote.parent)
                sftp.put(str(local), str(remote))
                print(f"UPLOADED: {remote}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
