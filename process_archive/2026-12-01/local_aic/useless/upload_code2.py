"""Upload explicit local files under the dedicated remote AIC code2 root."""

from __future__ import annotations

import argparse
import stat
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import paramiko

from importlib.util import module_from_spec, spec_from_file_location


REMOTE_ROOT = PurePosixPath("/root/autodl-tmp/aic/code2")


def parse_credentials(path: Path):
    source = Path(r"D:\dt_xh03\scripts\ssh_readonly_probe.py")
    spec = spec_from_file_location("ssh_readonly_probe", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load credentials parser: {source}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse_credentials(path)


def ensure_dir(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
    current = PurePosixPath("/")
    for part in path.parts[1:]:
        current /= part
        try:
            mode = sftp.stat(str(current)).st_mode
        except FileNotFoundError:
            sftp.mkdir(str(current))
        else:
            if not stat.S_ISDIR(mode):
                raise ValueError(f"Remote parent is not a directory: {current}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("credential_file", type=Path)
    parser.add_argument("mapping", nargs="+", help="local_path::code2_relative_path")
    parser.add_argument("--backup-existing", action="store_true", help="rename an existing remote file to a timestamped sibling before upload")
    args = parser.parse_args()
    mappings: list[tuple[Path, PurePosixPath]] = []
    for raw in args.mapping:
        local_text, relative_text = raw.split("::", 1)
        local = Path(local_text).resolve()
        relative = PurePosixPath(relative_text)
        if not local.is_file() or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe upload mapping: {raw}")
        mappings.append((local, REMOTE_ROOT / relative))
    host, port, user, password = parse_credentials(args.credential_file)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(hostname=host, port=port, username=user, password=password,
                       timeout=12, banner_timeout=12, auth_timeout=12,
                       look_for_keys=False, allow_agent=False)
        with client.open_sftp() as sftp:
            for local, remote in mappings:
                try:
                    sftp.stat(str(remote))
                except FileNotFoundError:
                    pass
                else:
                    if not args.backup_existing:
                        raise FileExistsError(f"Refusing to overwrite remote file: {remote}")
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                    backup = PurePosixPath(f"{remote}.backup-{stamp}")
                    sftp.rename(str(remote), str(backup))
                    print(f"BACKED_UP {backup}")
                ensure_dir(sftp, remote.parent)
                sftp.put(str(local), str(remote))
                print(f"UPLOADED {remote}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
