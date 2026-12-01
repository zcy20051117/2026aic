"""Upload selected baseline files to code4 using a verified SSH host key."""

import argparse
import sys
from pathlib import Path, PurePosixPath

import paramiko

HELPER_DIR = Path(r"D:\dt_xh03\scripts")
if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))
from ssh_readonly_probe import parse_credentials  # noqa: E402

LOCAL_ROOT = Path(r"D:\aic\baseline")
REMOTE_ROOT = PurePosixPath("/root/autodl-tmp/aic/code4/baseline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("credentials", type=Path)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    selected = []
    for filename in args.files:
        relative = PurePosixPath(filename)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            parser.error(f"unsafe path: {filename}")
        local = (LOCAL_ROOT / filename).resolve(strict=True)
        if LOCAL_ROOT not in local.parents or not local.is_file():
            parser.error(f"file outside local baseline: {filename}")
        selected.append((local, REMOTE_ROOT / relative))
    hostname, port, username, password = parse_credentials(args.credentials)
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    known_hosts = Path.home() / ".ssh" / "known_hosts"
    if known_hosts.is_file():
        client.load_host_keys(str(known_hosts))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(hostname=hostname, port=port, username=username, password=password,
                       timeout=20, banner_timeout=20, auth_timeout=20,
                       look_for_keys=False, allow_agent=False)
        with client.open_sftp() as sftp:
            for local, remote in selected:
                try:
                    sftp.stat(str(remote))
                except FileNotFoundError:
                    pass
                else:
                    if not args.replace:
                        raise FileExistsError(f"remote file already exists: {remote}")
                sftp.put(str(local), str(remote))
                print(f"UPLOADED {remote}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
