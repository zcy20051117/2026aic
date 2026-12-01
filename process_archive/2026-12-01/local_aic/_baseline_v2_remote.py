"""Small SSH bridge for the isolated baseline_v2 deployment.

Credentials are read from ssh.txt at runtime and never printed or stored here.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import posixpath

import paramiko


ROOT = Path(__file__).resolve().parent
SSH_INFO = ROOT / "ssh.txt"
REMOTE_PROJECT = "/root/autodl-tmp/aic/code3/baseline_v2"


def connection_details() -> tuple[str, int, str, str]:
    lines = [line.strip() for line in SSH_INFO.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(lines) != 2:
        raise ValueError("ssh.txt must contain an SSH command and one password line")
    match = re.fullmatch(r"ssh\s+-p\s+(\d+)\s+([^\s@]+)@([^\s]+)", lines[0])
    if match is None:
        raise ValueError("Unrecognized SSH command format in ssh.txt")
    return match.group(3), int(match.group(1)), match.group(2), lines[1]


def connect() -> paramiko.SSHClient:
    host, port, user, password = connection_details()
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=host,
        port=port,
        username=user,
        password=password,
        look_for_keys=False,
        allow_agent=False,
        timeout=15,
        auth_timeout=15,
        banner_timeout=15,
    )
    return client


def run_command(client: paramiko.SSHClient, command: str) -> int:
    stdin, stdout, stderr = client.exec_command(command, get_pty=False)
    stdin.close()
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    if out:
        sys.stdout.write(out)
    if err:
        sys.stderr.write(err)
    return stdout.channel.recv_exit_status()


def upload(client: paramiko.SSHClient, local: Path, remote: str) -> None:
    if not remote.startswith(REMOTE_PROJECT + "/"):
        raise ValueError("Uploads are restricted to baseline_v2")
    if not local.is_file():
        raise FileNotFoundError(local)
    sftp = client.open_sftp()
    try:
        sftp.put(str(local), remote)
    finally:
        sftp.close()


def upload_tree(client: paramiko.SSHClient, local_root: Path) -> None:
    if not local_root.is_dir():
        raise NotADirectoryError(local_root)
    with client.open_sftp() as sftp:
        for local in sorted(local_root.rglob("*")):
            if "__pycache__" in local.parts or local.suffix == ".pyc":
                continue
            relative = local.relative_to(local_root).as_posix()
            remote = posixpath.join(REMOTE_PROJECT, relative)
            if local.is_dir():
                try:
                    sftp.mkdir(remote)
                except OSError:
                    if not local.is_dir():
                        raise
            elif local.is_file():
                sftp.put(str(local), remote)
                print(f"uploaded {relative}")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("exec")
    run.add_argument("command")
    put = sub.add_parser("put")
    put.add_argument("local", type=Path)
    put.add_argument("remote")
    tree = sub.add_parser("puttree")
    tree.add_argument("local_root", type=Path)
    args = parser.parse_args()
    with connect() as client:
        if args.mode == "exec":
            return run_command(client, args.command)
        if args.mode == "puttree":
            upload_tree(client, args.local_root)
            return 0
        upload(client, args.local, args.remote)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
