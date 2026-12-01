from __future__ import annotations

import argparse
import base64
import hashlib
import socket
import sys
import time
from pathlib import Path

import paramiko


HELPER_DIR = Path(r"D:\dt_xh03\scripts")
if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))

from ssh_readonly_probe import parse_credentials  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Execute a command over SSH with strict known-host verification"
    )
    parser.add_argument("credential_file", type=Path)
    parser.add_argument("command")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--scan-host-key",
        action="store_true",
        help="Print the presented host key type and SHA256 fingerprint, then exit",
    )
    args = parser.parse_args()

    hostname, port, username, password = parse_credentials(args.credential_file)
    if args.scan_host_key:
        sock = socket.create_connection((hostname, port), timeout=12)
        transport = paramiko.Transport(sock)
        try:
            transport.start_client(timeout=12)
            key = transport.get_remote_server_key()
            digest = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode("ascii").rstrip("=")
            print(f"host={hostname}")
            print(f"port={port}")
            print(f"key_type={key.get_name()}")
            print(f"sha256=SHA256:{digest}")
        finally:
            transport.close()
            sock.close()
        return

    client = paramiko.SSHClient()
    client.load_system_host_keys()
    user_known_hosts = Path.home() / ".ssh" / "known_hosts"
    if user_known_hosts.is_file():
        client.load_host_keys(str(user_known_hosts))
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
        _, stdout, stderr = client.exec_command(args.command, timeout=args.timeout)
        while not stdout.channel.exit_status_ready():
            if stdout.channel.recv_ready():
                print(stdout.channel.recv(65536).decode("utf-8", errors="replace"), end="")
            if stdout.channel.recv_stderr_ready():
                print(
                    stdout.channel.recv_stderr(65536).decode("utf-8", errors="replace"),
                    end="",
                )
            time.sleep(0.01)
        while stdout.channel.recv_ready():
            print(stdout.channel.recv(65536).decode("utf-8", errors="replace"), end="")
        while stdout.channel.recv_stderr_ready():
            print(stdout.channel.recv_stderr(65536).decode("utf-8", errors="replace"), end="")
        status = stdout.channel.recv_exit_status()
        print(f"\nREMOTE_EXIT_STATUS: {status}")
        if status != 0:
            raise SystemExit(status)
    finally:
        client.close()


if __name__ == "__main__":
    main()
