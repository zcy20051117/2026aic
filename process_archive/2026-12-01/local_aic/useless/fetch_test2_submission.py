"""Fetch the completed Test2 submission ZIP with strict SSH host-key verification."""

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import paramiko

HELPER_DIR = Path(r"D:\dt_xh03\scripts")
if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))
from ssh_readonly_probe import parse_credentials  # noqa: E402

REMOTE_ROOT = "/root/autodl-tmp/aic/code4/baseline/outputs/test2_weight2_plain"
LOCAL_ZIP = Path(r"D:\aic\test2_weight2_plain_submission.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("credentials", type=Path)
    args = parser.parse_args()
    if LOCAL_ZIP.exists():
        raise FileExistsError(f"will not overwrite an existing local ZIP: {LOCAL_ZIP}")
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
            with sftp.open(f"{REMOTE_ROOT}/submission_report.json", "r") as handle:
                report = json.loads(handle.read().decode("utf-8"))
            if report.get("status") != "TEST2_ZIP_READY" or report.get("entries") != 1300:
                raise RuntimeError("remote Test2 submission report is incomplete")
            remote = f"{REMOTE_ROOT}/submission.zip"
            if sftp.stat(remote).st_size != report["zip_bytes"]:
                raise RuntimeError("remote ZIP size differs from completion report")
            temporary = LOCAL_ZIP.with_name(LOCAL_ZIP.name + ".part")
            last_notice = -1

            def progress(received, total):
                nonlocal last_notice
                checkpoint = received // (64 * 1024 * 1024)
                if checkpoint != last_notice or received == total:
                    last_notice = checkpoint
                    print(f"download {received / 2**20:.1f}/{total / 2**20:.1f} MiB", flush=True)

            sftp.get(remote, str(temporary), callback=progress)
    finally:
        client.close()
    digest = hashlib.sha256()
    with temporary.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != report["zip_sha256"]:
        raise RuntimeError("local ZIP SHA256 differs from server completion report")
    with zipfile.ZipFile(temporary) as archive:
        expected = {f"test2_{index}.png" for index in range(1, 1301)}
        if set(archive.namelist()) != expected or archive.testzip() is not None:
            raise RuntimeError("local ZIP entries or CRC validation failed")
    os.replace(temporary, LOCAL_ZIP)
    print(json.dumps({"status": "LOCAL_TEST2_ZIP_READY", "path": str(LOCAL_ZIP),
                      "bytes": LOCAL_ZIP.stat().st_size,
                      "sha256": digest.hexdigest(), "entries": 1300}), flush=True)


if __name__ == "__main__":
    main()
