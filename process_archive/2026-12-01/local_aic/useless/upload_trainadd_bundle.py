"""Upload the prepared trainadd bundle to the verified AutoDL host."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import paramiko

HELPER_DIR = Path(r"D:\dt_xh03\scripts")
if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))
from ssh_readonly_probe import parse_credentials  # noqa: E402

ROOT = Path(r"D:\aic")
REMOTE_ROOT = "/root/autodl-tmp/aic"
REMOTE_IMAGES = REMOTE_ROOT + "/trainadd"
REMOTE_STAGE = REMOTE_IMAGES + "/.trainadd_1027.tar.uploading"
REMOTE_SPLIT = REMOTE_ROOT + "/splits/v1/trainadd.txt"


def run(client, command, timeout=300):
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    out, err = stdout.read().decode(), stderr.read().decode()
    status = stdout.channel.recv_exit_status()
    if status:
        raise RuntimeError(f"remote command failed ({status}): {command}\n{err}\n{out}")
    return out.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("credentials", type=Path)
    parser.add_argument("--finalize", action="store_true",
                        help="finish a verified staged upload after interruption")
    args = parser.parse_args()
    archive = ROOT / "dataset/trainadd_1027.tar"
    split = ROOT / "splits/v1/trainadd.txt"
    bundle = json.loads((ROOT / "dataset/trainadd_1027_bundle.json").read_text())
    if not archive.is_file() or not split.is_file():
        raise FileNotFoundError("prepared archive or trainadd split is missing")
    names = split.read_text(encoding="utf-8").splitlines()
    if len(names) != bundle["image_count"] or len(set(names)) != len(names):
        raise ValueError("local trainadd split count changed")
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
            try:
                sftp.stat(REMOTE_SPLIT)
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError(f"remote split already exists: {REMOTE_SPLIT}")
            existing = set(sftp.listdir(REMOTE_IMAGES)) - {Path(REMOTE_STAGE).name}
            if existing and not args.finalize:
                raise FileExistsError(f"remote trainadd directory is not empty: {sorted(existing)[:3]}")
            last_report = [0]

            def progress(done, total):
                step = done // (200 * 1024 * 1024)
                if step > last_report[0] or done == total:
                    last_report[0] = step
                    print(f"uploaded {done}/{total} bytes", flush=True)

            if not args.finalize:
                sftp.put(str(archive), REMOTE_STAGE, callback=progress, confirm=True)
            remote_hash = run(client, f"sha256sum {REMOTE_STAGE}", timeout=180).split()[0]
            if remote_hash != bundle["archive_sha256"]:
                raise ValueError(f"archive checksum mismatch: {remote_hash}")
            print("archive SHA256 verified", flush=True)
            run(client, f"tar -xf {REMOTE_STAGE} -C {REMOTE_IMAGES}", timeout=600)
            print("archive extracted", flush=True)
            validation = (
                "/root/autodl-tmp/aic/code4/.conda-internimage/bin/python -c 'from pathlib import Path; "
                "root=Path(\"/root/autodl-tmp/aic\"); "
                "names=Path(\"/root/autodl-tmp/aic/splits/v1/train.txt\").read_text().splitlines(); "
                "images=list((root/\"trainadd\").glob(\"*.png\")); "
                "missing=[p.name for p in images if p.name not in names or "
                "not (root/\"train/masks\"/p.name).is_file()]; "
                "assert len(images)==1027 and not missing, (len(images),missing[:3]); "
                "print(\"VALIDATED 1027 TRAINADD IMAGES AND MASKS\")'"
            )
            print(run(client, validation), flush=True)
            stage_split = REMOTE_SPLIT + ".uploading"
            sftp.put(str(split), stage_split, confirm=True)
            local_split_hash = hashlib.sha256(split.read_bytes()).hexdigest()
            remote_split_hash = run(client, f"sha256sum {stage_split}").split()[0]
            if local_split_hash != remote_split_hash:
                raise ValueError("split checksum mismatch")
            sftp.rename(stage_split, REMOTE_SPLIT)
            print(f"split uploaded: {REMOTE_SPLIT}", flush=True)
            sftp.remove(REMOTE_STAGE)
            print("upload complete", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
