from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import stat
import sys
import tarfile
from pathlib import Path, PurePosixPath

import paramiko


BUNDLE_NAME = "yolo26l_sem_baseline_v1_repro"
REMOTE_BACKUPS = PurePosixPath("/root/autodl-tmp/aic/backups")
REMOTE_BUILDER = REMOTE_BACKUPS / ".build_yolo26l_sem_baseline_v1.py"
REMOTE_ARCHIVE = REMOTE_BACKUPS / f"{BUNDLE_NAME}.tar.gz"
REMOTE_SIDECAR = REMOTE_BACKUPS / f"{BUNDLE_NAME}.tar.gz.sha256"


def load_credential_parser():
    helper = Path(r"D:\dt_xh03\scripts\ssh_readonly_probe.py")
    spec = importlib.util.spec_from_file_location("ssh_readonly_probe", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the existing secure credential parser")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.parse_credentials


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_remote_dir(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
    current = PurePosixPath("/")
    for part in path.parts[1:]:
        current /= part
        try:
            attrs = sftp.stat(str(current))
            if not stat.S_ISDIR(attrs.st_mode):
                raise RuntimeError(f"Remote path is not a directory: {current}")
        except FileNotFoundError:
            sftp.mkdir(str(current))


def verify_internal_manifest(bundle_root: Path) -> dict:
    manifest = bundle_root / "MANIFEST.sha256"
    lines = [line for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    listed: set[str] = set()
    for line in lines:
        digest, relative = line.split("  ", 1)
        rel_path = Path(*PurePosixPath(relative).parts)
        if rel_path.is_absolute() or ".." in rel_path.parts or relative == "MANIFEST.sha256":
            raise RuntimeError(f"Unsafe manifest entry: {relative}")
        actual = sha256_file(bundle_root / rel_path)
        if actual != digest:
            raise RuntimeError(f"Local internal manifest mismatch: {relative}")
        listed.add(PurePosixPath(relative).as_posix())
    actual_files = {
        PurePosixPath(*path.relative_to(bundle_root).parts).as_posix()
        for path in bundle_root.rglob("*")
        if path.is_file() and path.name != "MANIFEST.sha256"
    }
    if listed != actual_files:
        raise RuntimeError(f"Local manifest set mismatch: {len(listed)} != {len(actual_files)}")
    return {"status": "PASS", "files_verified": len(listed)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("credential_file", type=Path)
    parser.add_argument("local_backup_root", type=Path)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--launch-background", action="store_true")
    args = parser.parse_args()
    if args.download_only and args.launch_background:
        raise ValueError("--download-only and --launch-background are mutually exclusive")

    local_root = args.local_backup_root.resolve()
    local_archive = local_root / REMOTE_ARCHIVE.name
    local_sidecar = local_root / REMOTE_SIDECAR.name
    local_bundle = local_root / BUNDLE_NAME
    local_verify_temp = local_root / f".{BUNDLE_NAME}_extracting"
    for path in (local_archive, local_sidecar, local_bundle, local_verify_temp):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing local backup path: {path}")

    parse_credentials = load_credential_parser()
    hostname, port, username, password = parse_credentials(args.credential_file)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            hostname=hostname,
            port=port,
            username=username,
            password=password,
            timeout=15,
            banner_timeout=15,
            auth_timeout=15,
            look_for_keys=False,
            allow_agent=False,
        )
        with client.open_sftp() as sftp:
            ensure_remote_dir(sftp, REMOTE_BACKUPS)
            if not args.download_only:
                local_builder = Path(__file__).with_name("remote_build_bundle.py")
                try:
                    sftp.stat(str(REMOTE_BUILDER))
                except FileNotFoundError:
                    pass
                else:
                    raise FileExistsError(f"Remote temporary builder already exists: {REMOTE_BUILDER}")
                sftp.put(str(local_builder), str(REMOTE_BUILDER))

        if args.launch_background:
            command = (
                ". /root/autodl-tmp/aic/code/env.sh; "
                f"nohup python {REMOTE_BUILDER} > {REMOTE_BACKUPS}/.build_yolo26l_sem_baseline_v1.log "
                "2>&1 < /dev/null & echo BACKGROUND_BUILD_PID=$!"
            )
            _stdin, stdout, stderr = client.exec_command(command)
            output = stdout.read().decode(errors="replace")
            error_text = stderr.read().decode(errors="replace")
            exit_status = stdout.channel.recv_exit_status()
            if output:
                print(output, end="")
            if error_text:
                print(error_text, file=sys.stderr)
            if exit_status != 0:
                raise RuntimeError(f"Could not launch remote builder: {exit_status}")
            return

        if not args.download_only:
            command = (
                ". /root/autodl-tmp/aic/code/env.sh; "
                f"python {REMOTE_BUILDER}"
            )
            _stdin, stdout, stderr = client.exec_command(command)
            for line in iter(stdout.readline, ""):
                print(line, end="", flush=True)
            error_text = stderr.read().decode(errors="replace")
            exit_status = stdout.channel.recv_exit_status()
            if error_text:
                print(error_text, file=sys.stderr)
            if exit_status != 0:
                raise RuntimeError(f"Remote builder failed with exit status {exit_status}")

        local_root.mkdir(parents=True, exist_ok=True)
        with client.open_sftp() as sftp:
            sftp.get(str(REMOTE_ARCHIVE), str(local_archive))
            sftp.get(str(REMOTE_SIDECAR), str(local_sidecar))
            try:
                sftp.remove(str(REMOTE_BUILDER))
            except FileNotFoundError:
                pass
    finally:
        client.close()
        password = None

    sidecar_parts = local_sidecar.read_text(encoding="ascii").strip().split()
    if len(sidecar_parts) != 2 or sidecar_parts[1] != local_archive.name:
        raise RuntimeError("Invalid downloaded SHA-256 sidecar")
    server_sha = sidecar_parts[0]
    local_sha = sha256_file(local_archive)
    if local_sha != server_sha:
        raise RuntimeError(f"Server/local archive SHA mismatch: {server_sha} != {local_sha}")
    print(f"LOCAL_ARCHIVE_SHA256={local_sha}")

    local_verify_temp.mkdir()
    try:
        with tarfile.open(local_archive, "r:gz") as archive:
            names = archive.getnames()
            if not names or any(name.split("/", 1)[0] != BUNDLE_NAME for name in names):
                raise RuntimeError("Downloaded archive top-level is invalid")
            archive.extractall(local_verify_temp, filter="data")
        extracted = local_verify_temp / BUNDLE_NAME
        internal = verify_internal_manifest(extracted)

        critical = [
            "README_REPRODUCE.md",
            "EXPERIMENT_SUMMARY.json",
            "code/train/train_yolo26l_sem.py",
            "code/common/custom_semantic.py",
            "code/inference/infer_test1.py",
            "code/inference/validate_submission.py",
            "models/yolo26l-sem.pt",
            "weights/best.pt",
            "weights/last.pt",
            "split/fold_assignment.csv",
            "results/epoch_metrics.csv",
            "logs/yolo26l_sem_baseline_v1.log",
            "environment/requirements-lock.txt",
        ]
        missing = [relative for relative in critical if not (extracted / Path(*PurePosixPath(relative).parts)).is_file()]
        if missing:
            raise RuntimeError("Missing critical local files: " + ", ".join(missing))

        summary = json.loads((extracted / "EXPERIMENT_SUMMARY.json").read_text(encoding="utf-8"))
        if (
            summary.get("task") != "semantic"
            or summary.get("model") != "yolo26l-sem.pt"
            or summary.get("train_count") != 5597
            or summary.get("validation_count") != 1399
            or summary.get("split_version") != "v1"
            or summary.get("best_epoch") != 63
            or abs(float(summary.get("best_miou")) - 0.80734) > 1e-8
        ):
            raise RuntimeError("Local extracted experiment identity check failed")

        shutil.move(str(extracted), str(local_bundle))
    finally:
        if local_verify_temp.exists():
            shutil.rmtree(local_verify_temp)

    report = {
        "status": "SUCCESS",
        "local_archive": str(local_archive),
        "archive_size_bytes": local_archive.stat().st_size,
        "server_archive_sha256": server_sha,
        "local_archive_sha256": local_sha,
        "archive_sha_match": True,
        "local_extracted_directory": str(local_bundle),
        "internal_manifest": internal,
        "critical_files": "PASS",
        "experiment_identity": {
            "task": summary["task"],
            "model": summary["model"],
            "best_epoch": summary["best_epoch"],
            "best_miou": summary["best_miou"],
        },
    }
    report_path = local_root / f"{BUNDLE_NAME}_LOCAL_VERIFICATION.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
