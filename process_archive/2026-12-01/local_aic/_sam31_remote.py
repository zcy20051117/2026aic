"""SSH deployment helper scoped to the user's SAM3.1 project."""
from pathlib import Path
import argparse
import posixpath
from _baseline_v2_remote import connect, run_command

REMOTE_ROOT = "/root/autodl-tmp/aic/code4/sam3.1"

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("exec")
    run.add_argument("command")
    put = sub.add_parser("put")
    put.add_argument("local", type=Path)
    put.add_argument("remote")
    args = parser.parse_args()
    with connect() as client:
        if args.action == "exec":
            return run_command(client, args.command)
        remote = posixpath.normpath(args.remote)
        if not remote.startswith(REMOTE_ROOT + "/"):
            raise ValueError("Upload destination is outside the SAM3.1 project")
        with client.open_sftp() as sftp:
            sftp.put(str(args.local), remote)
        print("Uploaded", args.local.name, "to", remote)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
