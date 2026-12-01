"""Remove the 164 low-confidence audited images from ssh4 split lists.

Run without --apply to report the planned changes.  With --apply it makes a
timestamped backup on the server and atomically replaces only the three split
files requested by the user.
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HTML_DIR = ROOT / "outputs" / "local_audit_v2" / "html"
HTML_FILES = (
    HTML_DIR / "confidence_060_to_070.html",
    HTML_DIR / "confidence_below_060.html",
)
SSH_HELPER = Path(r"D:\dt_xh03\scripts\ssh_remote_exec.py")
SSH_CREDENTIALS = Path(r"D:\aic\ssh4.txt")


def load_image_names() -> list[str]:
    names: set[str] = set()
    for page in HTML_FILES:
        names.update(re.findall(r"<h2>([^<]+)</h2>", page.read_text(encoding="utf-8")))
    if len(names) != 164:
        raise RuntimeError(f"Expected 164 unique images from the two HTML files, got {len(names)}")
    return sorted(names)


def remote_program(names: list[str], apply: bool) -> str:
    joined_names = ",".join(names)
    awk_program = r'''BEGIN {
        count = split(list, items, ",")
        for (i = 1; i <= count; i++) remove[items[i]] = 1
    }
    {
        name = $0
        sub(/\r$/, "", name)
        sub(/^.*\//, "", name)
        if (name in remove) { removed++; next }
        print $0
        kept++
    }
    END {
        printf "%s: total=%d, remove=%d, remaining=%d\n", file, NR, removed, kept > "/dev/stderr"
    }'''
    awk_call = "awk -v list={names} -v file=\"$f\" {program} \"$f\""
    rendered_awk = awk_call.format(names=shlex.quote(joined_names), program=shlex.quote(awk_program))
    if not apply:
        script = "set -e; cd /root/autodl-tmp/aic/splits/v1; for f in train.txt val.txt trainadd.txt; do " + rendered_awk + " >/dev/null; done; echo 'DRY RUN: no remote files changed'"
        return "bash -lc " + shlex.quote(script)

    script = (
        "set -e; cd /root/autodl-tmp/aic/splits/v1; "
        "backup=backup_before_remove_164_$(date +%Y%m%d_%H%M%S); mkdir \"$backup\"; "
        "for f in train.txt val.txt trainadd.txt; do "
        "tmp=$(mktemp .\"$f\".tmp.XXXXXX); "
        + rendered_awk
        + " > \"$tmp\"; cp -p \"$f\" \"$backup/$f\"; mv \"$tmp\" \"$f\"; done; "
        "echo \"APPLIED: backups saved in $(pwd)/$backup\""
    )
    return "bash -lc " + shlex.quote(script)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="back up and update the remote files")
    args = parser.parse_args()
    command = remote_program(load_image_names(), args.apply)
    result = subprocess.run(
        [sys.executable, str(SSH_HELPER), str(SSH_CREDENTIALS), command, "--timeout", "120"],
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
