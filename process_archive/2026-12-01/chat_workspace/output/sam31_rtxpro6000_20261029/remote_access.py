"""Local SSH helper. Credentials are read from user-provided files, never logged."""
from pathlib import Path
import re
import shlex
import sys
import paramiko


def credentials(which="target"):
    path = Path(r"D:\aic\ssh4.txt" if which == "target" else r"D:\aic\ssh.txt")
    lines = [x.strip() for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    command = next(x for x in lines if x.startswith("ssh "))
    args = shlex.split(command)
    user, host = next(x for x in args if "@" in x and not x.startswith("-")).rsplit("@", 1)
    port = int(args[args.index("-p") + 1]) if "-p" in args else 22
    password = re.sub(r"^(?:password|passwd|密码)\s*[:：=]\s*", "", next(x for x in lines if x != command), flags=re.I)
    return dict(hostname=host, port=port, username=user, password=password)


def connect(which="target"):
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(**credentials(which), timeout=25, auth_timeout=25, banner_timeout=25,
                   look_for_keys=False, allow_agent=False)
    client.get_transport().set_keepalive(30)
    return client


if __name__ == "__main__":
    client = connect(sys.argv[1] if len(sys.argv) > 1 else "target")
    try:
        command = sys.stdin.read()
        _, stdout, stderr = client.exec_command(command, timeout=120)
        print(stdout.read().decode("utf-8", errors="replace"), end="")
        print(stderr.read().decode("utf-8", errors="replace"), file=sys.stderr, end="")
        sys.exit(stdout.channel.recv_exit_status())
    finally:
        client.close()
