import argparse, pathlib, re, sys, paramiko

def connect(credential_file=r'D:\aic\ssh.txt', accept_new=False):
    lines=pathlib.Path(credential_file).read_text().splitlines()
    m=re.fullmatch(r'ssh\s+-p\s+(\d+)\s+([^@\s]+)@([^\s]+)',lines[0].strip())
    c=paramiko.SSHClient(); c.load_system_host_keys()
    c.load_host_keys(str(pathlib.Path.home()/'.ssh'/'known_hosts'))
    if accept_new:c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(m[3],port=int(m[1]),username=m[2],password=lines[1].strip(),timeout=20)
    return c

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--command');p.add_argument('--upload',nargs=2);p.add_argument('--download',nargs=2)
    p.add_argument('--credentials',default=r'D:\aic\ssh.txt');p.add_argument('--accept-new',action='store_true')
    a=p.parse_args();c=connect(a.credentials,a.accept_new)
    if a.upload or a.download:
        s=c.open_sftp()
        if a.upload:s.put(*a.upload)
        else:s.get(*a.download)
        s.close()
    else:
        _,o,e=c.exec_command(a.command or sys.stdin.read(),timeout=1800)
        while not o.channel.exit_status_ready() or o.channel.recv_ready() or o.channel.recv_stderr_ready():
            import select
            select.select([o.channel],[],[],1)
            if o.channel.recv_ready():print(o.channel.recv(65536).decode(errors='replace'),end='',flush=True)
            if o.channel.recv_stderr_ready():print(o.channel.recv_stderr(65536).decode(errors='replace'),end='',flush=True)
        result=o.channel.recv_exit_status();c.close();sys.exit(result)
    c.close()
