"""Run server-to-server rsync; receive credentials over SSH stdin, keep in RAM."""
import json
import os
from pathlib import Path
import shlex
import sys
import time
import pexpect

ROOT = Path('/root/autodl-tmp/aic/sam31_train')

def run(config):
    (ROOT / 'model').mkdir(parents=True, exist_ok=True)
    operations = config.get('operations') or [
        ('datasets', ['/root/train', '/root/trainadd', '/root/test_3', '/root/splits'], '/root/'),
        ('base_weight', ['/root/autodl-tmp/aic/code4/sam3.1/model/sam3.1_multiplex.pt'], str(ROOT/'model')+'/'),
        ('sam3_source', ['/root/autodl-tmp/aic/code4/sam3.1/sam3-main'], str(ROOT)+'/'),
    ]
    report = {'started': time.time(), 'operations': []}
    for label, paths, destination in operations:
        Path(destination).mkdir(parents=True, exist_ok=True)
        print(f'START {label}', flush=True)
        ssh = f'ssh -p {int(config["port"])} -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30'
        sources = [f'{config["username"]}@{config["hostname"]}:{p}' for p in paths]
        args = ['-a', '--partial', '--info=progress2', '--stats', '-e', ssh, *sources, destination]
        child = pexpect.spawn('rsync', args, encoding='utf-8', timeout=120)
        # Only received data is logged; sent password is never logged.
        child.logfile_read = sys.stdout
        prompts = 0
        while True:
            event = child.expect([r'(?i)password:', pexpect.EOF, pexpect.TIMEOUT])
            if event == 0:
                prompts += 1
                if prompts > 1:
                    child.close(force=True)
                    raise RuntimeError('Source authentication failed')
                child.sendline(config['password'])
            elif event == 1:
                break
            elif not child.isalive():
                break
        child.close()
        if child.exitstatus != 0:
            raise RuntimeError(f'{label}: rsync exit={child.exitstatus} signal={child.signalstatus}')
        report['operations'].append({'name': label, 'complete': True, 'finished': time.time()})
        (ROOT/f'logs/{config.get("job", "transfer")}_status.json').write_text(json.dumps(report, indent=2))
    report['complete'] = True
    (ROOT/f'logs/{config.get("job", "transfer")}_status.json').write_text(json.dumps(report, indent=2))
    print('ALL_TRANSFERS_COMPLETE', flush=True)

if __name__ == '__main__':
    config = json.load(sys.stdin)
    (ROOT/'logs').mkdir(parents=True, exist_ok=True)
    pid = os.fork()
    if pid:
        print(json.dumps({'pid': pid}), flush=True)
        os._exit(0)
    os.setsid()
    log = os.open(str(ROOT/f'logs/{config.get("job", "transfer")}.log'), os.O_WRONLY|os.O_CREAT|os.O_APPEND, 0o600)
    null = os.open('/dev/null', os.O_RDONLY)
    os.dup2(null, 0); os.dup2(log, 1); os.dup2(log, 2)
    try:
        run(config)
    except Exception as exc:
        (ROOT/f'logs/{config.get("job", "transfer")}_error.json').write_text(json.dumps({'error':str(exc)}))
        raise
