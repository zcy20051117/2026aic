"""One-shot epoch-boundary handoff of the already-running legacy trainer.

The old process keeps its in-memory work until an atomic complete-epoch
checkpoint appears. Only then is it stopped and replaced by the last.pt trainer.
"""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def identity(pid):
    try:
        directory = Path('/proc') / str(pid)
        fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'start_ticks': fields[19], 'state': fields[0],
                'args': (directory / 'cmdline').read_bytes().split(b'\0')}
    except FileNotFoundError:
        return None


def fingerprint(path):
    st = path.stat()
    return st.st_ino, st.st_mtime_ns, st.st_size


def checkpoint_metadata(path, output, steps):
    import torch
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('format') != 'aic_dual_m2f_v1':
        raise ValueError('Unexpected checkpoint format')
    if Path(payload['config']['training']['output_dir']).resolve() != output:
        raise ValueError('Checkpoint belongs to another experiment')
    if not all(k in payload for k in ('optimizer', 'scheduler', 'rng', 'downstream', 'metrics_row')):
        raise ValueError('Checkpoint does not contain all recovery state')
    epoch, step = payload['epoch'], payload['global_step']
    if step != epoch * steps or step != payload['scheduler']['step_count']:
        raise ValueError('Checkpoint is not a complete epoch with a matching optimizer schedule')
    return {'epoch': epoch, 'global_step': step, 'scheduler_step': payload['scheduler']['step_count'],
            'optimizer_lrs': [group['lr'] for group in payload['optimizer']['param_groups']]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-pid', required=True, type=int)
    parser.add_argument('--pgid', required=True, type=int)
    parser.add_argument('--target-epoch', required=True, type=int)
    args = parser.parse_args()
    output = (HERE / 'outputs/dino25_loveda10').resolve(strict=True)
    config = (HERE / 'config.yaml').resolve(strict=True)
    legacy, canonical = output / 'last.pth', output / 'last.pt'
    report_path = HERE / 'last_only_transition.json'
    report = {'old_pid': args.old_pid, 'old_pgid': args.pgid, 'target_epoch': args.target_epoch,
              'controller_pid': os.getpid(), 'checkpoint': str(canonical)}

    def publish(state, **values):
        report.update(state=state, updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), **values)
        temporary = report_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        os.replace(temporary, report_path)
        print(json.dumps(report, ensure_ascii=False), flush=True)

    with (HERE / '.last_only_transition.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = identity(args.old_pid)
        if not original or b'loveda.train' not in original['args'] or str(config).encode() not in original['args']:
            raise RuntimeError('Old PID is not the specified formal trainer')
        if os.getpgid(args.old_pid) != args.pgid:
            raise RuntimeError('Old trainer process group differs')
        if canonical.exists():
            raise FileExistsError('last.pt already exists; inspect the previous transition first')
        steps = json.loads((output / 'run_manifest.json').read_text())['steps']
        before = checkpoint_metadata(legacy, output, steps)
        if before['epoch'] + 1 != args.target_epoch:
            raise ValueError('Target must be the currently incomplete epoch')
        initial = fingerprint(legacy)

        def same_process():
            now = identity(args.old_pid)
            return now is not None and now['start_ticks'] == original['start_ticks']

        stopped_at_boundary = False
        new_process = None
        progressed = None
        try:
            publish('waiting_epoch_boundary', saved_before=before,
                    policy='preserve in-memory progress; restart only after the current epoch is saved')
            os.killpg(args.pgid, signal.SIGCONT)
            deadline = time.monotonic() + 3 * 60 * 60
            while time.monotonic() < deadline:
                if fingerprint(legacy) != initial:
                    if same_process():
                        os.killpg(args.pgid, signal.SIGSTOP)
                        stopped_at_boundary = True
                    metadata = checkpoint_metadata(legacy, output, steps)
                    if metadata['epoch'] < args.target_epoch:
                        raise RuntimeError('A changed checkpoint did not reach the required epoch')
                    break
                if not same_process():
                    raise RuntimeError('Old trainer exited before saving the requested epoch')
                time.sleep(.2)
            else:
                raise TimeoutError('No completed epoch checkpoint appeared within three hours')
            publish('stopping_old_trainer', saved_checkpoint=metadata)
            if same_process():
                # Queue the graceful interrupt while frozen, then release the group.
                os.kill(args.old_pid, signal.SIGTERM)
                os.killpg(args.pgid, signal.SIGCONT)
                stopped_at_boundary = False
                deadline = time.monotonic() + 120
                while same_process() and time.monotonic() < deadline:
                    time.sleep(.2)
                if same_process():
                    raise TimeoutError('Old trainer did not exit after its graceful interrupt')
            confirmed = checkpoint_metadata(legacy, output, steps)
            if confirmed != metadata:
                raise RuntimeError('Checkpoint changed unexpectedly during the handoff')
            digest = sha256(legacy)
            os.replace(legacy, canonical)
            if sha256(canonical) != digest:
                raise IOError('Renamed checkpoint does not match its original contents')
            publish('checkpoint_migrated', checkpoint_sha256=digest)
            train_log = HERE / 'logs/train.log'
            offset = train_log.stat().st_size
            launcher_log = HERE / 'logs/launcher_resume_last_only.log'
            with launcher_log.open('ab', buffering=0) as stream:
                new_process = subprocess.Popen(['bash', str(HERE / 'run_train.sh'), '--resume', str(canonical)],
                    cwd=HERE, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            publish('waiting_for_resumed_update', new_launcher_pid=new_process.pid)
            deadline = time.monotonic() + 10 * 60
            buffer = ''
            started, progressed = None, None
            while time.monotonic() < deadline:
                if new_process.poll() is not None:
                    raise RuntimeError(f'Resumed trainer exited; see {launcher_log}')
                with train_log.open('rb') as stream:
                    stream.seek(offset)
                    chunk = stream.read()
                    offset = stream.tell()
                buffer += chunk.decode('utf-8', 'replace')
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get('event') == 'training_start':
                        if (item.get('next_epoch') != metadata['epoch'] + 1 or
                            item.get('global_step') != metadata['global_step'] or
                            item.get('checkpoint_policy') != 'last_only'):
                            raise RuntimeError('Resumed model reported the wrong checkpoint or saving policy')
                        started = item
                    if started and item.get('event') == 'train_step' and item['step'] > metadata['global_step']:
                        if not math.isfinite(item['loss']):
                            raise FloatingPointError('Resumed loss is non-finite')
                        progressed = item
                if progressed:
                    break
                time.sleep(1)
            if not progressed:
                raise TimeoutError('Resumed trainer did not report a successful optimizer update')
            # Only remove the redundant copies after last.pt is valid and recovery
            # has actually advanced. Never touch earlier experiments or smoke runs.
            removed = []
            for path in sorted(output.iterdir()):
                match = re.fullmatch(r'epoch_(\d{3})\.pth(?:\.tmp)?', path.name)
                if match and int(match[1]) <= metadata['epoch']:
                    if path.is_symlink() or path.resolve().parent != output:
                        raise ValueError('Refusing to remove an unexpected checkpoint path')
                    path.unlink()
                    removed.append(path.name)
            launch_path = HERE / 'launch.json'
            launch = json.loads(launch_path.read_text())
            launch.update(previous_launcher_pid=launch['launcher_pid'], launcher_pid=new_process.pid,
                training_pid=started['pid'], resume_checkpoint=str(canonical),
                resumed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), checkpoint_policy='last_only')
            launch_path.write_text(json.dumps(launch, ensure_ascii=False, indent=2))
            publish('complete', resumed_training_pid=started['pid'], resumed_epoch=started['next_epoch'],
                    first_resumed_update=progressed, removed_snapshots=removed,
                    retained_weight_files=[p.name for p in output.iterdir() if p.suffix in ('.pt', '.pth')])
        except BaseException as error:
            if new_process is not None and new_process.poll() is None and progressed is None:
                os.killpg(new_process.pid, signal.SIGTERM)
            if stopped_at_boundary and same_process():
                # A failed read must not silently leave the old job frozen forever.
                os.killpg(args.pgid, signal.SIGCONT)
            publish('failed', error_type=type(error).__name__, error=str(error),
                    manual_resume_command=f'bash {HERE}/run_train.sh --resume {canonical}' if canonical.exists() else None)
            raise


if __name__ == '__main__':
    main()
