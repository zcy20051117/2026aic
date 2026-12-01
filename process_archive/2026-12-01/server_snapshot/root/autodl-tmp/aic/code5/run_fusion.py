"""Streaming SAM3 60% + DINO epoch25 40%, with recoverable ZIP shards."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

from fusion_common import atomic_json, merge_shards, safe_names, sha256, verify_zip

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'fusion_config.json')
    p.add_argument('--images', type=Path, default=Path('/root/test_3/images'))
    p.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/sam3_60_dino25_40_test3')
    p.add_argument('--max-images', type=int, default=0, help='0 processes every image; for smoke checks only')
    p.add_argument('--checkpoint-every', type=int, default=32, help='Commit a recoverable ZIP shard every N images')
    p.add_argument('--resume', action='store_true', help='Resume the identical manifest; skip verified complete shards')
    p.add_argument('--offload-idle', action='store_true', help='Keep inactive model on CPU if GPU memory is limited')
    p.add_argument('--preflight-only', action='store_true', help='Check inputs and hashes without running models')
    return p.parse_args()


def build_manifest(args):
    cfg = json.loads(args.config.read_text())
    if cfg['sam_weight'] != 0.6 or cfg['dino_weight'] != 0.4 or cfg['dino_epoch'] != 25:
        raise ValueError('This experiment is fixed at SAM3 60%, original DINO epoch25 40%')
    if cfg['classes'] != ['Background', 'Building', 'Road', 'Water', 'Barren', 'Vegetation', 'Agricultural', 'Vehicle']:
        raise ValueError('Unexpected class mapping')
    if args.max_images < 0 or args.checkpoint_every < 1:
        raise ValueError('Invalid image limit or checkpoint interval')
    args.images = args.images.resolve(strict=True)
    def order(path):
        match = re.search(r'(\d+)$', path.stem)
        return int(match.group(1)) if match else -1, path.name
    paths = sorted(args.images.glob('*.png'), key=order)
    if args.max_images:
        paths = paths[:args.max_images]
    safe_names([p.name for p in paths])
    print(f'Preflight: {len(paths)} images; hashing checkpoints and sources...', flush=True)
    weights = {key: sha256(cfg[key]) for key in ['sam_base', 'sam_adapter', 'sam_prompts', 'dino_checkpoint']}
    for key in ['sam_base', 'sam_adapter']:
        if weights[key] != cfg[key + '_sha256']:
            raise ValueError(f'Wrong {key} checkpoint')
    # Resolve inherited DINO config, and include the frozen backbone in provenance.
    sys.path.insert(0, cfg['dino_project'])
    from aic_dual_m2f.config import load_config
    dino_cfg = load_config(cfg['dino_config'])
    weights['dino_backbone'] = sha256(dino_cfg['model']['dino_weights'])
    sources = [ROOT / n for n in ['fusion_common.py', 'model_worker.py', 'run_fusion.py']]
    dino_root, sam_root = Path(cfg['dino_project']), Path(cfg['sam_project'])
    sources += sorted((dino_root / 'aic_dual_m2f').rglob('*.py'))
    sources += sorted((sam_root / 'aic_e17_model_and_training_code/code').glob('*.py'))
    sources += sorted((sam_root / 'sam3-main/sam3/model').glob('*.py'))
    sources += [sam_root / 'sam3-main/sam3/model_builder.py', dino_root / 'env.sh', sam_root / 'env.sh']
    print('Preflight: hashing input images...', flush=True)
    images = [{'name': p.name, 'sha256': sha256(p)} for p in paths]
    return {'format': 'aic_sam_dino_fusion_v1', 'config': cfg, 'resolved_dino_config': dino_cfg,
            'weight_sha256': weights, 'source_sha256': {str(p): sha256(p) for p in sources},
            'image_root': str(args.images), 'images': images,
            'checkpoint_every': args.checkpoint_every, 'offload_idle': args.offload_idle,
            'probability_dtype': 'float32', 'temperatures': [1.0, 1.0],
            'mode': 'same_image_sequential_inference', 'cache_max_images': 1}


class ModelProcess:
    def __init__(self, role, cfg, config_path, scratch, offload):
        project = Path(cfg[role + '_project'])
        command = ['bash', '-c', 'source "$1"; shift; exec python "$@"', 'code5-worker',
                   str(project / 'env.sh'), str(ROOT / 'model_worker.py'), '--role', role,
                   '--config', str(config_path), '--scratch', str(scratch)]
        if offload:
            command.append('--offload-idle')
        env = dict(os.environ)
        # SAM and DINO retain their separate installed Python environments.
        env.pop('PYTHONPATH', None)
        env['PYTHONUNBUFFERED'] = '1'
        env['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
        self.process = subprocess.Popen(command, cwd=project, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, bufsize=1)
        self.role = role
        try:
            self.ready = self.read()
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'{self.role} worker exited; see preceding diagnostic log')
        reply = json.loads(line)
        if not reply.get('ok'):
            raise RuntimeError(f"{self.role}: {reply.get('error')}")
        return reply

    def predict(self, message):
        self.process.stdin.write(json.dumps(message) + '\n')
        self.process.stdin.flush()
        return self.read()

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"op":"quit"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired, OSError):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        with contextlib.suppress(BrokenPipeError, OSError):
            self.process.stdin.close()
        self.process.stdout.close()


def cleanup_scratch(path):
    # Only delete the three explicit files produced by this run, never recurse.
    for name in ['sam_probability.npy', 'sam_probability.npy.tmp', 'sam_native.npy', 'sam_native.npy.tmp', 'fused.png']:
        (path / name).unlink(missing_ok=True)


def run_locked(args):
    out = args.output_dir
    manifest = build_manifest(args)
    manifest_path = out / 'manifest.json'
    if args.resume:
        if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Resume rejected: model, input images, code or settings changed')
    else:
        if any(p.name != '.run.lock' for p in out.iterdir()):
            raise FileExistsError('Output directory is not empty; use --resume for an identical run')
        atomic_json(manifest_path, manifest)
        atomic_json(out / 'resolved_fusion_config.json', manifest['config'])
    cfg = manifest['config']
    images = manifest['images']
    names = [item['name'] for item in images]
    chunks = [images[i:i+args.checkpoint_every] for i in range(0, len(images), args.checkpoint_every)]
    scratch, shards_dir = out / 'scratch', out / 'shards'
    scratch.mkdir(exist_ok=True)
    shards_dir.mkdir(exist_ok=True)
    cleanup_scratch(scratch)
    destination = out / 'sam3_60_dino25_40_test3.zip'
    done = 0
    shards, reports, pending = [], [], []
    for index, chunk in enumerate(chunks):
        shard = shards_dir / f'{index:05d}.zip'
        report_path = shards_dir / f'{index:05d}.json'
        chunk_names = [item['name'] for item in chunk]
        shards.append((shard, chunk_names))
        if shard.exists() and report_path.exists():
            report = json.loads(report_path.read_text())
            if report['names'] != chunk_names or report['zip_sha256'] != sha256(shard):
                raise ValueError(f'Changed completed shard: {shard}')
            verify_zip(shard, chunk_names)
            reports.append(report)
            done += len(chunk)
        else:
            # A crash between the ZIP and its commit record reruns only this shard.
            if shard.exists():
                shard.unlink()
            report_path.unlink(missing_ok=True)
            pending.append(index)
    if destination.exists():
        if pending:
            raise ValueError('Final ZIP exists but committed shards are incomplete')
        verify_zip(destination, names)
        print(f'Already complete: {destination}', flush=True)
        return
    if shutil.disk_usage(out).free < 512 * 1024**2:
        raise RuntimeError('Need at least 512 MiB free for the single-image buffer and output')
    status_path = out / 'status.json'
    workers = []
    started = time.monotonic()
    status = {'state': 'starting', 'completed_images': done, 'total_images': len(images)}
    atomic_json(status_path, status)
    try:
        if pending:
            print('Loading SAM3 once; probability handoff is one image (32 MiB).', flush=True)
            sam = ModelProcess('sam', cfg, out / 'resolved_fusion_config.json', scratch, args.offload_idle)
            workers.append(sam)
            print('Loading DINO epoch25 once; inference alternates between the two workers.', flush=True)
            dino = ModelProcess('dino', cfg, out / 'resolved_fusion_config.json', scratch, args.offload_idle)
            workers.append(dino)
            atomic_json(out / 'workers.json', {'sam': sam.ready, 'dino': dino.ready})
            for index in pending:
                chunk = chunks[index]
                shard, chunk_names = shards[index]
                partial = shard.with_suffix('.zip.part')
                rows = []
                with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_STORED) as archive:
                    for item in chunk:
                        status.update(state='running', current_image=item['name'], stage='sam', completed_images=done)
                        atomic_json(status_path, status)
                        message = {'image': str(args.images / item['name']), 'image_sha256': item['sha256']}
                        sam_result = sam.predict(message)
                        status['stage'] = 'dino_and_fusion'
                        atomic_json(status_path, status)
                        message['sam_mask_sha256'] = sam_result['native_mask_sha256']
                        dino_result = dino.predict(message)
                        if sam_result['image'] != item['name'] or dino_result['image'] != item['name']:
                            raise ValueError('Worker returned the wrong image')
                        archive.writestr(item['name'], (scratch / 'fused.png').read_bytes())
                        cleanup_scratch(scratch)
                        rows.append({'name': item['name'], 'sam': sam_result, 'dino': dino_result})
                        current = done + len(rows)
                        print(f"[{current}/{len(images)}] {item['name']} SAM={sam_result['seconds']:.2f}s "
                              f"DINO+fusion={dino_result['seconds']:.2f}s", flush=True)
                        status.update(processed_images=current, current_image=item['name'])
                        atomic_json(status_path, status)
                verify_zip(partial, chunk_names)
                os.replace(partial, shard)
                report = {'names': chunk_names, 'zip_sha256': sha256(shard), 'images': rows}
                atomic_json(shard.with_suffix('.json'), report)
                reports.append(report)
                done += len(chunk)
                status.update(completed_images=done, processed_images=done)
                atomic_json(status_path, status)
                print(f'Committed {done}/{len(images)} masks; resume checkpoint saved.', flush=True)
        for worker in workers:
            worker.close()
        workers.clear()
        status.update(state='packaging', completed_images=done)
        atomic_json(status_path, status)
        merge_shards(shards, destination, names)
        rows = [row for report in reports for row in report['images']]
        summary = {'status': 'complete', 'images': len(names), 'archive': str(destination),
                   'archive_sha256': sha256(destination), 'weights': {'sam': 0.6, 'dino': 0.4},
                   'dino_epoch': 25, 'cache_max_images': 1, 'probability_cache_mib': 32,
                   'sam_endpoint_mismatch_pixels': sum(r['sam']['endpoint_mismatch_pixels'] for r in rows),
                   'dino_endpoint_mismatch_pixels': sum(r['dino']['endpoint_mismatch_pixels'] for r in rows),
                   'sam_peak_allocated_gib': max(r['sam']['peak_allocated_gib'] for r in rows),
                   'dino_peak_allocated_gib': max(r['dino']['peak_allocated_gib'] for r in rows),
                   'class_pixel_counts': [sum(r['dino']['class_pixel_counts'][i] for r in rows) for i in range(8)],
                   'this_invocation_seconds': time.monotonic() - started,
                   'note': 'Per-process CUDA peaks are not a simultaneous whole-GPU peak.'}
        atomic_json(out / 'summary.json', summary)
        status.update(state='complete', completed_images=done, archive=str(destination))
        atomic_json(status_path, status)
        print(f'COMPLETE: {destination}', flush=True)
    except BaseException as exc:
        status.update(state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      completed_images=done, error=repr(exc))
        atomic_json(status_path, status)
        raise
    finally:
        for worker in reversed(workers):
            worker.close()
        cleanup_scratch(scratch)


def main():
    args = parse_args()
    args.config = args.config.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    if args.preflight_only:
        manifest = build_manifest(args)
        print(json.dumps({'preflight': 'passed', 'images': len(manifest['images']),
                          'weights': manifest['weight_sha256'], 'cache_max_images': 1}, indent=2))
        return
    if args.output_dir.exists() and not args.resume and any(
            p.name != '.run.lock' for p in args.output_dir.iterdir()):
        raise FileExistsError('Output already exists; choose another --output-dir or use --resume')
    if not args.output_dir.exists() and args.resume:
        raise FileNotFoundError('Cannot resume a nonexistent run')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another fusion process is using this output directory')
        run_locked(args)


if __name__ == '__main__':
    main()
