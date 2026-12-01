"""Launch the verified supervised run once, detached from the SSH session."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
manifest = ROOT/'logs/formal_training.json'
if manifest.exists():
    raise FileExistsError(f'A formal run is already recorded: {manifest}')
assert json.loads((ROOT/'logs/transfer_status.json').read_text())['complete']
assert (ROOT/'logs/deployment_verification.json').is_file()
mixed = json.loads((ROOT/'logs/mixed_integration.json').read_text())
assert mixed['updates'] == 24 and mixed['finite_losses']
for name in ['mixed_integration', 'resume_integration', 'inference_integration']:
    assert (ROOT/f'logs/{name}.exit').read_text().strip() == '0', name
batch = 13
(ROOT/'batch_config.env').write_text(f'TRAIN_BATCH_SIZE={batch}\nVAL_BATCH_SIZE=2\nNUM_WORKERS=4\n')
timestamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
output = ROOT/f'outputs/supervised_{timestamp}'
assert not output.exists()
log = ROOT/f'logs/train_{timestamp}.log'
exit_path = ROOT/f'logs/train_{timestamp}.exit'
environment = dict(os.environ, TRAIN_OUTPUT_DIR=str(output))
with log.open('x') as stream:
    job = subprocess.Popen(
        ['bash', '-c', 'bash "$1"; result=$?; printf "%s\\n" "$result" > "$2"; exit "$result"',
         'sam31-training', str(ROOT/'run_train.sh'), str(exit_path)],
        cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
record = dict(pid=job.pid, started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              output_dir=str(output), log=str(log), exit_status_file=str(exit_path),
              checkpoint=str(ROOT/'model/sam3.1_multiplex.pt'),
              initialization='original SAM3.1 multiplex checkpoint; no adapter initialization',
              batch_size=batch, grad_accum=1, val_batch_size=2, num_workers=4,
              max_epochs=30, patience=6, min_delta=0.0005,
              train_split='/root/splits/v2/train.txt', val_split='/root/splits/v2/test.txt',
              trainadd_enabled=False, pseudolabels=False)
manifest.write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
