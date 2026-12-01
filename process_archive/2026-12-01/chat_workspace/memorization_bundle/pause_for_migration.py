"""Pause the 3090 run only after a complete, resumable epoch is saved."""
import json,os,signal,time
from pathlib import Path
root=Path(__file__).resolve().parent
status=json.loads((root/'reports/status.json').read_text());pid=status['pid']
while True:
    proc=Path(f'/proc/{pid}/cmdline')
    if not proc.exists():raise RuntimeError('Training process exited before migration checkpoint was confirmed')
    command=proc.read_bytes()
    if b'train.py' not in command:raise RuntimeError('PID no longer identifies this training job')
    completed=sorted((root/'reports').glob('epoch_*.json'))
    if completed and (root/'weights/last.pth').is_file():
        row=json.loads(completed[-1].read_text())
        os.kill(pid,signal.SIGTERM)
        record={'state':'paused_for_rtx6000_migration','epoch':row['epoch'],
                'global_step':row['training']['global_step'],'checkpoint':str(root/'weights/last.pth'),
                'stopped_pid':pid,'time':time.time(),'resume_on_new_server':True}
        (root/'reports/migration_pause.json').write_text(json.dumps(record,indent=2))
        print(json.dumps(record),flush=True);break
    time.sleep(3)
