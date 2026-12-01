import os, signal, time, json
from pathlib import Path
root=Path(__file__).resolve().parent
old=Path('/root/autodl-tmp/aic/code3/v3/outputs/dino25_loveda15_w11_test3_20e')
pid=311111
def same():
    try:return b'aic_dual_m2f.train_test3' in Path(f'/proc/{pid}/cmdline').read_bytes()
    except FileNotFoundError:return False
while same():
    try:
        state=json.loads((old/'status.json').read_text())
        if state.get('last_epoch',0)>=1 and (old/'last.pth').is_file():
            os.kill(pid,signal.SIGTERM)
            (root/'reports/previous_experiment_pause.json').write_text(json.dumps({'saved_status':state,'checkpoint':str(old/'last.pth'),'stopped_pid':pid,'reason':'User requested priority for independent memorization experiment'},indent=2))
            break
    except (FileNotFoundError,json.JSONDecodeError):pass
    time.sleep(3)
