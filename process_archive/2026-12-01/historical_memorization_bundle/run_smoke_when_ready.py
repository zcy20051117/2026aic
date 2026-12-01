import json,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parent
deadline=time.monotonic()+1800
while time.monotonic()<deadline:
    report=root/'reports/previous_experiment_pause.json'
    if report.exists():
        result=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
        if min(int(x) for x in result.strip().splitlines())>21000:break
    time.sleep(5)
else:raise TimeoutError('GPU not released; smoke was not run')
code=subprocess.call(['bash','-c',f'source {root}/env.sh; cd {root}; python -u smoke.py'])
raise SystemExit(code)
