"""Real trainer, real images, BF16 forward/backward/AdamW; no accumulation."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import argparse

ROOT=Path(__file__).resolve().parent
report={'started':time.time(),'trials':[], 'grad_accum':1}
parser=argparse.ArgumentParser()
parser.add_argument('--batches',default='2,4,8,12,16,20,24,28,32')
parser.add_argument('--max-fraction',type=float,default=0.90)
parser.add_argument('--append',action='store_true')
args=parser.parse_args()
if args.append:
    report=json.loads((ROOT/'logs/batch_profile.json').read_text())
report['complete']=False
env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
         PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
import torch
total_gib=torch.cuda.get_device_properties(0).total_memory/2**30
report['device']=torch.cuda.get_device_name(0)
report['total_memory_gib']=total_gib
for batch in [int(x) for x in args.batches.split(',')]:
    output=ROOT/'outputs'/f'profile_batch_{batch}'
    if output.exists():
        raise FileExistsError(output)
    log=ROOT/'logs'/f'profile_batch_{batch}.log'
    command=[sys.executable,'-u',str(ROOT/'runtime/train_sam31_aic.py'),
        '--checkpoint',str(ROOT/'model/sam3.1_multiplex.pt'),
        '--prompts-json',str(ROOT/'configs/aic_sam31_prompts_final.json'),
        '--dataset-root',str(ROOT/'profile_data'),
        '--train-split',str(ROOT/'configs/profile_train.txt'),
        '--val-split',str(ROOT/'configs/profile_train.txt'),
        '--output-dir',str(output), '--supplement-source','none', '--stage','D',
        '--loss-stage','stage2', '--class-weight-profile','sqrt_inv',
        '--use-fpn-context','--use-highres-refiner','--rare-aware-crop',
        '--augmentation-profile','light','--epochs','30','--batch-size',str(batch),
        '--grad-accum','1','--val-batch-size','2','--num-workers','2',
        '--warmup-steps','100','--min-lr-ratio','0.05','--lr-scale','1.0',
        '--max-images','32','--max-val-images','4','--max-steps','6','--log-every','1','--profile-run']
    print(f'PROFILE_START batch={batch}',flush=True)
    start=time.monotonic()
    with log.open('w') as stream:
        process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
    text=log.read_text(errors='replace')
    record={'batch_size':batch,'returncode':process.returncode,'seconds':time.monotonic()-start,'log':str(log)}
    events=[]
    for line in text.splitlines():
        try:
            event=json.loads(line)
            if 'cuda_peak_allocated_gib' in event:events.append(event)
        except (ValueError,TypeError):pass
    if events:
        record['peak_allocated_gib']=max(x['cuda_peak_allocated_gib'] for x in events)
        record['peak_reserved_gib']=max(x['cuda_peak_reserved_gib'] for x in events)
        record['updates_logged']=len(events)
        rates=[len(b['sources'])/(b['elapsed_sec']-a['elapsed_sec']) for a,b in zip(events,events[1:]) if b['epoch']==a['epoch']]
        if rates:record['approx_images_per_second']=statistics.median(rates)
        record['losses']=[x['loss'] for x in events]
    if process.returncode:
        record['oom']='out of memory' in text.lower()
        record['error_tail']=text[-1800:]
    report['trials'].append(record)
    (ROOT/'logs/batch_profile.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(record),flush=True)
    if process.returncode:
        if not record.get('oom'):raise RuntimeError(f'Non-memory error at batch {batch}; inspect {log}')
        break
    if record.get('peak_reserved_gib',0)>total_gib*args.max_fraction:
        break
eligible=[x for x in report['trials'] if x['returncode']==0 and x.get('peak_reserved_gib',1e6)<=total_gib*args.max_fraction]
if not eligible:raise RuntimeError('No tested batch fits the safety margin')
selected=eligible[-1]['batch_size']
report.update(selected_batch_size=selected,complete=True)
(ROOT/'logs/batch_profile.json').write_text(json.dumps(report,indent=2))
# Selection is provisional until the mixed-data integration run passes.
(ROOT/'batch_profile_candidate.env').write_text(f'TRAIN_BATCH_SIZE={selected}\nVAL_BATCH_SIZE=2\nNUM_WORKERS=4\n')
print('PROFILE_COMPLETE candidate='+str(selected),flush=True)
