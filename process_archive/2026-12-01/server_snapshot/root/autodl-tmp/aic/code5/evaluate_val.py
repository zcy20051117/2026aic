"""Evaluate SAM, DINO25 and fixed 60/40 fusion on identical labeled images."""
from __future__ import annotations
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image

from evaluation_metrics import CLASSES, MODELS, metrics
from fusion_common import atomic_json, safe_names, sha256
from run_fusion import ModelProcess, cleanup_scratch

ROOT=Path(__file__).resolve().parent


class EvaluationProcess(ModelProcess):
    def __init__(self,role,cfg,config_path,scratch):
        project=Path(cfg[role+'_project'])
        command=['bash','-c','source "$1"; shift; exec python "$@"','code5-eval',
                 str(project/'env.sh'),str(ROOT/'evaluation_worker.py'),'--role',role,
                 '--config',str(config_path),'--scratch',str(scratch)]
        env=dict(os.environ);env.pop('PYTHONPATH',None)
        env['CUDA_VISIBLE_DEVICES']=os.environ.get('CUDA_VISIBLE_DEVICES','0')
        env['PYTHONUNBUFFERED']='1'
        self.process=subprocess.Popen(command,cwd=project,env=env,stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE,text=True,bufsize=1)
        self.role=role
        try:self.ready=self.read()
        except BaseException:self.close();raise


def read_names(path):
    return [s.strip() for s in Path(path).read_text().splitlines() if s.strip()]


def prepare(args):
    cfg=json.loads(args.config.read_text())
    if cfg['sam_weight']!=.6 or cfg['dino_weight']!=.4 or cfg['dino_epoch']!=25:
        raise ValueError('Expected fixed SAM60/DINO25-40 experiment')
    names=read_names(args.split)
    safe_names(names)
    if args.max_images:names=names[:args.max_images]
    if args.max_images<0:raise ValueError('max-images must be nonnegative')
    records=[]
    for name in names:
        image,label=args.images/name,args.labels/name
        with Image.open(image) as im:
            if im.size!=(1024,1024):raise ValueError(f'Wrong image dimensions {name}')
        with Image.open(label) as im:
            a=np.asarray(im)
            if a.shape!=(1024,1024) or a.min()<0 or a.max()>8:raise ValueError(f'Invalid label {name}')
        records.append({'name':name,'image_sha256':sha256(image),'label_sha256':sha256(label)})
    sys.path.insert(0,cfg['dino_project'])
    from aic_dual_m2f.config import load_config
    dino=load_config(cfg['dino_config'])
    dino_train=set(read_names(dino['data']['train_list']))
    if dino['data'].get('split_mode')=='full':dino_train.update(read_names(dino['data']['val_list']))
    sam_train_path=Path(cfg['sam_project'])/'aic_e17_model_and_training_code/configs/val.txt'
    sam_train=set(read_names(sam_train_path))
    overlap={'sam_training_overlap':len(set(names)&sam_train),
             'dino_training_overlap':len(set(names)&dino_train),
             'independent_validation':not (set(names)&(sam_train|dino_train))}
    files=[ROOT/n for n in ['evaluation_metrics.py','evaluation_worker.py','evaluate_val.py',
                            'fusion_common.py','model_worker.py','run_fusion.py']]
    files+=sorted((Path(cfg['dino_project'])/'aic_dual_m2f').rglob('*.py'))
    files+=sorted((Path(cfg['sam_project'])/'aic_e17_model_and_training_code/code').glob('*.py'))
    files+=sorted((Path(cfg['sam_project'])/'sam3-main/sam3/model').glob('*.py'))
    files+=[Path(cfg['sam_project'])/'sam3-main/sam3/model_builder.py']
    return {'format':'aic_fusion_val_v1','config':cfg,'resolved_dino_config':dino,
            'weight_sha256':{key:sha256(cfg[key]) for key in ['sam_base','sam_adapter','sam_prompts','dino_checkpoint']},
            'dino_backbone_sha256':sha256(dino['model']['dino_weights']),
            'source_sha256':{str(p):sha256(p) for p in files},'split':str(args.split),
            'split_sha256':sha256(args.split),'image_root':str(args.images),'label_root':str(args.labels),
            'records':records,'overlap':overlap,'sam_train_list_sha256':sha256(sam_train_path),
            'ignored_official_label':0,'confusion_orientation':'rows=ground_truth, columns=prediction',
            'aggregation':'sum pixel confusion matrices over dataset, then macro mean of class IoU'}


def load_rows(path,expected):
    if not path.exists():return []
    rows=[]
    with path.open('r+b') as f:
        while True:
            position=f.tell();line=f.readline()
            if not line:break
            if not line.endswith(b'\n'):
                f.truncate(position);break
            row=json.loads(line)
            if len(rows)>=len(expected) or row['record']!=expected[len(rows)]:
                raise ValueError('Evaluation journal does not match manifest')
            rows.append(row)
    return rows


def aggregate(rows):
    matrices={name:np.zeros((8,8),np.int64) for name in MODELS}
    counts={}
    for row in rows:
        for name in MODELS:matrices[name]+=np.asarray(row['matrices'][name],np.int64)
        for key,value in row['complementarity'].items():counts[key]=counts.get(key,0)+value
    return matrices,counts


def write_report(out,manifest,rows,complete):
    matrices,counts=aggregate(rows)
    results={name:metrics(matrix) for name,matrix in matrices.items()}
    gain={name:(results['fusion']['miou']-results[name]['miou'])*100 for name in ['sam','dino']}
    report={'state':'complete' if complete else 'running','evaluated_images':len(rows),
            'total_images':len(manifest['records']),'split':manifest['split'],
            'overlap':manifest['overlap'],'weights':{'sam':.6,'dino':.4},'metrics':results,
            'fusion_gain_percentage_points':gain,'complementarity_pixel_counts':counts,
            'sam_endpoint_mismatch_pixels':sum(r['sam_endpoint_mismatch_pixels'] for r in rows),
            'dino_endpoint_mismatch_pixels':sum(r['dino_endpoint_mismatch_pixels'] for r in rows)}
    atomic_json(out/('summary.json' if complete else 'progress_metrics.json'),report)
    if complete:
        for name,matrix in matrices.items():
            np.savetxt(out/f'{name}_confusion.csv',matrix,fmt='%d',delimiter=',')
        with (out/'comparison.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['model','mIoU','pixel_accuracy','fusion_gain_over_model_pp'])
            for name in MODELS:w.writerow([name,results[name]['miou'],results[name]['pixel_accuracy'],gain.get(name,0)])
        with (out/'per_class_comparison.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['class_id','class_name','sam_IoU','dino_IoU','fusion_IoU',
                                      'fusion_minus_sam_pp','fusion_minus_dino_pp',
                                      'sam_precision','sam_recall','dino_precision','dino_recall',
                                      'fusion_precision','fusion_recall'])
            for i,name in enumerate(CLASSES):
                a,b,c=(results[k]['iou'][i] for k in MODELS)
                w.writerow([i+1,name,a,b,c,None if a is None or c is None else 100*(c-a),
                            None if b is None or c is None else 100*(c-b),
                            *[results[k][m][i] for k in MODELS for m in ['precision','recall']]])
    return report


def run(args):
    out=args.output_dir
    print('Checking validation image/label pairs and checkpoint provenance...',flush=True)
    manifest=prepare(args)
    print(json.dumps({'images':len(manifest['records']),'overlap':manifest['overlap']}),flush=True)
    if args.resume:
        if json.loads((out/'manifest.json').read_text())!=manifest:raise ValueError('Resume manifest mismatch')
    else:
        atomic_json(out/'manifest.json',manifest)
        atomic_json(out/'resolved_fusion_config.json',manifest['config'])
    rows=load_rows(out/'per_image.jsonl',manifest['records'])
    scratch=out/'scratch';scratch.mkdir(exist_ok=True);cleanup_scratch(scratch)
    status={'state':'starting','completed_images':len(rows),'total_images':len(manifest['records'])}
    atomic_json(out/'status.json',status)
    workers=[]
    try:
        if len(rows)<len(manifest['records']):
            sam=EvaluationProcess('sam',manifest['config'],out/'resolved_fusion_config.json',scratch);workers.append(sam)
            dino=EvaluationProcess('dino',manifest['config'],out/'resolved_fusion_config.json',scratch);workers.append(dino)
            with (out/'per_image.jsonl').open('a') as journal:
                for record in manifest['records'][len(rows):]:
                    message={'image':str(args.images/record['name']),'label':str(args.labels/record['name']),
                             **{key:record[key] for key in ['image_sha256','label_sha256']}}
                    a=sam.predict(message)
                    message['sam_mask_sha256']=a['native_mask_sha256']
                    b=dino.predict(message)
                    if a['image']!=record['name'] or b['image']!=record['name']:raise ValueError('Wrong image returned')
                    row={'record':record,'matrices':b['matrices'],'complementarity':b['complementarity'],
                         'sam_endpoint_mismatch_pixels':a['endpoint_mismatch_pixels'],
                         'dino_endpoint_mismatch_pixels':b['dino_endpoint_mismatch_pixels'],
                         'sam_rounding_tie_examples':a['rounding_tie_examples'],
                         'dino_rounding_tie_examples':b['dino_rounding_tie_examples'],
                         'sam_seconds':a['seconds'],'dino_seconds':b['seconds']}
                    journal.write(json.dumps(row,separators=(',',':'))+'\n');journal.flush();os.fsync(journal.fileno())
                    rows.append(row);cleanup_scratch(scratch)
                    status.update(state='running',completed_images=len(rows),last_image=record['name'])
                    atomic_json(out/'status.json',status)
                    if len(rows)%20==0 or len(rows)==len(manifest['records']):
                        report=write_report(out,manifest,rows,False)
                        text=' '.join(f"{k}={report['metrics'][k]['miou']:.6f}" for k in MODELS)
                        print(f"[{len(rows)}/{len(manifest['records'])}] {text}",flush=True)
        report=write_report(out,manifest,rows,True)
        status.update(state='complete',completed_images=len(rows));atomic_json(out/'status.json',status)
        print('COMPLETE '+json.dumps({'metrics':{k:report['metrics'][k]['miou'] for k in MODELS},
                                   'fusion_gain_percentage_points':report['fusion_gain_percentage_points']}),flush=True)
    except BaseException as exc:
        status.update(state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                      completed_images=len(rows),error=repr(exc));atomic_json(out/'status.json',status)
        raise
    finally:
        for worker in reversed(workers):worker.close()
        cleanup_scratch(scratch)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'fusion_config.json')
    p.add_argument('--split',type=Path,default=Path('/root/splits/v1/val.txt'))
    p.add_argument('--images',type=Path,default=Path('/root/train/images'))
    p.add_argument('--labels',type=Path,default=Path('/root/train/masks'))
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/val_v1_sam60_dino40')
    p.add_argument('--max-images',type=int,default=0);p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    for key in ['config','split','images','labels']:setattr(args,key,getattr(args,key).resolve(strict=True))
    args.output_dir=args.output_dir.resolve()
    if args.output_dir.exists() and not args.resume:raise FileExistsError(args.output_dir)
    if not args.output_dir.exists() and args.resume:raise FileNotFoundError(args.output_dir)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)


if __name__=='__main__':main()
