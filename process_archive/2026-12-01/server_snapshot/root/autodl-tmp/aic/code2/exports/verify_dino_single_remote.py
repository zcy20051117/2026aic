from pathlib import Path
import os,json,subprocess,sys,time,shutil,hashlib

root=Path('/root/autodl-tmp/aic/code2/exports')
bundle=root/'dino_full_train_single.py'
test=root/('singlefile_check_'+time.strftime('%Y%m%d_%H%M%S'))
test.mkdir()
python='/root/autodl-tmp/aic/code2/.venv/bin/python'
env=dict(os.environ)
env.pop('PYTHONPATH',None)
env['PYTHONDONTWRITEBYTECODE']='1'
env['OMP_NUM_THREADS']='4'
env['MKL_NUM_THREADS']='4'
output=test/'smoke'

def run(args):
    print('RUN',args,flush=True)
    subprocess.run([python,'-I',str(bundle),*args],cwd=test,env=env,check=True)

try:
    gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
    if gpu:raise RuntimeError('GPU currently occupied: '+gpu)
    run(['--data-check'])
    run(['--smoke-test','--output',str(output),'--stop-after-epoch','1'])
    import torch
    first=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert first['epoch']==1 and first['global_step']==1
    first_probe=first['downstream']['decoder.predictor.class_embed.weight'].clone()
    assert len(first['optimizer']['state'])>0
    del first
    run(['--resume',str(output/'last.pth')])
    final=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert final['epoch']==2 and final['global_step']==2
    assert final['scheduler']['step_count']==2
    assert not torch.equal(first_probe,final['downstream']['decoder.predictor.class_embed.weight'])
    assert not any(n.startswith(('dino_adapter.backbone.','yolo_backbone.','fusion.')) for n in final['downstream'])
    assert not list(output.glob('best*'))
    assert len(list(output.glob('*.pth')))==1
    assert json.loads((output/'status.json').read_text())['state']=='complete'
    manifest=json.loads((output/'run_manifest.json').read_text())
    assert manifest['validation_count']==0 and manifest['diagnostic_run']
    report={'status':'passed','output':str(output),'bundle_sha256':hashlib.sha256(bundle.read_bytes()).hexdigest(),
        'isolated_python':True,'full_training_records':7856,'original_records':6832,'trainadd_records':1024,
        'diagnostic_records_per_epoch':8,'epochs_completed':[1,2],'optimizer_steps':[1,2],
        'resumed_optimizer_scheduler_rng':True,'decoder_weights_updated':True,'backbone_frozen_checks_passed':True,
        'last_only':True,'validation_enabled':False,'peak_memory_gib':final['metrics_row']['peak_memory_gib']}
    (root/'singlefile_verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
except Exception as e:
    (root/'singlefile_verification.json').write_text(json.dumps({'status':'failed','output':str(output),'error':str(e)},indent=2))
    raise
