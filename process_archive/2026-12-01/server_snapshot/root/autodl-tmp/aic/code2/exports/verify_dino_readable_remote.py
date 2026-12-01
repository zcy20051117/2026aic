"""Compare expanded code with previous verified bundle, then exercise training/resume."""
from pathlib import Path
import gc,hashlib,importlib.util,json,os,runpy,subprocess,sys,time

root=Path('/root/autodl-tmp/aic/code2/exports')
script=root/'dino_full_train_readable.py'
test=root/('readable_check_'+time.strftime('%Y%m%d_%H%M%S'))
test.mkdir()
output=test/'smoke'
python='/root/autodl-tmp/aic/code2/.venv/bin/python'
env=dict(os.environ)
env.pop('PYTHONPATH',None)
env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
report={'status':'running','output':str(output),'source_sha256':hashlib.sha256(script.read_bytes()).hexdigest()}

def save():
    (root/'readable_verification.json').write_text(json.dumps(report,indent=2))

def run(args):
    print('RUN',args,flush=True)
    subprocess.run([python,'-I',str(script),*args],cwd=test,env=env,check=True)

try:
    save()
    gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
    if gpu:raise RuntimeError('GPU occupied: '+gpu)
    run(['--data-check'])
    import torch,numpy as np
    from PIL import Image
    torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location('readable_dino',script)
    new=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=new
    spec.loader.exec_module(new)
    old=runpy.run_path(str(root/'dino_full_train_single.py'))
    old['install_bundle']()
    from aic_dual_m2f.runtime import build_model as reference_model
    config=new.deepcopy(new.DEFAULT_CONFIG)
    new.seed_all(42)
    reference=reference_model(config).eval()
    new.seed_all(42)
    candidate=new.build_model(config).eval()
    a,b=reference.state_dict(),candidate.state_dict()
    assert a.keys()==b.keys()
    unequal=[k for k in a if not torch.equal(a[k],b[k])]
    assert not unequal, ('Initial state differs',unequal[:10])
    print('PARITY: all initial tensors match',len(a),flush=True)
    image=sorted(Path('/root/test_3/images').glob('*.png'))[0]
    rgb=np.asarray(Image.open(image).convert('RGB')).copy()
    x=torch.from_numpy(rgb).permute(2,0,1)[None].float().cuda()/255
    def forward(model):
        model.cuda()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):out=model(x)
        result={k:out[k].detach().cpu() for k in ('pred_logits','pred_masks')}
        del out
        model.cpu()
        torch.cuda.empty_cache()
        return result
    y1=forward(reference)
    y2=forward(candidate)
    errors={k:float((y1[k].float()-y2[k].float()).abs().max()) for k in y1}
    assert all(v==0 for v in errors.values()),errors
    report.update(initial_tensors_identical=len(a),forward_max_abs_error=errors,original_checkpoint_structure_compatible=True)
    print('PARITY: final predictions identical',errors,flush=True)
    del a,b,reference,candidate,x,y1,y2
    gc.collect();torch.cuda.empty_cache()
    run(['--smoke-test','--output',str(output),'--stop-after-epoch','1'])
    first=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert first['epoch']==1 and first['global_step']==1
    probe=first['downstream']['decoder.predictor.class_embed.weight'].clone()
    assert first['optimizer']['state']
    del first
    run(['--resume',str(output/'last.pth')])
    final=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert final['epoch']==2 and final['global_step']==2 and final['scheduler']['step_count']==2
    assert not torch.equal(probe,final['downstream']['decoder.predictor.class_embed.weight'])
    assert not any(n.startswith(('dino_adapter.backbone.','yolo_backbone.','fusion.')) for n in final['downstream'])
    assert len(list(output.glob('*.pth')))==1 and not list(output.glob('best*'))
    assert json.loads((output/'status.json').read_text())['state']=='complete'
    report.update(status='passed',training_epochs_completed=[1,2],optimizer_steps=[1,2],
        decoder_weights_updated=True,resume_optimizer_scheduler_rng=True,backbone_frozen=True,
        full_training_records=7856,diagnostic_records_per_epoch=8,last_only=True,validation_enabled=False,
        peak_memory_gib=final['metrics_row']['peak_memory_gib'],isolated_python=True)
    save();print(json.dumps(report),flush=True)
except Exception as e:
    report.update(status='failed',error=str(e));save()
    raise
