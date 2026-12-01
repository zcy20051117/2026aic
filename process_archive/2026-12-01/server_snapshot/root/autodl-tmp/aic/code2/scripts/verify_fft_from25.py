"""Validate real pretrained initialization, GPU gradients and resumed fine-tuning."""
import json,subprocess,sys
from pathlib import Path
import torch
from aic_dual_m2f.config import PROJECT_ROOT,load_config
from aic_dual_m2f.fft_finetune import load_source,prepare_data,make_optimizer
from aic_dual_m2f.runtime import build_model,build_criterion,seed_all
from aic_dual_m2f.data.dataset import AICDataset,targets_from_semantic
from aic_dual_m2f.engine.loop import make_loader
from aic_dual_m2f.train import write_json


def run(*args):subprocess.run([sys.executable,*args],cwd=PROJECT_ROOT,check=True)


def main():
    c=load_config('configs/dino_fft_from25_v2_smoke.yaml')
    seed_all(c['seed']);torch.set_num_threads(4)
    train,val,added=prepare_data(c)
    assert len(train)==16 and len(val)==len(added)==2
    assert {r[2] for r in train}=={'original','trainadd'}
    model=build_model(c).cuda();initialization=load_source(c,model);model.eval()
    batch=next(iter(make_loader(AICDataset(train),batch_size=2,workers=0,seed=42,shuffle=False)))
    x=batch['image'].cuda()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        with_fft=model(x);spectral=model.spectral;model.spectral=None
        without_fft=model(x);model.spectral=spectral
    for key in ('pred_logits','pred_masks'):
        assert torch.equal(with_fft[key],without_fft[key]),key
    del with_fft,without_fft
    criterion=build_criterion(c,train).cuda();optimizer=make_optimizer(model,c)
    model.train();targets=targets_from_semantic(batch['semantic'].cuda());gradient_norms={}
    torch.cuda.reset_peak_memory_stats()
    for step in range(2):
        optimizer.zero_grad()
        with torch.autocast('cuda',dtype=torch.bfloat16):out=model(x)
        loss=criterion(out,targets,list(batch['source']),training=True)['loss_total']
        assert torch.isfinite(loss);loss.backward()
        gradient_norms={n:float(p.grad.abs().sum()) for n,p in model.spectral.named_parameters()}
        assert all(torch.isfinite(p.grad).all() for p in model.spectral.parameters())
        model.assert_frozen()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        optimizer.step();del out,loss
    assert all(v>0 for v in gradient_norms.values()),gradient_norms
    memory=torch.cuda.max_memory_allocated()/2**30
    del model,spectral,optimizer,criterion,x,targets,batch
    torch.cuda.empty_cache()
    conf='configs/dino_fft_from25_v2_smoke.yaml';output=Path(c['training']['output_dir'])
    run('-m','aic_dual_m2f.fft_finetune','--config',conf,'--stop-after-epoch','1')
    first=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert first['epoch']==1 and first['global_step']==2 and first['scheduler']['step_count']==2
    bands=first['downstream']['spectral.band_logits'].clone()
    assert bands.abs().sum()>0
    del first
    run('-m','aic_dual_m2f.fft_finetune','--config',conf,'--resume',str(output/'last.pth'))
    last=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert last['epoch']==2 and last['global_step']==4 and last['scheduler']['step_count']==4
    assert not torch.equal(bands,last['downstream']['spectral.band_logits'])
    assert last['metrics_row']['original_count']+last['metrics_row']['trainadd_count']==16
    assert len(last['optimizer']['param_groups'])==4
    del last
    assert json.loads((output/'status.json').read_text())['state']=='complete'
    images=output/'prediction_inputs';images.mkdir()
    for name in ['0000.png','0001.png']:(images/name).symlink_to(Path('/root/train/images')/name)
    run('-m','aic_dual_m2f.predict','--config',conf,'--checkpoint',str(output/'best.pth'),
        '--images',str(images),'--output',str(output/'prediction_check.zip'))
    import zipfile
    with zipfile.ZipFile(output/'prediction_check.zip') as z:
        assert len(z.namelist())==2 and z.testzip() is None
    result={'status':'passed','initial_logits_masks_bitwise_equal':True,'fft_gradient_norms_second_update':gradient_norms,
        'frozen_backbone_gradients_absent':True,'peak_memory_gib':memory,'resumed_last_epoch':2,
        'resumed_optimizer_steps':4,'optimizer_groups':4,'inference_zip_images':2,'source_epoch':25}
    write_json(PROJECT_ROOT/'outputs/fft_from25_verification.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
