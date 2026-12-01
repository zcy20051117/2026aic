from pathlib import Path
import argparse,gc,json,time
import torch
from aic_dual_m2f.config import load_config,PROJECT_ROOT
from aic_dual_m2f.engine.checkpoint import run_signature,warm_start_from_checkpoint
from aic_dual_m2f.runtime import build_model,build_criterion,seed_all
from aic_dual_m2f.models.yolo import FrozenYOLOBackbone
from aic_dual_m2f.models.postprocess import semantic_scores
from aic_dual_m2f.data.dataset import AICDataset,build_records,targets_from_semantic
from aic_dual_m2f.engine.optim import build_adamw
from aic_dual_m2f.train import write_json,parameter_report

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--batches',default='1,2')
    parser.add_argument('--config',default=str(PROJECT_ROOT/'configs/fusion.yaml'))
    parser.add_argument('--report',type=Path,default=PROJECT_ROOT/'outputs/smoke_report.json')
    args=parser.parse_args()
    torch.set_num_threads(4);seed_all(42);config=load_config(args.config)
    diffs=[]
    single=config['model'].get('encoder')=='dino'
    if not single:
        reference=torch.load(PROJECT_ROOT/'model/yolo_backbone_reference.pt',weights_only=True)
        yolo=FrozenYOLOBackbone(config['model']['yolo_weights'])
        with torch.no_grad():actual=yolo(reference['input'])
        for value,gold in zip(actual.values(),reference['features']):
            torch.testing.assert_close(value,gold,rtol=1e-4,atol=3e-5)
            diffs.append(float((value-gold).abs().max()))
        print('YOLO_REFERENCE_OK',diffs,flush=True)
        del yolo,actual,reference;gc.collect()
    records,val_records=build_records(config['data'])
    original=next(r for r in records if r[2]=='original');hard=next((r for r in records if r[2]=='trainadd'),records[1])
    ds=AICDataset([original,hard],image_size=1024,augmentation=config['augmentation'])
    samples=[ds[0],ds[1]]
    model=build_model(config).cuda();criterion=build_criterion(config,records).cuda()
    warm_start=None
    if config['training'].get('initial_checkpoint'):
        warm_start=warm_start_from_checkpoint(config['training']['initial_checkpoint'],model,
                                               target_signature=run_signature(config))
    optimizer=build_adamw(model,learning_rate=1e-4,weight_decay=.05)
    frozen_buffers={name:value.detach().cpu().clone() for name,value in model.named_buffers()
                    if name.startswith(('dino_adapter.backbone.','yolo_backbone.'))}
    report={'yolo_reference_max_abs_errors':diffs,'parameter_counts':parameter_report(model),
            'warm_start':warm_start,'batches':[]}
    for batch_size in [int(x) for x in args.batches.split(',')]:
        optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        images=torch.stack([samples[i%2]['image'] for i in range(batch_size)]).cuda()
        semantic=torch.stack([samples[i%2]['semantic'] for i in range(batch_size)]).cuda()
        sources=[samples[i%2]['source'] for i in range(batch_size)]
        targets=targets_from_semantic(semantic)
        started=time.perf_counter();model.train();model.assert_frozen()
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):outputs=model(images)
            losses=criterion(outputs,targets,sources)
            assert torch.isfinite(losses['loss_total']);losses['loss_total'].backward()
            model.assert_frozen()
            prefixes=['dino_adapter.spm','dino_adapter.interactions','decoder.pixel_decoder',
                      'decoder.predictor.class_embed','decoder.predictor.mask_embed']
            prefixes+=['projection'] if single else ['fusion.dino_projection','fusion.yolo_projection','fusion.mix']
            if model.dino_adapter.block_fusion is not None:prefixes.append('dino_adapter.block_fusion.logits')
            if getattr(model,'spectral',None) is not None:
                prefixes+=['spectral.down','spectral.up','spectral.band_logits','spectral.gate_logit']
            gradients={prefix:sum(float(p.grad.detach().float().square().sum()) for name,p in model.named_parameters()
                                  if name.startswith(prefix) and p.grad is not None)**.5 for prefix in prefixes}
            assert all(torch.isfinite(torch.tensor(v)) and v>0 for v in gradients.values()),gradients
            missing=[name for name,p in model.named_parameters() if p.requires_grad and p.grad is None]
            if missing:raise RuntimeError(f'Trainable parameters have no gradients: {missing}')
            before=model.decoder.predictor.class_embed.weight.detach().clone()
            norm=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True))
            optimizer.step();torch.cuda.synchronize()
            assert not torch.equal(before,model.decoder.predictor.class_embed.weight)
            for name,value in model.named_buffers():
                if name in frozen_buffers:torch.testing.assert_close(value.cpu(),frozen_buffers[name],rtol=0,atol=0)
            entry={'batch_size':batch_size,'loss':float(losses['loss_total'].detach()),'gradient_norm':norm,'gradient_groups':gradients,
                   'seconds':time.perf_counter()-started,'peak_memory_gib':torch.cuda.max_memory_allocated()/2**30,
                   'feature_shapes':model.feature_shapes,'pred_logits_shape':list(outputs['pred_logits'].shape),
                   'pred_masks_shape':list(outputs['pred_masks'].shape),'aux_outputs':len(outputs['aux_outputs']),
                   'no_grad_trainables':[name for name,p in model.named_parameters() if p.requires_grad and p.grad is None]}
            report['batches'].append(entry);print(json.dumps(entry),flush=True)
            del outputs,losses,before
        except torch.cuda.OutOfMemoryError:
            outputs=None;losses=None
            report['batches'].append({'batch_size':batch_size,'oom':True});print('OOM',batch_size,flush=True)
            if batch_size==1:raise
            break
        finally:
            optimizer.zero_grad(set_to_none=True)
            del images,semantic,targets
    del optimizer;gc.collect();torch.cuda.empty_cache()
    sample=AICDataset([val_records[0] if val_records else original],image_size=1024)[0]
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):outputs=model(sample['image'][None].cuda())
    scores=semantic_scores(outputs['pred_logits'],outputs['pred_masks'],output_size=(1024,1024),query_chunk=20)
    assert scores.shape==(1,8,1024,1024) and torch.isfinite(scores).all()
    report['inference_output_shape']=list(scores.shape);report['status']='passed'
    if args.report.exists():raise FileExistsError(args.report)
    write_json(args.report,report)
    print('SMOKE_PASSED',flush=True)

if __name__=='__main__':main()
