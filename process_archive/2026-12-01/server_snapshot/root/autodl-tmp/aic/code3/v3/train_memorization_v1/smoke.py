"""Full-resolution three-image smoke: incomplete accumulation, gradients, checkpoint/resume, inference."""
import gc
from common import *
from train import train_epoch

def main():
    c=load_config();c['training']['num_workers']=0;c['training']['gradient_accumulation_steps']=2
    seed_all(42);torch.set_num_threads(4);device=torch.device(c['training']['device'])
    selected=names()[:3];model,loaded=build(c);model.to(device);criterion=build_criterion(c,records(c,selected)).to(device)
    opt,sch,scaler=setup_optim(c,model,2)
    probe=model.dino_adapter.backbone.blocks[0].attn.qkv.weight
    before=probe.detach().cpu().clone()
    tr=train_epoch(model,c,selected,opt,sch,scaler,criterion,device,1,0,verify_gradients=True)
    assert tr['samples']==3 and tr['global_step']==2
    assert not torch.equal(before,probe.detach().cpu())
    assert len(opt.state)>0
    for bn in model.modules():
        if isinstance(bn,nn.modules.batchnorm._BatchNorm):assert bn.num_batches_tracked>0
    model.eval();batch=next(iter(loader(c,selected[:1])));x=batch['image'].to(device)
    with torch.inference_mode(),amp(c,device): reference=model(x)['pred_logits'].detach().cpu()
    path=ROOT/'weights/smoke_check.pth';assert not path.exists()
    save(path,model,opt,sch,scaler,c,1,2,{'miou':-1},[])
    # Also verifies ignore-only supervision produces a zero loss.
    with torch.inference_mode(),amp(c,device):out=model(x)
    ignored=torch.full((1,1024,1024),255,dtype=torch.long,device=device)
    assert criterion(out,targets_from_semantic(ignored),['original'])['loss_total'].item()==0
    del out,x,batch,probe,model,opt,sch,scaler,criterion;gc.collect();torch.cuda.empty_cache()
    restored,_=build(c,False);restored.to(device);opt,sch,scaler=setup_optim(c,restored,2)
    state=restore(path,restored,c,opt,sch,scaler)
    assert state['global_step']==2 and sch.last_epoch==2 and len(opt.state)>0
    del state;gc.collect();restored.eval()
    x=next(iter(loader(c,selected[:1])))['image'].to(device)
    with torch.inference_mode(),amp(c,device): actual=restored(x)['pred_logits'].detach().cpu()
    assert torch.equal(actual,reference),'Round-trip predictions differ'
    metric=evaluate(restored,c,selected,device,ROOT/'smoke/inference',epoch=1,scope='smoke_test_3_images',save_predictions=True,visualize=True)
    write_json(ROOT/'reports/smoke_test.json',{'passed':True,'training':tr,'weight_loading':loaded,'optimizer_roundtrip':True,'inference_exact_roundtrip':True,'ignore_only_loss_zero':True,'metrics':metric})
    # This disposable 4GB test checkpoint is not an experiment checkpoint.
    path.unlink()
    print('SMOKE_TEST_PASSED',flush=True)

if __name__=='__main__':main()
