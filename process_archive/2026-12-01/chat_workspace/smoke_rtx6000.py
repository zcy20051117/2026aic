"""Exact chosen batch, final partial batch, full checkpoint and inference roundtrip."""
import gc
from common import *
from train import train_epoch

c=load_config();seed_all(42);torch.set_num_threads(8);device=torch.device('cuda')
selected=names()[:c['training']['batch_size']+1]
model,loaded=build(c);model.to(device);criterion=build_criterion(c,records(c,selected)).to(device)
opt,sch,scaler=setup_optim(c,model,450)
tr=train_epoch(model,c,selected,opt,sch,scaler,criterion,device,1,0,verify_gradients=True)
assert tr['samples']==len(selected)
model.eval();x=next(iter(loader(c,names()[:1])))['image'].to(device)
with torch.inference_mode(),amp(c,device):expected=model(x)['pred_logits'].cpu()
temp=ROOT/'weights/rtx6000_smoke.pth';assert not temp.exists()
save(temp,model,opt,sch,scaler,c,1,tr['global_step'],{'miou':-1},[])
del x,model,opt,sch,scaler,criterion;gc.collect();torch.cuda.empty_cache()
model,_=build(c,False);model.to(device);opt,sch,scaler=setup_optim(c,model,450)
p=restore(temp,model,c,opt,sch,scaler);assert len(opt.state)>0 and p['global_step']==tr['global_step'];del p;gc.collect()
model.eval();x=next(iter(loader(c,names()[:1])))['image'].to(device)
with torch.inference_mode(),amp(c,device):actual=model(x)['pred_logits'].cpu()
assert torch.equal(actual,expected)
metric=evaluate(model,c,names()[:3],device,ROOT/'smoke/rtx6000',epoch=1,scope='rtx6000_smoke_3_images',save_predictions=True,visualize=True)
write_json(ROOT/'migration/smoke_rtx6000.json',{'passed':True,'training':tr,'exact_prediction_roundtrip':True,'metrics':metric})
temp.unlink()
print('RTX6000_SMOKE_PASSED',flush=True)
