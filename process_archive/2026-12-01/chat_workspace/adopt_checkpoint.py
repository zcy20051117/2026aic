"""Rebind only audited throughput settings; retain all optimization state."""
import copy,gc,json
from common import *

c=load_config();src=ROOT/'migration/source_checkpoint.pth'
p=torch.load(src,map_location='cpu',weights_only=False)
assert p['format']=='aic_memorization_full_v1'
assert p['signature']==signature(p['config']),'Old data manifest/config signature is not valid here'
before=p['config'];normalized=copy.deepcopy(c)
allowed=('batch_size','gradient_accumulation_steps','num_workers','gradient_checkpointing')
for key in allowed:normalized['training'][key]=before['training'][key]
assert normalized==before,'Changes exceeded throughput settings'
assert c['training']['batch_size']*c['training']['gradient_accumulation_steps']==before['training']['batch_size']*before['training']['gradient_accumulation_steps']==8
assert p['epoch']>=1 and p['global_step']==p['scheduler']['last_epoch']
h=hashlib.sha256()
with src.open('rb') as stream:
    for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
record={'source_epoch':p['epoch'],'global_step':p['global_step'],'optimizer_preserved':True,'scheduler_preserved':True,
        'source_checkpoint_sha256':h.hexdigest(),
        'configuration_changes':{k:{'before':before['training'][k],'after':c['training'][k]} for k in allowed},
        'batchnorm_note':'Larger physical batches change training BatchNorm statistics; this authorized hardware migration is recorded.'}
p['migration_origin']={'config':before,'signature':p['signature']};p['config']=c;p['signature']=signature(c)
target=ROOT/'weights/last.pth';assert not target.exists()
torch.save(p,target.with_suffix('.tmp'));os.replace(target.with_suffix('.tmp'),target)
write_json(ROOT/'reports/history.json',p['history']);write_json(ROOT/'migration/checkpoint_adoption.json',record)
# Verify full model keys plus optimizer/scheduler restore before launching production training.
epoch=p['epoch'];step=p['global_step'];del p;gc.collect()
model,_=build(c,False);opt,sch,scaler=setup_optim(c,model,450)
p=restore(target,model,c,opt,sch,scaler)
assert p['epoch']==epoch and p['global_step']==step and len(opt.state)>0 and sch.last_epoch==step
print(json.dumps(record),flush=True)
