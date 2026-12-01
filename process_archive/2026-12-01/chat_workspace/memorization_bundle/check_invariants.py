from common import *
from aic_dual_m2f.data.constants import map_official_to_internal

c=load_config()
assert c['evaluation']['schedule']=={13:'sample300',16:'sample300',19:'sample1797',20:'sample1797'}
assert len(names())==3594 and len(set(names()))==3594
assert len(names('sample300'))==300 and len(names('sample1797'))==1797
assert set(names('sample300'))<=set(names('sample1797'))<=set(names())
dataset=AICDataset(records(c,names()[:1]),image_size=1024,augmentation=None)
first=dataset[0];second=dataset[0]
assert torch.equal(first['image'],second['image']) and torch.equal(first['semantic'],second['semantic'])
mapped=map_official_to_internal(np.array([[0,1,2,8]],dtype=np.uint8))
assert mapped.tolist()==[[255,0,1,7]]
cm=ConfusionMatrix8();cm.update(mapped,np.array([[4,0,1,7]]))
assert cm.compute(require_all_classes=False)['miou']==1 and int(cm.matrix.sum())==3
m,report=build(c);m.train()
assert all(p.requires_grad for p in m.parameters()) and m.dino_adapter.backbone.training
assert all(m.training for m in m.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm))
assert all(not getattr(m,'sample_drop_ratio',0) for m in m.modules())
write_json(ROOT/'reports/invariant_tests.json',{'passed':True,'schedule':c['evaluation']['schedule'],'deterministic_data':True,'ignore_mapping_metrics':True,'all_parameters_trainable':True,'weight_loading':report})
print('INVARIANT_TESTS_PASSED',flush=True)
