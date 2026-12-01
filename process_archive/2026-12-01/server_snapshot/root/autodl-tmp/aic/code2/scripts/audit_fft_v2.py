from collections import Counter
from pathlib import Path
import json
import numpy as np
from PIL import Image

from aic_dual_m2f.config import PROJECT_ROOT,load_config
from aic_dual_m2f.data.dataset import build_records
from aic_dual_m2f.engine.checkpoint import run_signature
from aic_dual_m2f.train import write_json

config=load_config(PROJECT_ROOT/'configs/dino_fft_v2.yaml')
train,val=build_records(config['data'])
assert len(train)==6632 and len(val)==200
assert all(record[2]=='original' for record in train+val)
assert not {r[0] for r in train}&{r[0] for r in val}
assert config['training'].get('initial_checkpoint') is None
counts=np.zeros(9,dtype=np.int64)
for _,mask,_ in val:
    with Image.open(mask) as image:labels=np.asarray(image)
    assert labels.shape==(1024,1024) and labels.min()>=0 and labels.max()<=8,mask
    counts+=np.bincount(labels.reshape(-1),minlength=9)
assert (counts[1:]>0).all(),counts.tolist()
signature=run_signature(config)
assert set(signature['file_sha256'])=={'train_list','val_list','dino_weights'}
report={'status':'passed','train_count':len(train),'validation_count':len(val),'overlap':0,
        'sources':dict(Counter(r[2] for r in train)), 'validation_official_pixel_counts':counts.tolist(),
        'file_sha256':signature['file_sha256'],'fresh_downstream':True,
        'steps_per_epoch':829,'epochs':config['training']['max_epochs']}
write_json(PROJECT_ROOT/'outputs/dino_fft_v2_data_audit.json',report)
print(json.dumps(report),flush=True)
