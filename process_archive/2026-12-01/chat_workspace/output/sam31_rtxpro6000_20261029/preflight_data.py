"""Validate v2 supervised training inputs without editing the original splits."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path('/root')
def read(path):
    items = [s.strip() for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    assert len(items) == len(set(items)), f'Duplicate split names: {path}'
    assert all(Path(x).name == x and x.endswith('.png') for x in items), path
    return items

train = read(DATA/'splits/v2/train.txt')
val = read(DATA/'splits/v2/test.txt')
assert not set(train) & set(val), 'Train/validation overlap'
missing = []
for folder, names in [(DATA/'train/images', train+val), (DATA/'train/masks', train+val)]:
    missing.extend(str(folder/name) for name in names if not (folder/name).is_file())
assert not missing, f'Missing {len(missing)} files, first={missing[:5]}'
weight = ROOT/'model/sam3.1_multiplex.pt'
digest = hashlib.file_digest(weight.open('rb'), 'sha256').hexdigest()
assert digest == '0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6', 'Base weight checksum mismatch'
report = {'train_images':len(train), 'val_images':len(val), 'trainadd_images':0,
          'train_total':len(train), 'test3_images':len(list((DATA/'test_3/images').glob('*.png'))),
          'base_weight_sha256':digest, 'train_split':str(DATA/'splits/v2/train.txt'), 'val_split':str(DATA/'splits/v2/test.txt'),
          'trainadd_enabled':False, 'validation_role':'v2/test.txt is used as the held-out validation set'}
(ROOT/'logs/data_preflight.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
