"""Verify the uploaded original zip and safely extract it on the data disk."""
import hashlib
from pathlib import Path
import zipfile
import json

ROOT=Path(__file__).resolve().parent
path=ROOT/'uploads/aic_e17_model_and_training_code.zip'
with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
assert digest=='823b064e274e3b45d7fdef368039dea4e17850bda9a96d97bc03e941a62bb2d9','Uploaded zip checksum mismatch'
report={'archive_sha256':digest,'verified_files':[]}
with zipfile.ZipFile(path) as z:
    for info in z.infolist():
        target=(ROOT/info.filename).resolve()
        assert target.is_relative_to(ROOT.resolve()), 'Unsafe zip entry'
        assert not target.exists(), f'Refusing to overwrite {target}'
    z.extractall(ROOT)
package=ROOT/'aic_e17_model_and_training_code'
for line in (package/'SHA256SUMS').read_text().splitlines():
    expected,relative=line.split(maxsplit=1)
    with (package/relative).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    assert actual==expected,relative
    report['verified_files'].append(relative)
(ROOT/'logs/archive_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'archive_sha256':digest,'verified_files':len(report['verified_files']),'status':'passed'}))
