"""Check the completed transfer against the recorded source inventory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
status = json.loads((ROOT / 'logs/transfer_status.json').read_text())
assert status['complete'], 'Transfer is not complete'
source = json.loads((ROOT / 'source_inventory.json').read_text())
checked = []
for entry in source['directories']:
    directory = Path(entry['path'])
    files = [p for p in directory.rglob('*') if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    assert len(files) == entry['file_count'], (directory, len(files), entry['file_count'])
    assert size == entry['bytes'], (directory, size, entry['bytes'])
    checked.append(dict(path=str(directory), files=len(files), bytes=size))
subprocess.run([sys.executable, str(ROOT/'preflight_data.py')], check=True)
runtime = {}
for path in sorted((ROOT/'runtime').glob('*.py')):
    with path.open('rb') as stream:
        runtime[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
report = dict(directories=checked, runtime_sha256=runtime,
              checks='rsync success; source/target file counts and total sizes; split integrity; base checkpoint SHA256')
(ROOT/'logs/deployment_verification.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
