"""Collect authorized AIC source snapshots, sanitize secrets, and inventory provenance."""
import collections
import hashlib
import io
import json
import os
import re
import tarfile
from pathlib import Path

from memorization_remote import connect

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE / 'github_archive_checkout'
DEST = CHECKOUT / 'process_archive' / '2026-12-01'
SOURCE_EXT = {'.py', '.pyi', '.sh', '.bash', '.ps1', '.bat', '.cmd', '.js', '.mjs', '.cjs', '.ts', '.tsx', '.jsx', '.html', '.css', '.scss', '.c', '.cc', '.cpp', '.cu', '.h', '.hpp', '.ipynb'}
TEXT_EXT = {'.yaml', '.yml', '.toml', '.ini', '.cfg', '.md', '.txt', '.json', '.jsonl', '.csv', '.log'}
SPECIAL = {'Dockerfile', 'Makefile', 'LICENSE', 'LICENSE.txt', 'NOTICE', 'CMakeLists.txt', '.gitignore', '.gitattributes', 'requirements.lock'}
SKIP_DIRS = {'.git', '.venv', 'venv', 'env', 'envs', 'site-packages', 'node_modules', '__pycache__', '.pytest_cache', '.cache', '.mypy_cache', '.ruff_cache', '.ipynb_checkpoints', '.ssh', '.codex', '.superpowers', '.spyproject', 'github_archive_checkout', 'items', 'attempts', '.migration_ssh3_20261028', '.autodl'}
SKIP_NAMES = re.compile(r'(?i)^(ssh.*\.(txt|md)|id_(rsa|ed25519).*|known_hosts.*|authorized_keys|\.env(?:\..*)?|.*(?:credentials|secrets)\.(json|ya?ml|txt))$')
LIMIT = 8 * 1024 * 1024
known_secrets = []
for path in Path(r'D:\aic').glob('ssh*.txt'):
    lines = path.read_text(errors='replace').splitlines()
    if len(lines) > 1 and len(lines[1].strip()) >= 8:
        known_secrets.append(lines[1].strip())

inventory, omitted, sanitized = [], collections.Counter(), []


def eligible(path):
    p = Path(path)
    if SKIP_NAMES.match(p.name) and p.name != '.env.example':
        return False
    if p.suffix.lower() in {'.pem', '.key', '.p12', '.pfx'}:
        return False
    return p.suffix.lower() in SOURCE_EXT | TEXT_EXT or p.name in SPECIAL


def clean(text):
    reasons = []
    for secret in known_secrets:
        if secret in text:
            text = text.replace(secret, 'REDACTED_CREDENTIAL')
            reasons.append('known SSH password')
    patterns = [
        (r'-----BEGIN [^-]*PRIVATE KEY-----[\s\S]*?-----END [^-]*PRIVATE KEY-----', 'REDACTED_PRIVATE_KEY'),
        (r'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9_-]{24,})\b', 'REDACTED_TOKEN'),
        (r'(https?://)[^\s/@:]+:[^\s/@]+@', r'\1REDACTED@'),
    ]
    for pattern, replacement in patterns:
        text, count = re.subn(pattern, replacement, text)
        if count:
            reasons.append(replacement)
    # Literal assignments only: leave variable references and environment lookups intact.
    pattern = re.compile(r'''(?i)(\b(?:password|passwd|pwd|api_key|access_token|auth_token|secret_key)\b["']?\s*[:=]\s*)(["'])([^"'\r\n]{8,})(\2)''')
    def redact(match):
        value = match[3]
        if any(word in value.lower() for word in ['redacted', 'example', 'your_', 'password', 'getenv', 'environ']):
            return match[0]
        reasons.append('literal credential assignment')
        return match[1] + match[2] + 'REDACTED_CREDENTIAL' + match[4]
    text = pattern.sub(redact, text)
    return text, sorted(set(reasons))


def include(data, relative, origin):
    if len(data) > LIMIT:
        omitted['text_over_8MiB'] += 1
        return
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError:
        try:
            text = data.decode('gb18030')
        except UnicodeDecodeError:
            omitted['non_text_encoding'] += 1
            return
    if '\x00' in text:
        omitted['binary_content'] += 1
        return
    if str(relative).endswith('.ipynb'):
        try:
            notebook = json.loads(text)
            for cell in notebook.get('cells', []):
                if 'outputs' in cell:
                    cell['outputs'] = []
                    cell['execution_count'] = None
            text = json.dumps(notebook, ensure_ascii=False, indent=1)
        except ValueError:
            pass
    text, reasons = clean(text)
    target = DEST / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8', newline='\n')
    if reasons:
        sanitized.append({'path': relative.as_posix(), 'reasons': reasons})
    inventory.append({'path': relative.as_posix(), 'origin': origin, 'source_bytes': len(data), 'archived_bytes': target.stat().st_size, 'archived_sha256': hashlib.sha256(target.read_bytes()).hexdigest()})


def local(root, label):
    count = 0
    for current, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not (Path(current) / d).is_symlink())
        for name in sorted(files):
            source = Path(current) / name
            if not eligible(source):
                omitted['local_non_code_or_secret_filename'] += 1
                continue
            try:
                if source.stat().st_size > LIMIT:
                    omitted['text_over_8MiB'] += 1
                    continue
                include(source.read_bytes(), Path(label) / source.relative_to(root), str(source))
                count += 1
            except (OSError, ValueError) as error:
                omitted[type(error).__name__] += 1
    print(json.dumps({'source': label, 'collected': count}), flush=True)


def remote():
    client = connect(r'D:\aic\ssh.txt')
    # Pack eligible text files in memory on the server; no changes to source files.
    remote_code = '''import os,sys,tarfile,re
roots=['/root/autodl-tmp/aic','/root/111','/root/zzz','/root/splits']
skip=SKIP
extensions=EXTENSIONS
special=SPECIAL
deny=re.compile(DENY)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as out:
 for root in roots:
  if not os.path.isdir(root):continue
  for current,dirs,files in os.walk(root,followlinks=False):
   dirs[:]=sorted(d for d in dirs if d not in skip and not os.path.islink(os.path.join(current,d)))
   for name in sorted(files):
    p=os.path.join(current,name)
    if deny.match(name) or os.path.islink(p):continue
    if os.path.splitext(name)[1].lower() not in extensions and name not in special:continue
    try:
     if os.path.getsize(p)<=8388608:out.add(p,arcname=p.lstrip('/'),recursive=False)
    except OSError:pass
 for name in sorted(os.listdir('/root')):
  p='/root/'+name
  if os.path.isfile(p) and not os.path.islink(p) and not deny.match(name) and os.path.splitext(name)[1].lower() in extensions and os.path.getsize(p)<=8388608:
   out.add(p,arcname=p.lstrip('/'),recursive=False)
'''
    remote_code = remote_code.replace('SKIP', repr(SKIP_DIRS)).replace('EXTENSIONS', repr(SOURCE_EXT | TEXT_EXT)).replace('SPECIAL', repr(SPECIAL)).replace('DENY', repr(SKIP_NAMES.pattern))
    import shlex
    _, stdout, stderr = client.exec_command('python -c ' + shlex.quote(remote_code), timeout=1800)
    count = 0
    with tarfile.open(fileobj=stdout, mode='r|') as stream:
        for member in stream:
            if not member.isfile() or '..' in Path(member.name).parts:
                continue
            include(stream.extractfile(member).read(), Path('server_snapshot') / member.name, '/' + member.name)
            count += 1
            if count % 500 == 0:
                print(json.dumps({'server_files': count}), flush=True)
    error = stderr.read().decode(errors='replace')
    code = stdout.channel.recv_exit_status()
    client.close()
    print(json.dumps({'server_files': count, 'exit_code': code, 'stderr_bytes': len(error)}), flush=True)
    if code:
        raise RuntimeError('Remote archive failed')


if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=False)
    local(Path(r'D:\aic'), 'local_aic')
    local(HERE, 'chat_workspace')
    # The local archive also contains original model code used by the single-file builder.
    with tarfile.open(HERE / 'memorization_code_and_config.tar.gz') as bundle:
        for member in bundle:
            name = member.name.removeprefix('./')
            if member.isfile() and '..' not in Path(name).parts and eligible(name) and member.size <= LIMIT:
                include(bundle.extractfile(member).read(), Path('historical_memorization_bundle') / name, 'memorization_code_and_config.tar.gz:' + name)
    remote()
    meta = DEST / 'documentation'
    meta.mkdir(exist_ok=True)
    (meta / 'file_manifest.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')
    (meta / 'sanitization_report.json').write_text(json.dumps({'files': sanitized, 'omissions': dict(omitted), 'excluded_directories': sorted(SKIP_DIRS)}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'total_files': len(inventory), 'total_MiB': sum(x['archived_bytes'] for x in inventory)/2**20, 'sanitized_files': len(sanitized), 'omissions': dict(omitted)}), flush=True)
