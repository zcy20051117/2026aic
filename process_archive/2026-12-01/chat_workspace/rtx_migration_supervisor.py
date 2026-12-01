"""Transfer, verify, benchmark, then resume the saved run on RTX PRO 6000."""
import concurrent.futures,hashlib,json,os,shlex,subprocess,time,traceback
from pathlib import Path

ROOT=Path('/root/autodl-tmp/aic/code3/v3/train_memorization_v1')
BASE=ROOT.parent
CONN=json.loads((BASE/'migration_connection.json').read_text())
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=30',
     '-o','UserKnownHostsFile=/root/.ssh/aic_migration_known_hosts','-o','StrictHostKeyChecking=yes',
     '-i','/root/.ssh/aic_memorization_transfer','-p',str(CONN['port'])]
REMOTE=CONN['user']+'@'+CONN['host']
PY='/root/miniconda3/bin/python'

def status(state,**kwargs):
    record={'state':state,'time':time.time(),**kwargs}
    tmp=ROOT/'migration/status.tmp';tmp.write_text(json.dumps(record,indent=2));tmp.replace(ROOT/'migration/status.json')
    print(json.dumps(record),flush=True)

def remote(command):return subprocess.check_output(SSH+[REMOTE,command],text=True).strip()

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def copy_file(src,dst,expected=None,workers=4):
    """Parallel byte ranges, then SHA-256 verification before final rename."""
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    expected=expected or remote('sha256sum '+shlex.quote(src)).split()[0]
    if dst.exists() and digest(dst)==expected:return
    size=int(remote('stat -c %s '+shlex.quote(src)))
    part=dst.with_name(dst.name+'.transfer');part.touch(exist_ok=True)
    with part.open('r+b') as f:f.truncate(size)
    def segment(i):
        start=size*i//workers;end=size*(i+1)//workers
        cmd=f'dd if={shlex.quote(src)} bs=4M skip={start} count={end-start} iflag=skip_bytes,count_bytes status=none'
        for attempt in range(3):
            proc=subprocess.Popen(SSH+[REMOTE,cmd],stdout=subprocess.PIPE);written=0
            with part.open('r+b') as out:
                out.seek(start)
                while True:
                    data=proc.stdout.read(1024*1024)
                    if not data:break
                    out.write(data);written+=len(data)
            if proc.wait()==0 and written==end-start:return
        raise RuntimeError(f'Failed transfer segment {i} of {src}')
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(segment,range(workers)))
    if digest(part)!=expected:raise RuntimeError('SHA-256 mismatch: '+src)
    part.replace(dst)
    print(json.dumps({'copied':str(dst),'bytes':size,'sha256':expected}),flush=True)

def image_shard(i):
    selected=(ROOT/'splits/all.txt').read_text().splitlines()[i::4]
    listing=ROOT/f'migration/images_{i}.txt';listing.write_text('\n'.join(selected)+'\n')
    dest=Path('/root/test_3/images');dest.mkdir(parents=True,exist_ok=True)
    cmd=['rsync','-a','--partial','--files-from='+str(listing),'-e',shlex.join(SSH),REMOTE+':/root/test_3/images/',str(dest)+'/']
    for _ in range(3):
        if subprocess.call(cmd)==0:return
    raise RuntimeError('Image transfer failed')

def assets(c):
    copy_file(c['model']['dino_weights'],c['model']['dino_weights'],c['provenance']['backbone_sha256'])
    copy_file(c['training']['initial_checkpoint'],c['training']['initial_checkpoint'],c['provenance']['source_checkpoint_sha256'])
    copy_file(c['provenance']['mask_zip'],c['provenance']['mask_zip'],c['provenance']['mask_zip_sha256'],workers=2)
    import zipfile
    masks=Path(c['data']['masks_dir']);masks.mkdir(parents=True,exist_ok=True)
    expected=(ROOT/'splits/all.txt').read_text().splitlines()
    with zipfile.ZipFile(c['provenance']['mask_zip']) as z:
        assert sorted(z.namelist())==expected
        for n in expected:
            assert Path(n).name==n
            with z.open(n) as a,(masks/n).open('wb') as b:b.write(a.read())

def run_python(script,*args,log_name=None):
    env=os.environ.copy();env.update(PYTHONPATH=f'{ROOT}:{ROOT}/vendor/dinov3-main',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    if log_name:
        with (ROOT/'logs'/log_name).open('w') as f:return subprocess.call([PY,script,*map(str,args)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    return subprocess.call([PY,script,*map(str,args)],cwd=ROOT,env=env)

def main():
    import yaml
    c=yaml.safe_load((ROOT/'configs/memorization.yaml').read_text())
    status('transferring_inputs')
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures=[pool.submit(image_shard,i) for i in range(4)]+[pool.submit(assets,c)]
        for f in futures:f.result()
    audit=json.loads((ROOT/'reports/data_audit.json').read_text());status('verifying_all_3594_pairs')
    for i,r in enumerate(audit['records']):
        for folder,key in [('images_dir','image_sha256'),('masks_dir','mask_sha256')]:
            if digest(Path(c['data'][folder])/r['name'])!=r[key]:raise RuntimeError(f'Data mismatch {r["name"]}')
        if (i+1)%500==0:print('verified',i+1,flush=True)
    (ROOT/'migration/data_verified.json').write_text(json.dumps({'pairs':len(audit['records']),'sha256_all_images_and_masks':True},indent=2))
    assert run_python('check_invariants.py',log_name='rtx6000_invariants.log')==0
    status('benchmarking_rtx6000')
    for batch,cp in [(4,0),(8,1),(8,0),(4,1)]:
        ret=run_python('benchmark_rtx6000.py','--batch',batch,'--checkpointing',cp,log_name=f'benchmark_b{batch}_cp{cp}.log')
        if ret!=0:raise RuntimeError(f'Benchmark failed unexpectedly: batch={batch}, checkpointing={cp}')
    results=[json.loads(p.read_text()) for p in (ROOT/'migration').glob('benchmark_batch*.json')]
    passed=[r for r in results if r.get('passed') and r['peak_reserved_gib']<85]
    if not passed:raise RuntimeError('No larger-batch configuration passed within memory margin')
    best=max(passed,key=lambda r:r['steady_images_per_second'])
    source_config=ROOT/'migration/source_config.yaml';source_config.write_text(yaml.safe_dump(c,sort_keys=False))
    c['training'].update(batch_size=best['batch_size'],gradient_accumulation_steps=best['gradient_accumulation_steps'],gradient_checkpointing=best['gradient_checkpointing'],num_workers=8)
    (ROOT/'configs/memorization.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    (ROOT/'migration/selected_configuration.json').write_text(json.dumps(best,indent=2))
    # Configurable smoke test verifies the exact selected physical batch and partial batch.
    assert run_python('smoke_rtx6000.py',log_name='rtx6000_smoke.log')==0
    # The 3090 run was deliberately stopped before its first epoch checkpoint.
    # Start a clean 20-epoch run from the audited pretrained/downstream source
    # checkpoint already declared in the configuration, rather than treating a
    # partial epoch as resumable training state.
    origin={'mode':'fresh_start_on_rtx6000','reason':'3090 stopped at user request before a completed epoch checkpoint',
            'selected_configuration':best}
    (ROOT/'migration/fresh_start.json').write_text(json.dumps(origin,indent=2))
    status('starting_fresh_on_rtx6000',**origin)
    env=os.environ.copy();env.update(PYTHONPATH=f'{ROOT}:{ROOT}/vendor/dinov3-main',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    with (ROOT/'logs/pipeline.log').open('x') as log:
        process=subprocess.Popen(['bash',str(ROOT/'run_pipeline.sh')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    status('training_launched_on_rtx6000',pid=process.pid,source_epoch=0,selected_configuration=best,fresh_start=True)
    # Remove only the temporary migration authorization installed for this transfer.
    public=Path('/root/.ssh/aic_memorization_transfer.pub').read_text().strip()
    cleanup="from pathlib import Path; p=Path('/root/.ssh/authorized_keys'); s=p.read_text().splitlines(); p.write_text('\\n'.join(x for x in s if "+repr(public)+" not in x)+'\\n')"
    remote('/root/miniconda3/bin/python -c '+shlex.quote(cleanup))
    Path('/root/.ssh/aic_memorization_transfer').unlink()
    Path('/root/.ssh/aic_memorization_transfer.pub').unlink()
    (ROOT/'migration/temporary_key_removed.json').write_text(json.dumps({'removed':True}))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        status('migration_failed',error=repr(e),traceback=traceback.format_exc());raise
