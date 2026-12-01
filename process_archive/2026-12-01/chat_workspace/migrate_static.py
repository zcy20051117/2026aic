"""Run on target: transfer only explicit experiment inputs and source code."""
import json,subprocess,time
from pathlib import Path
base=Path('/root/autodl-tmp/aic/code3/v3');p=json.loads((base/'migration_connection.json').read_text())
root=base/'train_memorization_v1'
if root.exists():raise FileExistsError(root)
ssh=['ssh','-o','BatchMode=yes','-o','UserKnownHostsFile=/root/.ssh/aic_migration_known_hosts','-o','StrictHostKeyChecking=yes','-i','/root/.ssh/aic_memorization_transfer','-p',str(p['port']),p['user']+'@'+p['host']]
ex='autodl-tmp/aic/code3/v3/train_memorization_v1'
exclude=[ex+'/weights',ex+'/logs',ex+'/smoke',ex+'/code_and_config.tar.gz',ex+'/reports/status.json',ex+'/reports/progress.json',ex+'/reports/history.json',ex+'/reports/epoch_*',ex+'/reports/migration_pause.json']
inputs=['test_3/images','autodl-tmp/aic/code2/model/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
        'autodl-tmp/aic/code2/loveda/outputs/dino25_loveda15_w11/last.pt','autodl-tmp/aic/code3/v3/data/masks',
        'autodl-tmp/aic/code3/v3/test3_submission.zip',ex]
command='tar -C /root '+ ' '.join('--exclude='+x for x in exclude)+' -cf - '+' '.join(inputs)
start=time.time();src=subprocess.Popen(ssh+[command],stdout=subprocess.PIPE)
dst=subprocess.Popen(['tar','-C','/root','-xf','-'],stdin=src.stdout);src.stdout.close()
ret=dst.wait();source_ret=src.wait()
if ret or source_ret:raise RuntimeError(f'transfer failed: {ret}, {source_ret}')
for d in ['logs','weights','smoke','migration']: (root/d).mkdir(exist_ok=True)
(root/'reports/static_transfer.json').write_text(json.dumps({'complete':True,'seconds':time.time()-start},indent=2))
print('STATIC_TRANSFER_COMPLETE',time.time()-start,flush=True)
