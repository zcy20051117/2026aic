from memorization_remote import connect
from pathlib import Path
import json,re

old=connect();new=connect(r'D:\aic\ssh5.txt')
o=old.open_sftp();n=new.open_sftp()
public=n.open('/root/.ssh/aic_memorization_transfer.pub').read().decode().strip()
auth='/root/.ssh/authorized_keys'
try:existing=o.open(auth).read().decode()
except FileNotFoundError:existing=''
line='restrict '+public
if public not in existing:
    with o.open(auth,'a') as f:f.write(('\n' if existing and not existing.endswith('\n') else '')+line+'\n')
    o.chmod(auth,0o600)
command=Path(r'D:\aic\ssh.txt').read_text().splitlines()[0].strip()
m=re.fullmatch(r'ssh\s+-p\s+(\d+)\s+([^@\s]+)@([^\s]+)',command)
key=old.get_transport().get_remote_server_key()
with n.open('/root/.ssh/aic_migration_known_hosts','w') as f:f.write(f'[{m[3]}]:{m[1]} {key.get_name()} {key.get_base64()}\n')
connection={'host':m[3],'port':int(m[1]),'user':m[2],'source_root':'/root/autodl-tmp/aic/code3/v3/train_memorization_v1'}
with n.open('/root/autodl-tmp/aic/code3/v3/migration_connection.json','w') as f:f.write(json.dumps(connection))
print('Restricted migration key configured; no password copied.')
o.close();n.close();old.close();new.close()
