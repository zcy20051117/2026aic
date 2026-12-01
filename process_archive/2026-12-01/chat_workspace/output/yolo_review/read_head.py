import pathlib,re,paramiko
s=pathlib.Path(r'D:\aic\ssh2.txt').read_text(encoding='utf-8-sig'); lines=[x.strip() for x in s.splitlines() if x.strip()]; m=re.search(r'ssh\s+-p\s+(\d+)\s+(\S+)@(\S+)',s)
c=paramiko.SSHClient(); c.load_system_host_keys(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy()); c.connect(m[3],port=int(m[1]),username=m[2],password=re.sub(r'^(?:密码|password)\s*[:：]\s*','',lines[1],flags=re.I),timeout=20,allow_agent=False,look_for_keys=False)

sftp=c.open_sftp()
for f in ['nn/modules/head.py','cfg/models/26/yolo26-sem.yaml']:
 remote='/root/autodl-tmp/aic/code/.venv/lib/python3.12/site-packages/ultralytics/'+f
 dst=pathlib.Path('output/yolo_review/architecture')/pathlib.Path(f).name; dst.parent.mkdir(parents=True,exist_ok=True); sftp.get(remote,str(dst))
 if f.endswith('.yaml'): print(dst.read_text())
 else:
  t=dst.read_text(); pos=t.find('class SemanticSegment'); print(t[pos:pos+14500])
c.close()
