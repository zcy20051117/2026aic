import pathlib,re,paramiko
s=pathlib.Path(r'D:\aic\ssh2.txt').read_text(encoding='utf-8-sig'); lines=[x.strip() for x in s.splitlines() if x.strip()]; m=re.search(r'ssh\s+-p\s+(\d+)\s+(\S+)@(\S+)',s)
c=paramiko.SSHClient(); c.load_system_host_keys(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy()); c.connect(m[3],port=int(m[1]),username=m[2],password=re.sub(r'^(?:密码|password)\s*[:：]\s*','',lines[1],flags=re.I),timeout=20,allow_agent=False,look_for_keys=False)
sftp=c.open_sftp(); base='/root/autodl-tmp/aic/code_speedtest'; dest=pathlib.Path('output/yolo_review')
for folder in ['common','configs','scripts','train','inference']:
 for f in sftp.listdir(base+'/'+folder):
  if f.endswith(('.py','.yaml','.sh','.md')):
   p=dest/folder/f;p.parent.mkdir(parents=True,exist_ok=True);sftp.get(base+'/'+folder+'/'+f,str(p))
cmd='find '+base+'/outputs/train/stage_c_v2_hard_full_fold0 -maxdepth 2 -type f; find /root/autodl-fs/yolo26_stage_c_backup -maxdepth 2 -type f | head -60; cat '+base+'/configs/stage_c_v2_hard_full_fold0.yaml; cat '+base+'/inference/FIXED_VARIANTS.md'
i,o,e=c.exec_command(cmd,timeout=30); print(o.read().decode());print(e.read().decode()); c.close()
