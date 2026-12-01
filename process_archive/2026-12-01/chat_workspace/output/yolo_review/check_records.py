import pathlib,re,paramiko
s=pathlib.Path(r'D:\aic\ssh2.txt').read_text(encoding='utf-8-sig'); lines=[x.strip() for x in s.splitlines() if x.strip()]; m=re.search(r'ssh\s+-p\s+(\d+)\s+(\S+)@(\S+)',s)
c=paramiko.SSHClient(); c.load_system_host_keys(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy()); c.connect(m[3],port=int(m[1]),username=m[2],password=re.sub(r'^(?:密码|password)\s*[:：]\s*','',lines[1],flags=re.I),timeout=20,allow_agent=False,look_for_keys=False)

sftp=c.open_sftp(); base='/root/autodl-tmp/aic/code_speedtest'; dest=pathlib.Path('output/yolo_review')
files=['outputs/stage_c/final_report.json','outputs/stage_c/mining_report.json','outputs/train/stage_c_v2_hard_full_fold0/best_metrics.json','outputs/train/stage_c_v2_hard_full_fold0/args.yaml','outputs/train/stage_c_v2_hard_full_fold0/epoch_metrics.csv','outputs/train/stage_c_v2_hard_full_fold0/hard_epoch_stats.jsonl','outputs/val/stage_c_v2_hard_full_fold0/metrics.json']
for f in files:
 try:
  p=dest/f;p.parent.mkdir(parents=True,exist_ok=True);sftp.get(base+'/'+f,str(p))
  if f.endswith('final_report.json') or f.endswith('best_metrics.json'): print(f, p.read_text())
 except FileNotFoundError: print('MISSING',f)
cmd="find /root/autodl-tmp/aic/code_speedtest/outputs/test1 -maxdepth 3 -type f -name '*.json' | head -40; sha256sum /root/autodl-tmp/aic/code_speedtest/outputs/train/stage_c_v2_hard_full_fold0/weights/best.pt /root/autodl-fs/yolo26_stage_c_backup/train/stage_c_v2_hard_full_fold0/weights/best.pt"
i,o,e=c.exec_command(cmd,timeout=40);print(o.read().decode());print(e.read().decode());c.close()
