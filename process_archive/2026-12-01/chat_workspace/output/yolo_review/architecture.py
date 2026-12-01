import pathlib,re,paramiko
s=pathlib.Path(r'D:\aic\ssh2.txt').read_text(encoding='utf-8-sig'); lines=[x.strip() for x in s.splitlines() if x.strip()]; m=re.search(r'ssh\s+-p\s+(\d+)\s+(\S+)@(\S+)',s)
c=paramiko.SSHClient(); c.load_system_host_keys(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy()); c.connect(m[3],port=int(m[1]),username=m[2],password=re.sub(r'^(?:密码|password)\s*[:：]\s*','',lines[1],flags=re.I),timeout=20,allow_agent=False,look_for_keys=False)

cmd="cat /root/autodl-tmp/aic/code_speedtest/env.sh; head -110 /root/autodl-tmp/aic/code_speedtest/logs/stage_c_20260918_103954.log; find /root -path '*/nn/modules/head.py' -o -name 'yolo26-sem.yaml' 2>/dev/null | head -20"
i,o,e=c.exec_command(cmd,timeout=50);print(o.read().decode());print(e.read().decode());c.close()
