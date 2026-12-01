import os
import posixpath
import paramiko

# ==========================
# 修改这里
# ==========================
#ssh -p 48702 root@connect.nmb1.seetacloud.com
#tawi3NUlEwbE
HOST = "connect.nmb1.seetacloud.com"
PORT = 48702              # AutoDL默认22，如果不是请修改
USERNAME = "root"
PASSWORD = "REDACTED_CREDENTIAL"

LOCAL_DIR = r"D:/aic/dataset/test_2/images"        # 本地文件夹
REMOTE_DIR = "/root/autodl-fs/aic/test_2/images"  # 已存在的远程文件夹
# ==========================

# 建立SSH连接
transport = paramiko.Transport((HOST, PORT))
transport.connect(username=USERNAME, password=PASSWORD)

sftp = paramiko.SFTPClient.from_transport(transport)

# 遍历上传
i = 0
for root, _, files in os.walk(LOCAL_DIR):
    relative = os.path.relpath(root, LOCAL_DIR)

    for file in files:
        i+=1
        local_path = os.path.join(root, file)

        if relative == ".":
            remote_path = posixpath.join(REMOTE_DIR, file)
        else:
            remote_path = posixpath.join(
                REMOTE_DIR,
                relative.replace("\\", "/"),
                file
            )

        print(f"上传: {local_path}")
        print(f"已上传：{i}个项目")
        sftp.put(local_path, remote_path)

print("全部上传完成！")

sftp.close()
transport.close()