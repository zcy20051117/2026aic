#!/bin/bash

set +e

echo "===================================================="
echo " HF / GitHub 网络与下载测试"
echo " Time: $(date)"
echo "===================================================="
echo

test_http () {
    NAME="$1"
    URL="$2"

    echo "----------------------------------------------------"
    echo "[HTTP TEST] $NAME"
    echo "URL: $URL"

    curl -4 -L \
        --connect-timeout 8 \
        --max-time 20 \
        -o /dev/null \
        -sS \
        -w "HTTP_CODE: %{http_code}\nDNS_TIME: %{time_namelookup}s\nCONNECT_TIME: %{time_connect}s\nTLS_TIME: %{time_appconnect}s\nFIRST_BYTE: %{time_starttransfer}s\nTOTAL_TIME: %{time_total}s\nSPEED: %{speed_download} bytes/s\n" \
        "$URL"

    echo
}

test_git () {
    NAME="$1"
    URL="$2"

    echo "----------------------------------------------------"
    echo "[GIT TEST] $NAME"
    echo "URL: $URL"

    START=$(date +%s)

    timeout 30 git ls-remote "$URL" HEAD

    CODE=$?
    END=$(date +%s)

    echo "耗时: $((END-START)) 秒"

    if [ $CODE -eq 0 ]; then
        echo "✅ Git 仓库访问正常"
    else
        echo "❌ Git 仓库访问失败，code=$CODE"
    fi

    echo
}

echo
echo "================ HTTP 测试 ================"
echo

test_http \
    "Hugging Face 官方" \
    "https://huggingface.co"

test_http \
    "Hugging Face Mirror" \
    "https://hf-mirror.com"

test_http \
    "LoveDA - HF 官方" \
    "https://huggingface.co/datasets/chloechia/loveda"

test_http \
    "LoveDA - HF Mirror" \
    "https://hf-mirror.com/datasets/chloechia/loveda"

test_http \
    "GitHub 官方" \
    "https://github.com"

test_http \
    "GitHub ghproxy" \
    "https://ghproxy.net"

test_http \
    "GitHub ghfast" \
    "https://ghfast.top"


echo
echo "================ Git 测试 ================="
echo

test_git \
    "LoveDA HF Mirror" \
    "https://hf-mirror.com/datasets/chloechia/loveda"

test_git \
    "GitHub 官方" \
    "https://github.com/huggingface/huggingface_hub.git"

test_git \
    "GitHub ghfast" \
    "https://ghfast.top/https://github.com/huggingface/huggingface_hub.git"


echo
echo "================ 实际文件下载测试 ================="
echo

rm -f /tmp/hf_test_readme.md

echo "[TEST] 从 HF Mirror 下载 LoveDA README"
START=$(date +%s)

curl -4 -L \
    --connect-timeout 10 \
    --max-time 30 \
    -o /tmp/hf_test_readme.md \
    "https://hf-mirror.com/datasets/chloechia/loveda/resolve/main/README.md"

CODE=$?
END=$(date +%s)

if [ $CODE -eq 0 ] && [ -s /tmp/hf_test_readme.md ]; then
    echo "✅ 下载成功"
    echo "文件大小:"
    ls -lh /tmp/hf_test_readme.md
    echo "耗时: $((END-START)) 秒"
else
    echo "❌ 下载失败"
fi

echo
echo "===================================================="
echo "测试结束"
echo "===================================================="