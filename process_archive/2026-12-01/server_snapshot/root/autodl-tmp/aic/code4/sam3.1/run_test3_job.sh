#!/usr/bin/env bash
set -uo pipefail
cd /root/autodl-tmp/aic/code4/sam3.1
bash run_test3_e17_single_gpu.sh
job_status=$?
printf '%s\n' "$job_status" > logs/test3_job.exitcode
exit "$job_status"
