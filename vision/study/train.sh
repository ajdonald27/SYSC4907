#!/usr/bin/env bash
# Usage: ./train.sh NAME [key=value ...]   e.g. ./train.sh s960 model=yolo26s.pt imgsz=960
# Defaults match Liam's 50-epoch runs; later key=value arguments override them.
set -eu
name=${1:?usage: train.sh NAME [key=value ...]}; shift
R=$(cd "$(dirname "$0")" && pwd)
declare -A a=([model]=yolo26n.pt [data]=$R/data.yaml [epochs]=50 [imgsz]=640 [batch]=8 [seed]=42
              [device]=0 [optimizer]=AdamW [lr0]=0.002 [warmup_bias_lr]=0.0 [project]=$R/runs)
for kv in "$@"; do a[${kv%%=*}]=${kv#*=}; done
args=(); for k in "${!a[@]}"; do args+=("$k=${a[$k]}"); done
mkdir -p "$R/weights"
cd "$R/weights"   # pretrained weights download here
exec "$R/.venv/bin/yolo" detect train "${args[@]}" name="$name"
