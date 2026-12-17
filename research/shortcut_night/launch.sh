#!/usr/bin/env bash
set -eu
seed=$1
mode=$2
shift 2
i=0
for arm in "$@"; do
    i=$((i+1))
    if [ "$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; then
        echo "busy $i"
        continue
    fi
    (
        export CUDA_VISIBLE_DEVICES=$i
        if [ "$mode" = test ]; then
            "$PY" -u night.py "$seed" "$arm" 20 test
        else
            "$PY" -u night.py "$seed" "$arm" "$mode"
        fi
    ) </dev/null >"$mode-$seed-$arm.log" 2>&1 &
done
wait
