#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" CUDA_CACHE_PATH="$PWD/cache/cuda" TORCH_EXTENSIONS_DIR="$PWD/cache/extensions"
mkdir -p tmp cache
sha256sum -c frozen.sha256
cards=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2>22000 && $3<5 {print $1}')
set -- $cards
[[ $# -ge 4 ]] || exit 4
date -u
sha256sum frozen.sha256
pids=()
for tag in base0 prorl0 base1 prorl1;do
 [[ ! -e "$tag.jsonl.gz" ]] || exit 5
 CUDA_VISIBLE_DEVICES="$1" ../rg_matched/.venv/bin/python -Bu collect.py "${tag%?}" "${tag: -1}" >"$tag.log" 2>&1 &
 pids+=($!)
 shift
done
state=0
for pid in "${pids[@]}";do wait "$pid" || state=1; done
tail -n 4 *.log
exit $state
