#!/usr/bin/env bash
# Runs every Phase 0 test that has not finished yet. Safe to stop and rerun at any time.
cd "$(dirname "$0")/../.." || exit 1
export CUDA_PATH=${CUDA_PATH:-D:/Tools/CUDA/v13.2} PYTHONPATH=python PYTHONWARNINGS=ignore
py=.venv/Scripts/python.exe logs=results/phase0
learn() { [ -f "data/quant/$1-$2.safetensors" ] || $py -u python/phase0/make_learned.py --model "$1" --tag "$2" "${@:4}" >> "$logs/$3" 2>&1; }
evaluate() { $py -u python/phase0/run_eval.py --model "$1" --tag "$2" "${@:4}" >> "$logs/$3" 2>&1; }
set -e

m=Qwen2.5-3B-Instruct
evaluate $m plain eval-plain-3B.log --starts 2 --n 10
learn $m learned learned-3B.log
evaluate $m learned eval-learned-3B.log --questions 500 --fixed 2 4 8
evaluate $m learned eval-learned-3B-full.log --out-tag learned-full --fixed 2 --starts 2 --n 10 --kv rebuild

m=Qwen2.5-1.5B-Instruct
learn $m learned learned-1.5B.log
evaluate $m learned eval-learned-1.5B.log --questions 500 --batch 128 --starts 2
evaluate $m learned eval-learned-1.5B.log --questions 500 --batch 128 --starts 4 --n 50

m=Qwen2.5-7B-Instruct
learn $m learned learned-7B.log --calib-from Qwen2.5-3B-Instruct
evaluate $m learned eval-learned-7B.log --questions 500 --batch 24 --on-the-fly --final 8 --fixed 8 4 2 --starts 2
evaluate $m learned eval-learned-7B.log --questions 500 --batch 24 --on-the-fly --final 8 --fixed 8 4 2 --starts 4 --n 50
echo "Phase 0 runs complete"
