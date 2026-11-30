#!/usr/bin/env bash
# Chạy PPO + NSGA-II (offline, O1-O5, tham số solve trong rl/config.yaml) cho từng instance, MỖI FILE MỘT TIẾN TRÌNH
# (seed cố định, không phụ thuộc thứ tự file).  Dùng: run_batch.sh <ckpt> <out_dir> <seed> <sub/file> ...
# Tham số thêm cho NSGA-II qua biến EXTRA, vd: EXTRA="--ops O1 O2 O3 O4 O5 O6 --init-heur"
# vd: bash rl/outputs/compare/run_batch.sh rl/outputs/ppo_v2/checkpoints/best.pt rl/outputs/compare/ppo_v2 42 L/N100/L044_N100_R_R3.json
set -u
CK=$1; OUT=$2; SEED=$3; shift 3
cd "$(dirname "$0")/../.."   # thư mục rl/
for f in "$@"; do
  sub=$(dirname "$f"); name=$(basename "$f")
  [ -f "$OUT/$sub/$name" ] && { echo "skip $f"; continue; }
  PYTHONIOENCODING=utf-8 python ppo/solve.py --nsga2 --nsga2-mode offline --ckpt "$CK" --seed "$SEED" \
      --subfolder "$sub" --filename "$name" --nsga2-out "$OUT" ${EXTRA:-} 2>&1 | grep -E "^->|===|Error|error" 
done
echo DONE
