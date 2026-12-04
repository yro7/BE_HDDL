#!/bin/bash
# Débit d'entraînement quand on lance k runs en même temps sur le GPU, avec et sans channels_last.
# Chaque process compile, fait 5 pas, puis attend les autres (--sync_dir) avant de chronométrer.
# Sorties : results/exp_0_pilote/debit/ (bench.jsonl, dmon_*.txt = utilisation SM et mémoire, profils)
# Usage : setsid nohup bash experiments/exp_0_pilote/bench_parallele.sh > /scratch/hddl/bench_parallele.log 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
source scripts/env.sh
OUT=results/exp_0_pilote/debit
SYNC="$HDDL_SCRATCH/bench_sync"
mkdir -p "$OUT"

run() {  # arch pas k channels_last [--profile]
    local arch=$1 steps=$2 k=$3 cl=$4 extra=$5
    local tag="k${k}_cl${cl}" flag="" pids=""
    [ "$cl" = 1 ] && flag="--channels_last"
    rm -rf "$SYNC" && mkdir -p "$SYNC"
    nvidia-smi dmon -s u -d 1 > "$OUT/dmon_${arch}_${tag}.txt" &
    local dm=$!
    for i in $(seq 1 "$k"); do
        bash scripts/py.sh src/train.py --dataset imagenette --arch "$arch" --res 128 --bench "$steps" --seed "$i" \
            --exp exp_0_pilote/debit --sync_dir "$SYNC" --sync_n "$k" --tag "$tag" $flag $extra \
            > "$OUT/${arch}_${tag}_$i.log" 2>&1 &
        pids="$pids $!"
    done
    wait $pids
    kill $dm
    echo "fini $arch $tag $(date +%H:%M:%S)"
}

run resnet18 400 1 0 --profile
run resnet18 400 1 1 --profile
run resnet50 150 1 0 --profile
run resnet50 150 1 1 --profile
for k in 2 3 4; do run resnet18 400 $k 0; run resnet18 400 $k 1; done
for k in 2; do run resnet50 150 $k 0; run resnet50 150 $k 1; done
echo "BENCH TERMINÉ"
