#!/bin/bash
# Partially noisy train (p = 0.25, 0.5), LeJEPA and I-JEPA, one run at a time on the one GPU.
# I-JEPA runs with Mehdi's code (git archive of origin/ijepa in $IJ) and its own venv, through ijepa_train.py
# (activation checkpointing, his batch of 512 does not fit otherwise).
# Gate: if the local I-JEPA p = 0 does not reproduce his 59.3 within 4 points, the other I-JEPA runs are skipped.
#
#   setsid nohup bash experiments/pilote_ijepa_vs_lejepa/queue_partiel.sh > /scratch/hddl/pilote_partiel.log 2>&1 < /dev/null &
#   SKIP_P05_S1=1 to leave out the two p = 0.5 seed-1 runs.
set -u
ROOT=/root/hddl
PILOT=$ROOT/experiments/pilote_ijepa_vs_lejepa
IJ=/scratch/hddl/ijepa_mehdi
C10C=/scratch/hddl/ext/cifar10c_dl/CIFAR-10-C
IJEPA_OK=1
FAILED=0

lejepa() {  # p seed
    echo "=== $(date +'%F %T') LeJEPA p$1 s$2"
    bash $ROOT/scripts/py.sh $PILOT/run.py --p $1 --seed $2 || { echo "FAILED LeJEPA p$1 s$2"; FAILED=$((FAILED + 1)); }
}

ijepa() {  # p seed
    local name=ijepa_e100_p$1_s$2
    if [ $IJEPA_OK != 1 ]; then echo "=== skip $name (gate)"; return; fi
    echo "=== $(date +'%F %T') I-JEPA p$1 s$2"
    cp $PILOT/ijepa_configs/local_e100_p$1.yaml $IJ/configs/
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash $IJ/scripts/py.sh $PILOT/ijepa_train.py \
        --config configs/local_e100_p$1.yaml --seed $2 --name $name \
        || { echo "FAILED I-JEPA train $name"; FAILED=$((FAILED + 1)); return; }
    bash $IJ/scripts/py.sh scripts/eval_ckpt.py $name --cifar10c $C10C || { echo "FAILED I-JEPA his eval $name"; FAILED=$((FAILED + 1)); }
    bash $ROOT/scripts/py.sh $PILOT/eval_ijepa.py $name || { echo "FAILED I-JEPA our eval $name"; FAILED=$((FAILED + 1)); }
    mkdir -p $PILOT/results/ijepa && cp -r $IJ/results/$name $PILOT/results/ijepa/
}

gate() {
    local f=$IJ/results/ijepa_e100_p0_s0/eval_target.json
    if python3 -c "import json, sys; a = json.load(open(sys.argv[1]))['clean']['linear']; print('I-JEPA p0 s0 linear', round(a, 4)); sys.exit(abs(a - 0.593) > 0.04)" $f; then
        echo "=== GATE OK"
    else
        echo "=== GATE FAILED: I-JEPA p0 s0 does not reproduce 59.3, I-JEPA runs skipped"
        IJEPA_OK=0
    fi
}

lejepa 0.25 0
ijepa 0 0
gate
ijepa 0.25 0
lejepa 0.5 0
ijepa 0.5 0
lejepa 0.25 1
ijepa 0.25 1
if [ "${SKIP_P05_S1:-0}" != 1 ]; then
    lejepa 0.5 1
    ijepa 0.5 1
fi
echo "=== $(date +'%F %T') queue done, $FAILED failure(s)"
