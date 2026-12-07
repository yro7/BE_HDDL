#!/bin/bash
# Lance une expérience en arrière-plan et pousse ses résultats (le results/ de l'expérience) sur la branche courante
# après chaque run évalué. Pour partager des runs entre deux machines GPU : chacune lance sa part, les résultats se
# retrouvent dans git. Les checkpoints restent sur la machine ($HDDL_RUNS).
#
# Depuis la racine du dépôt, sur une branche :
#   bash scripts/run_and_push.sh experiments/<exp>/run.py [options de run.py]
# Le script vérifie le GPU, le venv, les données et le droit de push, puis rend la main : la grille continue même
# après une déconnexion. Il affiche le chemin du log.

set -uo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SELF")/.."
source scripts/env.sh

DETACHED=0
if [ "${1:-}" = "--detached" ]; then DETACHED=1; shift; fi
if [ $# -lt 1 ]; then echo "usage : bash scripts/run_and_push.sh experiments/<exp>/run.py [options]"; exit 2; fi
RUN=$1
shift
EXP=$(dirname "$RUN")
NAME=$(basename "$EXP")
LOG="$HDDL_RUNS/$NAME/run_and_push.log"
POLL=${POLL:-60}  # seconds between two looks at results/

if [ $DETACHED = 0 ]; then
    fail() { echo "STOP : $*"; exit 1; }
    BRANCH=$(git symbolic-ref --short -q HEAD) || fail "HEAD détaché, passer sur une branche (git switch <branche>)"
    [ -f "$RUN" ] || fail "$RUN introuvable (bonne branche ? git pull ?)"
    nvidia-smi -L || fail "pas de GPU visible"
    [ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ] || fail "pas de venv dans $UV_PROJECT_ENVIRONMENT : uv sync"
    [ -d "$HDDL_SCRATCH/data" ] || fail "pas de données dans $HDDL_SCRATCH/data : bash scripts/py.sh scripts/prepare_data.py"
    git config user.email > /dev/null || fail "git config user.email manquant, les résultats ne pourraient pas être commités"
    GIT_TERMINAL_PROMPT=0 git push -q --dry-run origin "$BRANCH" || fail "git push vers origin/$BRANCH impossible sans mot de passe"
    if [ -n "$(git status --porcelain -- src experiments ':(exclude)experiments/*/results/*')" ]; then
        echo "attention : du code non commité, les runs seront marqués dirty (git status)"
    fi
    mkdir -p "$(dirname "$LOG")"
    setsid nohup bash "$SELF" --detached "$RUN" "$@" >> "$LOG" 2>&1 < /dev/null &
    echo "lancé en arrière-plan (pid $!) sur la branche $BRANCH. Suivre : tail -f $LOG"
    exit 0
fi

BRANCH=$(git symbolic-ref --short HEAD)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
shopt -s nullglob

evals() { local f=("$EXP"/results/runs/*.eval.json "$EXP"/results/runs/*/*.eval.json); echo ${#f[@]}; }  # */: train_and_evaluate_on_corruptions, one folder per model

push() {  # commits what results/ gained, then pushes; a failed push is retried at the next run
    git add -A -- "$EXP/results"
    git diff --cached --quiet -- "$EXP/results" || git commit -q -m "results: $NAME, $1 ($GPU)" -- "$EXP/results"
    GIT_TERMINAL_PROMPT=0 git push -q origin "$BRANCH" || echo "=== push raté, nouvel essai au prochain run"
}

echo "=== $(date '+%F %T') $RUN $* sur $GPU, branche $BRANCH, commit $(git rev-parse --short HEAD)"
bash scripts/py.sh "$RUN" "$@" &
PID=$!
seen=$(evals)
while kill -0 $PID 2> /dev/null; do
    sleep "$POLL"
    n=$(evals)
    if [ "$n" != "$seen" ]; then
        seen=$n
        push "runs évalués : $n"
    fi
done
status=0
wait $PID || status=$?
push "fin, code $status"
echo "=== $(date '+%F %T') fini, code $status"
