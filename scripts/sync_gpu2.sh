#!/bin/bash
# Copie le dépôt vers gpu2 (sans .git) et y écrit l'état git pour que chaque run puisse l'enregistrer.
# Usage : HDDL_REMOTE=/chemin/sur/gpu2/BE_HDDL bash scripts/sync_gpu2.sh
set -e
: "${HDDL_REMOTE:?définir HDDL_REMOTE, le dossier du dépôt sur gpu2}"
cd "$(dirname "$0")/.."
printf '{"commit": "%s", "diff_sha256": "%s"}\n' "$(git rev-parse HEAD)" "$({ git diff HEAD; git ls-files -o --exclude-standard -z | xargs -0 sha256sum; } | sha256sum | cut -c1-16)" > .git_state
rsync -a --exclude .git --exclude .scratch --exclude results --exclude scripts/env.local.sh ./ "gpu2:$HDDL_REMOTE/"
