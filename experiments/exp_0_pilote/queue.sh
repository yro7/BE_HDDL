#!/bin/bash
# Lance une liste de runs les uns après les autres.
# Usage : bash experiments/exp_0_pilote/queue.sh <fichier de runs> <log>
# Le fichier de runs contient une ligne d'arguments de src/train.py par run (lignes # ignorées).
cd "$(dirname "$0")/../.."
while read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  echo "=== $(date '+%F %T') $line" >> "$2"
  bash scripts/py.sh src/train.py $line >> "$2" 2>&1 || echo "ÉCHEC $line" >> "$2"
done < "$1"
echo "=== $(date '+%F %T') fin" >> "$2"
