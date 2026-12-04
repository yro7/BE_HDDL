#!/bin/bash
# Calcule les réponses des modèles présents sur cette machine et les envoie au Space Hugging Face.
# À lancer sur une machine GPU qui a des checkpoints, depuis la racine du dépôt, sur la branche demo :
#   git fetch && git switch demo && git pull
#   bash demo/publish.sh
# Les fichiers partent en pull request sur le Space : le propriétaire du Space la valide ensuite.
set -e
cd "$(dirname "$0")/.."
SPACE=Ykuzaa/ssl-robustesse-corruptions

echo "=== 1/3 Images et réponses des modèles (GPU, quelques minutes)"
bash scripts/py.sh demo/export.py
echo
echo "Modèles exportés sur cette machine :"
ls demo/site/predictions/

echo
echo "=== 2/3 Connexion à Hugging Face"
if command -v hf > /dev/null; then HF=hf; else HF="uvx --from huggingface_hub hf"; fi
if ! $HF auth whoami > /dev/null 2>&1; then
    echo "Pas encore connecté. Il faut un token :"
    echo "  huggingface.co -> Settings -> Access Tokens -> Create new token -> type Write, puis le coller ici."
    $HF auth login
fi
$HF auth whoami

echo
echo "=== 3/3 Envoi au Space (pull request)"
$HF upload $SPACE demo/site . --repo-type space --create-pr \
    --commit-message "Réponses des modèles de $(hostname)"
echo
echo "Fini. Préviens Mehdi : il valide la pull request sur https://huggingface.co/spaces/$SPACE/discussions"
