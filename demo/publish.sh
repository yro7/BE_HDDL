#!/bin/bash
# Calcule les réponses des modèles présents sur cette machine et les envoie au Space Hugging Face.
# À lancer sur une machine GPU qui a des checkpoints, depuis la racine du dépôt, sur la branche demo :
#   git fetch && git switch demo && git pull
#   bash demo/publish.sh
# Les fichiers partent en pull request sur le Space : le propriétaire du Space la valide ensuite.
set -e
cd "$(dirname "$0")/.."
SPACE=Ykuzaa/ssl-robustesse-corruptions

echo "=== 1/4 Connexion à Hugging Face"
if command -v hf > /dev/null; then HF=hf; else HF="uvx --from huggingface_hub hf"; fi
if ! $HF auth whoami > /dev/null 2>&1; then
    echo "Pas encore connecté. Il faut un token :"
    echo "  huggingface.co -> Settings -> Access Tokens -> Create new token -> type Write, puis le coller ici."
    $HF auth login
fi
$HF auth whoami

echo
echo "=== 2/4 Images déjà sur le Space"
# Le test n'est pas rangé dans le même ordre sur toutes les machines : on répond sur les images du Space.
rm -rf demo/space
$HF download $SPACE --repo-type space --local-dir demo/space --include gallery.json --include "images/*" > /dev/null
if [ -f demo/space/gallery.json ]; then
    IMAGES="--images demo/space"
    echo "images du Space téléchargées"
else
    IMAGES=""
    echo "pas encore d'images sur le Space : elles seront faites ici"
fi

echo
echo "=== 3/4 Réponses des modèles (GPU, quelques minutes)"
bash scripts/py.sh demo/export.py $IMAGES
echo
echo "Modèles exportés sur cette machine :"
ls demo/site/predictions/

echo
echo "=== 4/4 Envoi au Space (pull request)"
if [ -n "$IMAGES" ]; then
    $HF upload $SPACE demo/site . --repo-type space --create-pr --include "predictions/*" --include index.html --include stats.json --include README.md \
        --commit-message "Réponses des modèles de $(hostname)"
else
    $HF upload $SPACE demo/site . --repo-type space --create-pr --commit-message "Réponses des modèles de $(hostname)"
fi
echo
echo "Fini. Préviens Mehdi : il valide la pull request sur https://huggingface.co/spaces/$SPACE/discussions"
