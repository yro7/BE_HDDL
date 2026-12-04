#!/bin/bash
# Pilote, étape a : temps d'un pas d'entraînement LeJEPA (bs 256, 4 vues, bf16, torch.compile)
# pour chaque combinaison dataset x backbone. Résultats : results/exp_0_pilote/bench.jsonl
# Usage : bash experiments/exp_0_pilote/bench.sh imagenette|tinyimagenet|cifar10
cd "$(dirname "$0")/../.."
run() { bash scripts/py.sh src/train.py --bench 30 "$@" 2>&1 | grep '"step_s"' || echo "ÉCHEC $*"; }
case $1 in
  imagenette)
    for p in 16 8; do for s in tiny small base; do run --dataset imagenette --res 128 --arch vit_$s --patch $p; done; done
    for a in resnet18 resnet50; do run --dataset imagenette --res 128 --arch $a; done ;;
  imagenette_ckpt)  # ViT patch 8 en 128 px ne tient pas en mémoire sans gradient checkpointing
    for s in tiny small base; do run --dataset imagenette --res 128 --arch vit_$s --patch 8 --grad_ckpt; done
    run --dataset imagenette --res 128 --arch vit_small --patch 16 --grad_ckpt ;;
  tinyimagenet)
    for p in 8 4; do for s in tiny small base; do run --dataset tinyimagenet --res 64 --arch vit_$s --patch $p; done; done
    for a in resnet18 resnet50; do run --dataset tinyimagenet --res 64 --arch $a; done ;;
  cifar10)
    for s in tiny small base; do run --dataset cifar10 --res 32 --arch vit_$s --patch 4; done
    for a in resnet18 resnet50; do run --dataset cifar10 --res 32 --arch $a; done ;;
esac
