Branche archive

Cette branche garde tout ce qui a été retiré de main le 4 décembre 2026, quand le projet a été recentré sur la question
« Prédire les pixels ou les embeddings ? De MAE à LeJEPA, ce qui rend l'auto-supervisé robuste aux images corrompues ».
Elle part de main tel qu'il était avant le ménage (e002b31), plus le code du pilote qui n'avait jamais été commité.

Ce qu'on y trouve, et qui n'est plus sur main :

- `experiments/exp_0_pilote/` : choix du dataset, du modèle et des recettes (README), et ses scripts (débit, FLOPs, plancher, vérification contre l'exemple officiel de LeJEPA dans `officiel/`)
- `results/exp_0_pilote/` : les sorties du pilote (runs CIFAR-10, mesures de débit)
- `src/*.py` : le code du pilote (`train.py`, `prepare_data.py`...), remplacé par le kit
- `experiments/training_corruption/exp_2_backdoor/` : backdoors sur Imagenette 128 px (déclencheur furtif effacé par le redimensionnement, déclencheur flagrant à 21 %, balayage de λ, VICReg)
- `experiments/training_corruption/exp_3_ctrl/` : CTRL dans son cadre d'origine (CIFAR-10 32 px, code des auteurs). SimCLR reproduit (ASR kNN 75 %), LeJEPA aussi backdooré (83 %), I-JEPA dans `results/runs/`
- `experiments/pilote_ijepa_vs_lejepa/` : I-JEPA contre LeJEPA sur CIFAR-10 / CIFAR-10-C, ViT pour les deux
- `src/lejepa_kit/backdoor.py` et `tests/test_backdoor.py`
- `ROADMAP.md`, `IDEAS.md`, `TODO.md`, `PROJET.md`, `scripts/eval_ckpt.py` : notes et scaffold du début du projet
- les tests qui comparent le kit au code du pilote (`tests/test_pretrain.py`, partie slow)

Les checkpoints ne sont pas dans git : `$HDDL_RUNS/<nom du dossier de l'expérience>/` sur la machine qui a lancé le run.
