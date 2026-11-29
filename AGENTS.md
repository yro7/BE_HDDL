# AGENTS.md

Règles pour les agents (Claude, Codex) et les humains du projet. Version légère, pour garder l'historique sans dépenser de tokens.

## Contexte

Projet de cours : qu'est-ce qui rend I-JEPA robuste à des images corrompues ? Voir SUJET.md, ROADMAP.md, docs/DEFINITIONS.md (vocabulaire et métriques) et docs/DECISIONS.md (décisions et statut).

## Règles

- **Décisions** : toute décision de périmètre, de design ou d'infrastructure prend une ligne dans docs/DECISIONS.md, avec son statut. Un agent qui choisit sans accord le marque « proposé ».
- **Avant une expérience** : écrire dans `docs/prereg/<id>.md`, en 10 lignes, la question, la configuration, la métrique et la règle de verdict. Pas de chiffre lu avant.
- **Les humains décident** des seuils de verdict et du périmètre. Un agent ne change pas un seuil après avoir vu un résultat.
- **Même base de comparaison** : même données, même backbone, mêmes hyperparamètres, mêmes seeds, même test. Au moins 3 seeds.
- **Résultats** : chaque run écrit un JSON (configuration, hash du commit, métriques, temps par epoch et total). Un résultat se corrige par une nouvelle note, pas en réécrivant l'ancienne.
- **Code** : ne coder que ce qui est décidé. Pas de commentaires inutiles dans les configs.
- **Pas d'identifiants** dans les fichiers, pas de gros fichiers dans git (checkpoints, données).

## Machines

- Aucun test ni entraînement sur le poste local. Tout se lance sur gpu2.
- gpu2 : 4 H100 partagés, compte `sysadmin` commun. Avant de lancer : `nvidia-smi`, puis réserver ses GPU avec `CUDA_VISIBLE_DEVICES`. Ne jamais tuer un processus qu'on n'a pas lancé.
- `/` de gpu2 est presque plein : tout ce qui est lourd va sur le stockage partagé (voir `scripts/env.sh` et `scripts/env.local.sh`).
- Lancer avec `bash scripts/py.sh ...`.

## Rôles

- **Orchestrateur** (la session principale) : fait le plan, écrit docs/DECISIONS.md et les prereg.
- **Worker** (Claude ou Codex) : code et runs. Il écrit sur sa branche, pas dans les documents de décision.
- **Reviewer** (`.claude/agents/reviewer.md`, Opus, lecture seule) : à lancer aux moments clés seulement, pas après chaque modification : après le code de données ou d'évaluation, avant de lancer un balayage, avant d'écrire un chiffre dans le résumé. Il signale les incohérences et les choix non validés.
- **Suivi des runs** : les agents lancent puis s'arrêtent ; un script d'état en lecture seule dit si un run tourne, est mort ou bloqué. Ne pas laisser de processus tourner après la fin.

## Commits

Message court, signature `Signed-off-by` seulement. Pas de trailer d'agent. Seule la branche `main` est évaluée (rendu le 7 décembre 2026 à 12h : dépôt et Executive_Summary.pdf).
