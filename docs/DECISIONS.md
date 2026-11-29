# Décisions

Journal court. Ajouter une ligne par décision, ne pas réécrire l'historique : un changement d'avis est une nouvelle ligne qui remplace l'ancienne.
Statut : **décidé** (par l'équipe), **proposé** (par un agent, à valider), **ouvert**.

| # | Décision | Statut | Date | Raison / remarque |
|---|---|---|---|---|
| D1 | Le modèle étudié est I-JEPA (code officiel de Meta), pas LeJEPA | décidé (Mehdi) | 2026-11-29 | À faire confirmer par les profs : SUJET.md disait LeJEPA. Le dépôt officiel est sous CC BY-NC 4.0, à noter en l'important. |
| D2 | Entraînements sur gpu2, avec PyTorch Lightning, logs de temps par epoch et total, courbes | décidé (Mehdi) | 2026-11-29 | L'EMA, le momentum, le LR et le weight decay d'I-JEPA changent à chaque pas : à reproduire fidèlement, à tester contre le code officiel. |
| D3 | Branche `ijepa` | décidé (Mehdi) | 2026-11-29 | Seule `main` est évaluée. |
| D4 | Stratégie : I-JEPA propre contre I-JEPA bruité gaussien d'abord ; si pas robuste, étudier hyperparamètres et littérature | décidé (Mehdi) | 2026-11-29 | Voir experiments/exp_1_gaussian_noise/README.md. |
| D5 | Stockage gpu2 : `/mnt/shared/emboulaalam/i-jepa/`, via `scripts/env.local.sh` (non versionné) | proposé | 2026-11-29 | `/` de gpu2 est à 97 %. Le chemin n'est plus écrit dans le dépôt. |
| D6 | Dépendance `lightning>=2.4` ; `uv.lock` régénéré avec uv 0.13.10 (révision 5, ton uv local est 0.11.7) | proposé | 2026-11-29 | Si un collègue a une erreur de lock, c'est probablement ça. |
| D7 | Dataset principal : CIFAR-10 | proposé | 2026-11-29 | Rapide, CIFAR-10-C existe. Mais I-JEPA est réglé pour 224 px (grille 16x16 avec patch 14) : à 32 px il faut un patch de 2 ou 4, ou agrandir les images, et refaire les échelles de masques. Alternatives : Tiny-ImageNet (64 px), STL-10 (96 px). |
| D8 | Sigma du bruit gaussien : ceux de CIFAR-10-C (0.04 à 0.10) | proposé | 2026-11-29 | Permet de comparer avec CIFAR-10-C. Vérifié dans make_cifar_c.py. |
| D9 | mCE et Relative mCE normalisés par notre I-JEPA propre (pas AlexNet) | proposé | 2026-11-29 | Écart assumé avec le papier. |
| D10 | Corruptions vues (bruit gaussien) et non vues (autres) rapportées séparément | proposé | 2026-11-29 | Le papier décourage l'entraînement sur ses corruptions. |
| D11 | Évaluation : encodeur gelé, kNN et sonde linéaire, pas de décodeur de pixels | proposé | 2026-11-29 | Voir DEFINITIONS.md section 3. |
| D12 | Facteur secondaire de « what makes » | ouvert | | Candidats : masquage (taille des blocs), taille du modèle, durée. |
| D13 | `src/lejepa_kit` renommé en `ijepa_kit` ; la loss LeJEPA et SIGReg sont remplacées par le code I-JEPA officiel (vendor/) | proposé | 2026-11-29 | Fait sur la branche `ijepa`, non commité. |
| D14 | `PROTOCOLE.md` est dans `.gitignore` et cité par d'anciens documents ; DEFINITIONS.md en tient lieu | ouvert | | À valider. |
| D15 | Pas de clone git sur gpu2 : le dépôt y est copié par rsync (sans `.git`) | proposé | 2026-11-29 | Chaque run doit alors enregistrer le hash du commit local. |
| D16 | Hyperparamètres de la baseline : valeurs officielles d'ImageNet, adaptées à CIFAR-10 (patch 2, ViT-small, prédicteur 6 couches, batch 512), non réglées | proposé | 2026-11-29 | Détail et sources dans docs/HYPERPARAMETRES.md. Le papier I-JEPA ne donne rien pour CIFAR-10. |
| D17 | Baseline jugée par le kNN sur un hold-out du train (jamais le test), le RankMe, et le plancher d'un encodeur non entraîné | proposé | 2026-11-29 | Aucune référence de la littérature n'est utilisée. |
| D18 | Bruit statique : jeux d'entraînement corrompus générés une fois par prétraitement (.npy), lus ensuite comme n'importe quel dataset | proposé | 2026-11-29 | Reproductible, identique à la méthode de CIFAR-10-C. Le bruit à la volée (contrôle) sera dans l'augmentation du DataLoader. |
| D19 | Ordre des runs : baseline seed 0, contrôle à 20-30 epochs, puis seeds 1-2 et runs bruités en parallèle (un GPU par run) | proposé | 2026-11-29 | Les runs bruités doivent partager exactement les hyperparamètres de la baseline. |
| D20 | Bruits : étape 1 gaussien sévérité 5 (sigma 0.10), 3 seeds ; étape 2 une corruption par famille, 1 seed, puis 3 seeds sur les plus intéressantes | proposé | 2026-11-29 | Toutes les autres corruptions de CIFAR-10-C restent non vues. |
| D21 | Patch 2 (grille 16x16) au lieu de 4 : avec patch 4, `min_keep=10` officiel fait boucler le collateur de masques sur une grille 8x8, et `min_keep=4` laisse 6 à 13 tokens de contexte | proposé | 2026-11-29 | Mesuré : 35 s par epoch, 37 Go de mémoire GPU. |
| D22 | Compteur de masques initialisé avec la seed (seed * 1 000 000) | proposé | 2026-11-29 | Le code officiel donne la même séquence de tailles de blocs à toutes les seeds, ce qui sous-estime la variance entre seeds. À la reprise d'un run les masques diffèrent. |
| D23 | Réglage du learning rate sur le hold-out du train (kNN), jamais sur le test | proposé | 2026-11-29 | Le run avec lr 1e-3 non mis à l'échelle montre un kNN sous le plancher à l'epoch 10. |
