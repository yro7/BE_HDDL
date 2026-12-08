# Impact de la rétention corrigée du hasard

Brute = précision corrompue ÷ précision propre (main). Corrigée = (précision corrompue − 10 %) ÷ (précision propre − 10 %). Généré par `python rapport/retention_impact.py`.

## Deck : 61 chiffres ou affirmations à changer

Les vérifications fausses de `oral/oral.ipynb` exécuté sur cette branche avec `ORAL_LAX=1` : la slide (ou ses notes) dit le chiffre de main, la rétention corrigée donne l'autre.

| slide | quoi | sur le deck | corrigée |
|---|---|---|---|
| 3 | (notes) LeJEPA : rétention au contraste, sévérité 5 | 86 | 84,0 |
| 11 | (notes) bruit gaussien, rétention moyenne des sévérités 1 à 5 : I-JEPA | 73 | 68,9 |
| 11 | (notes) bruit gaussien : MAE | 48 | 38,7 |
| 11 | (notes) bruit impulsionnel : I-JEPA | 71 | 66,2 |
| 11 | (notes) bruit impulsionnel : MAE | 47 | 36,8 |
| 13 | « +8 et +11 points en moyenne » : recette MAE, bruit gaussien | +8 | 9,8 |
| 13 | « +8 et +11 points en moyenne » : recette I-JEPA, bruit gaussien | +11 | 13,3 |
| 13 | pied : « impulsionnel : +6 et +11 » : recette MAE | +6 | 7,6 |
| 13 | pied : « impulsionnel : +6 et +11 » : recette I-JEPA | +11 | 13,4 |
| 13 | (notes) bruit gaussien : MAE | 48 | 38,7 |
| 13 | (notes) bruit gaussien : MAE à cible latente | 56 | 48,4 |
| 13 | (notes) bruit gaussien : I-JEPA à cible pixels | 62 | 55,6 |
| 13 | (notes) bruit gaussien : I-JEPA | 73 | 68,9 |
| 17 | (notes) LeJEPA, contraste sévérité 5 : rétention | 86 | 84,0 |
| 17 | (notes) « 21 à 22 % pour les deux autres » : la plus basse | 21 | 7,5 |
| 17 | (notes) « 21 à 22 % pour les deux autres » : la plus haute | 22 | 8,2 |
| 17 | (notes) brouillard sévérité 5 : rétention de LeJEPA | 52 | 46,2 |
| 17 | (notes) brouillard sévérité 5 : rétention de MAE | 34 | 21,9 |
| 17 | (notes) brouillard sévérité 5 : rétention d'I-JEPA | 34 | 23,3 |
| 18 | « la rétention bouge de 8 points au plus » : l'écart max entre les trois λ | 8 | 9,8 |
| 18 | « écart entre seeds : jusqu'à 7 » : l'écart max entre les 2 seeds d'un même λ, par sévérité, sur les 3 panneaux | 7 | 8,1 |
| 18 | (notes) « au contraste, les trois λ gardent 94 à 95 % » : le plus bas | 94 | 93,3 |
| 18 | (notes) brouillard, λ = 0,005 | 81,5 | 79,1 |
| 18 | (notes) brouillard, λ = 0,08 | 76,2 | 73,0 |
| 19 | barre contraste : LeJEPA | 95,4 % | 94,8 |
| 19 | barre contraste : LeJEPA sans ColorJitter | 41,0 % | 33,0 |
| 19 | barre contraste : I-JEPA | 37,6 % | 27,3 |
| 19 | barre brouillard : LeJEPA | 78,8 % | 76,1 |
| 19 | barre brouillard : LeJEPA sans ColorJitter | 48,3 % | 41,3 |
| 19 | barre brouillard : I-JEPA | 45,4 % | 36,4 |
| 19 | pied : « luminosité : 99 → 79 % » : LeJEPA | 99 | 98,5 |
| 19 | pied : « luminosité : 99 → 79 % » : sans ColorJitter | 79 | 76,3 |
| 19 | pied et notes : givre, LeJEPA | 77 | 74,5 |
| 19 | pied et notes : givre, sans ColorJitter | 48 | 41,2 |
| 19 | (notes) contraste : LeJEPA sans ColorJitter | 41 | 33,0 |
| 19 | (notes) contraste : I-JEPA | 38 | 27,3 |
| 19 | (notes) brouillard : LeJEPA | 79 | 76,1 |
| 19 | (notes) brouillard : LeJEPA sans ColorJitter | 48 | 41,3 |
| 19 | (notes) brouillard : I-JEPA | 45 | 36,4 |
| 19 | pied : « 2 seeds (écart ≤ 5 points) » : sur les 3 modèles et les 4 corruptions, les 2 seeds s'écartent de 5 points au plus | affirmation | fausse (le plus grand : 5.2 points (LeJEPA sans ColorJitter, brouillard)) |
| 19 | « LeJEPA retombe au niveau d'I-JEPA » : au contraste et au brouillard, sans ColorJitter à moins de 5 points d'I-JEPA, et plus de 25 points sous LeJEPA | affirmation | fausse (contraste : 94.8 → 33.0 (I-JEPA 27.3), brouillard : 76.1 → 41.3 (I-JEPA 36.4)) |
| 20 | (notes) « contre +0,27 en brut » : ρ moyen, cos brut | +0,27 | 0,3 |
| 24 | (notes) recette MAE, cible pixels : rétention au bruit gaussien, moyenne des sévérités 1 à 5 | 48 | 38,7 |
| 24 | (notes) recette MAE, cible latente | 56 | 48,4 |
| 24 | (notes) recette I-JEPA, cible pixels | 62 | 55,6 |
| 24 | (notes) recette I-JEPA, cible latente | 73 | 68,9 |
| 24 | (notes) bruit gaussien, sévérité 5 : rétention du MAE cible latente | 24 | 10,7 |
| 24 | (notes) bruit gaussien, sévérité 5 : rétention du MAE | 27 | 13,5 |
| 25 | (notes) MAE ViT-H : rétention au bruit gaussien, moyenne des sévérités 1 à 5 | 49 | 43,4 |
| 25 | (notes) I-JEPA ViT-H : idem | 69 | 65,7 |
| 35 | barre train propre : LeJEPA | 95,4 % | 94,8 |
| 35 | barre train propre : LeJEPA sans ColorJitter | 41,0 % | 33,0 |
| 35 | barre contraste figé : LeJEPA | 95,6 % | 95,0 |
| 35 | barre contraste figé : LeJEPA sans ColorJitter | 32,9 % | 21,4 |
| 35 | pied : « contraste sév. 5 : 86 → 89 % avec jitter, 16 → 19 % sans » : LeJEPA, train propre | 86 | 84,0 |
| 35 | pied : « contraste sév. 5 : 86 → 89 % avec jitter, 16 → 19 % sans » : LeJEPA sans ColorJitter, train propre | 16 | 4,8 |
| 35 | pied : « contraste sév. 5 : 86 → 89 % avec jitter, 16 → 19 % sans » : LeJEPA, contraste figé | 89 | 87,2 |
| 35 | pied : « contraste sév. 5 : 86 → 89 % avec jitter, 16 → 19 % sans » : LeJEPA sans ColorJitter, contraste figé | 19 | 5,0 |
| 35 | texte et notes : « la rétention baisse (41 → 33 %) » : sans ColorJitter, train propre | 41 | 33,0 |
| 35 | texte et notes : idem, contraste figé | 33 | 21,4 |
| 35 | (notes) idem, contraste figé | 96 | 95,0 |

## Rapport et README

La colonne brute redonne le chiffre écrit sur main : elle montre de quel calcul vient chaque chiffre.

| où | quoi | écrit sur main | brute | corrigée | écart |
|---|---|---|---|---|---|
| rapport l.106 | LeJEPA, bruit gaussien sév. 5, train propre | 37 | 36,8 | 28,7 | -8,2 |
| rapport l.106 | LeJEPA, bruit gaussien sév. 5, train bruité | 96 | 95,6 | 95,0 | -0,6 |
| rapport l.121 | bruits : part de la cible, recette MAE (MAE latent − MAE) | 7 | 6,6 | 8,3 | +1,7 |
| rapport l.121 | bruits : part de la cible, recette I-JEPA (I-JEPA − I-JEPA pixels) | 11 | 10,8 | 13,1 | +2,3 |
| rapport l.121 | bruits : écart total I-JEPA − MAE | 24 | 24,4 | 29,4 | +5,0 |
| README color_jitter l.5 (rapport l.127 : contraste) | LeJEPA, contrast | 95 | 95,4 | 94,8 | -0,6 |
| README color_jitter l.5 (rapport l.127 : contraste) | LeJEPA, fog | 79 | 78,8 | 76,1 | -2,7 |
| README color_jitter l.5 (rapport l.127 : contraste) | LeJEPA, brightness | 99 | 98,6 | 98,5 | -0,2 |
| README color_jitter l.5 (rapport l.127 : contraste) | LeJEPA, frost | 77 | 77,5 | 74,5 | -2,9 |
| README color_jitter l.5 (rapport l.127 : contraste) | LeJEPA sans jitter, contrast | 41 | 41,0 | 33,0 | -8,0 |
| README color_jitter l.5 (rapport l.127 : contraste) | LeJEPA sans jitter, fog | 48 | 48,3 | 41,3 | -7,0 |
| README color_jitter l.5 (rapport l.127 : contraste) | LeJEPA sans jitter, brightness | 79 | 79,1 | 76,3 | -2,8 |
| README color_jitter l.5 (rapport l.127 : contraste) | LeJEPA sans jitter, frost | 48 | 48,2 | 41,2 | -7,0 |
| README color_jitter l.5 (rapport l.127 : contraste) | I-JEPA, contrast | 38 | 37,6 | 27,3 | -10,3 |
| README color_jitter l.5 (rapport l.127 : contraste) | I-JEPA, fog | 45 | 45,4 | 36,4 | -9,0 |
| README color_jitter l.33 | bruits : points perdus sans jitter | 8 | 7,7 | 9,0 | +1,3 |
| rapport l.133-134, README sigreg l.31 | contraste, le plus bas des 3 λ | 94 | 94,0 | 93,3 | -0,8 |
| rapport l.133-134, README sigreg l.31 | contraste, le plus haut des 3 λ | 95 | 95,4 | 94,8 | -0,6 |
| rapport l.133-134, README sigreg l.31 | brouillard, λ = 0,005 | 81,5 | 81,5 | 79,1 | -2,4 |
| rapport l.133-134, README sigreg l.31 | brouillard, λ = 0,08 | 76,2 | 76,2 | 73,0 | -3,2 |
| rapport l.133-134, README sigreg l.31 | bruits, λ = 0,005 | 72,2 | 72,2 | 68,6 | -3,6 |
| rapport l.133-134, README sigreg l.31 | bruits, λ = 0,08 | 66,2 | 66,2 | 61,7 | -4,5 |
| rapport l.133-134, README sigreg l.31 | « by 5 to 6 points » : baisse au brouillard | 5 | 5,3 | 6,1 | +0,8 |
| rapport l.133-134, README sigreg l.31 | « by 5 to 6 points » : baisse aux bruits | 6 | 6,0 | 6,9 | +1,0 |
| rapport l.133-134, README sigreg l.31 | « 30.5 for the colour jitter on fog » | 30,5 | 30,5 | 34,8 | +4,3 |
| figure levers.pdf (rapport) | panneau 3 : LeJEPA sans jitter, contraste sév. 5 | 16 | 16,2 | 4,8 | -11,4 |
| figure levers.pdf (rapport) | panneau 3 : LeJEPA, contraste sév. 5 | 86 | 85,8 | 84,0 | -1,8 |
| README color_jitter l.31 | points perdus sans jitter, contrast | 54 | 54,4 | 61,8 | +7,4 |
| README color_jitter l.31 | points perdus sans jitter, fog | 30 | 30,5 | 34,8 | +4,3 |
| README color_jitter l.31 | points perdus sans jitter, frost | 29 | 29,2 | 33,4 | +4,1 |
| README color_jitter l.31 | points perdus sans jitter, brightness | 20 | 19,5 | 22,2 | +2,7 |
| README color_jitter l.32 | sév. 5, contrast : LeJEPA sans jitter |  | 16,2 | 4,8 | -11,4 |
| README color_jitter l.32 | sév. 5, contrast : I-JEPA |  | 20,6 | 7,5 | -13,1 |
| README color_jitter l.32 | sév. 5, fog : LeJEPA sans jitter |  | 28,8 | 19,1 | -9,7 |
| README color_jitter l.32 | sév. 5, fog : I-JEPA |  | 34,1 | 23,3 | -10,9 |
| README sigreg l.5 | LeJEPA, contraste sév. 5 | 86 | 85,8 | 84,0 | -1,8 |
| README sigreg l.5 | MAE, contraste sév. 5 | 22 | 22,4 | 8,2 | -14,2 |
| README sigreg l.5 | I-JEPA, contraste sév. 5 | 21 | 20,6 | 7,5 | -13,1 |
| README sigreg, tableau | λ = 0,005, train propre, contraste |  | 94,0 | 93,3 | -0,8 |
| README sigreg, tableau | λ = 0,005, train propre, brouillard |  | 81,5 | 79,1 | -2,4 |
| README sigreg, tableau | λ = 0,005, train propre, 3 bruits |  | 72,2 | 68,6 | -3,6 |
| README sigreg, tableau | λ = 0,005, train propre, 15 corruptions |  | 79,2 | 76,5 | -2,7 |
| README sigreg, tableau | λ = 0,005, train bruit gaussien, contraste |  | 83,6 | 81,2 | -2,3 |
| README sigreg, tableau | λ = 0,005, train bruit gaussien, brouillard |  | 77,0 | 73,7 | -3,3 |
| README sigreg, tableau | λ = 0,005, train bruit gaussien, 3 bruits |  | 99,0 | 98,8 | -0,1 |
| README sigreg, tableau | λ = 0,005, train bruit gaussien, 15 corruptions |  | 90,2 | 88,8 | -1,4 |
| README sigreg, tableau | λ = 0,02, train propre, contraste |  | 95,4 | 94,8 | -0,6 |
| README sigreg, tableau | λ = 0,02, train propre, brouillard |  | 78,8 | 76,1 | -2,7 |
| README sigreg, tableau | λ = 0,02, train propre, 3 bruits |  | 69,0 | 65,0 | -4,0 |
| README sigreg, tableau | λ = 0,02, train propre, 15 corruptions |  | 78,2 | 75,4 | -2,8 |
| README sigreg, tableau | λ = 0,02, train bruit gaussien, contraste |  | 87,4 | 85,6 | -1,8 |
| README sigreg, tableau | λ = 0,02, train bruit gaussien, brouillard |  | 70,7 | 66,5 | -4,2 |
| README sigreg, tableau | λ = 0,02, train bruit gaussien, 3 bruits |  | 98,7 | 98,5 | -0,2 |
| README sigreg, tableau | λ = 0,02, train bruit gaussien, 15 corruptions |  | 90,2 | 88,7 | -1,4 |
| README sigreg, tableau | λ = 0,08, train propre, contraste |  | 94,7 | 94,0 | -0,7 |
| README sigreg, tableau | λ = 0,08, train propre, brouillard |  | 76,2 | 73,0 | -3,2 |
| README sigreg, tableau | λ = 0,08, train propre, 3 bruits |  | 66,2 | 61,7 | -4,5 |
| README sigreg, tableau | λ = 0,08, train propre, 15 corruptions |  | 77,7 | 74,7 | -3,0 |
| README sigreg, tableau | λ = 0,08, train bruit gaussien, contraste |  | 84,7 | 82,4 | -2,3 |
| README sigreg, tableau | λ = 0,08, train bruit gaussien, brouillard |  | 66,3 | 61,2 | -5,1 |
| README sigreg, tableau | λ = 0,08, train bruit gaussien, 3 bruits |  | 97,2 | 96,8 | -0,4 |
| README sigreg, tableau | λ = 0,08, train bruit gaussien, 15 corruptions |  | 88,1 | 86,3 | -1,8 |
| README sigreg l.31 | brouillard, baisse 0,005 → 0,08, seed 0 | 4,0 | 4,0 | 4,6 | +0,6 |
| README sigreg l.31 | bruits, baisse 0,005 → 0,08, seed 0 | 3,6 | 3,6 | 4,2 | +0,6 |
| README sigreg l.31 | brouillard, baisse 0,005 → 0,08, seed 1 | 6,7 | 6,7 | 7,7 | +1,0 |
| README sigreg l.31 | bruits, baisse 0,005 → 0,08, seed 1 | 8,4 | 8,4 | 9,7 | +1,3 |
| README sigreg l.31 | 15 corruptions, λ = 0,005 | 79,2 | 79,2 | 76,5 | -2,7 |
| README sigreg l.31 | 15 corruptions, λ = 0,08 | 77,7 | 77,7 | 74,7 | -3,0 |
| README sigreg l.31 | sévérité par sévérité : écart max entre les λ | 8,4 | 8,4 | 9,7 | +1,4 |
| README noise_impact, tableau (bruit gaussien sév. 5, en fraction) | lejepa | 0,37 | 0,37 | 0,29 | -0,1 |
| README noise_impact, tableau (bruit gaussien sév. 5, en fraction) | ijepa | 0,40 | 0,40 | 0,30 | -0,1 |
| README noise_impact, tableau (bruit gaussien sév. 5, en fraction) | mae | 0,27 | 0,27 | 0,14 | -0,1 |
| README noise_impact, tableau (bruit gaussien sév. 5, en fraction) | ijepa_pixels | 0,38 | 0,38 | 0,27 | -0,1 |
| README noise_impact, tableau (bruit gaussien sév. 5, en fraction) | mae_latent | 0,24 | 0,24 | 0,11 | -0,1 |
| README noise_impact l.35 | LeJEPA train bruité, bruit gaussien sév. 5 (fraction) | 0,96 | 0,96 | 0,95 | -0,0 |
| README train_and_evaluate, tableau | mae, 15 corruptions |  | 61,1 | 53,9 | -7,1 |
| README train_and_evaluate, tableau | mae, bruits |  | 47,9 | 38,3 | -9,6 |
| README train_and_evaluate, tableau | mae, flous |  | 58,6 | 51,0 | -7,6 |
| README train_and_evaluate, tableau | mae, météo |  | 63,5 | 56,8 | -6,7 |
| README train_and_evaluate, tableau | mae_latent, 15 corruptions |  | 63,4 | 57,1 | -6,3 |
| README train_and_evaluate, tableau | mae_latent, bruits |  | 54,5 | 46,6 | -7,8 |
| README train_and_evaluate, tableau | mae_latent, flous |  | 66,6 | 60,9 | -5,7 |
| README train_and_evaluate, tableau | mae_latent, météo |  | 54,5 | 46,7 | -7,8 |
| README train_and_evaluate, tableau | ijepa_pixels, 15 corruptions |  | 73,2 | 68,5 | -4,8 |
| README train_and_evaluate, tableau | ijepa_pixels, bruits |  | 61,5 | 54,7 | -6,9 |
| README train_and_evaluate, tableau | ijepa_pixels, flous |  | 81,1 | 77,7 | -3,4 |
| README train_and_evaluate, tableau | ijepa_pixels, météo |  | 67,6 | 61,8 | -5,8 |
| README train_and_evaluate, tableau | ijepa, 15 corruptions |  | 73,4 | 69,0 | -4,4 |
| README train_and_evaluate, tableau | ijepa, bruits |  | 72,3 | 67,7 | -4,6 |
| README train_and_evaluate, tableau | ijepa, flous |  | 79,5 | 76,1 | -3,4 |
| README train_and_evaluate, tableau | ijepa, météo |  | 60,8 | 54,3 | -6,5 |
| README train_and_evaluate l.74 | flous : I-JEPA pixels − MAE | +22 | 22,5 | 26,7 | +4,2 |
| README vith, tableau (1 seed) | mae ViT-H, 15 corruptions |  | 64,0 | 59,7 | -4,3 |
| README vith, tableau (1 seed) | mae ViT-H, bruits |  | 49,2 | 43,2 | -6,0 |
| README vith, tableau (1 seed) | mae ViT-H, flous |  | 56,4 | 51,3 | -5,2 |
| README vith, tableau (1 seed) | mae ViT-H, météo |  | 80,6 | 78,3 | -2,3 |
| README vith, tableau (1 seed) | mae ViT-H, numérique |  | 66,0 | 62,0 | -4,0 |
| README vith, tableau (1 seed) | ijepa ViT-H, 15 corruptions |  | 83,0 | 81,1 | -1,9 |
| README vith, tableau (1 seed) | ijepa ViT-H, bruits |  | 68,5 | 65,0 | -3,6 |
| README vith, tableau (1 seed) | ijepa ViT-H, flous |  | 79,4 | 77,1 | -2,3 |
| README vith, tableau (1 seed) | ijepa ViT-H, météo |  | 92,9 | 92,1 | -0,8 |
| README vith, tableau (1 seed) | ijepa ViT-H, numérique |  | 87,5 | 86,1 | -1,4 |
| README vith l.33 | ViT-H, I-JEPA − MAE, météo (le plus petit des 4) | +7 | 7,1 | 7,9 | +0,9 |
| README vith l.33 | ViT-H, I-JEPA − MAE, météo (le plus grand des 4) | +18 | 18,0 | 20,3 | +2,2 |
| README exp_5, tableau et l.47-50 | jitter, train propre, contraste |  | 95,4 | 94,8 | -0,6 |
| README exp_5, tableau et l.47-50 | jitter, train propre, contraste sév. 5 |  | 85,8 | 84,0 | -1,8 |
| README exp_5, tableau et l.47-50 | jitter, train propre, brouillard |  | 78,8 | 76,1 | -2,7 |
| README exp_5, tableau et l.47-50 | jitter, contraste figé, contraste |  | 95,6 | 95,0 | -0,6 |
| README exp_5, tableau et l.47-50 | jitter, contraste figé, contraste sév. 5 |  | 88,7 | 87,2 | -1,5 |
| README exp_5, tableau et l.47-50 | jitter, contraste figé, brouillard |  | 79,9 | 77,2 | -2,7 |
| README exp_5, tableau et l.47-50 | sans jitter, train propre, contraste |  | 41,0 | 33,0 | -8,0 |
| README exp_5, tableau et l.47-50 | sans jitter, train propre, contraste sév. 5 |  | 16,2 | 4,8 | -11,4 |
| README exp_5, tableau et l.47-50 | sans jitter, train propre, brouillard |  | 48,3 | 41,3 | -7,0 |
| README exp_5, tableau et l.47-50 | sans jitter, contraste figé, contraste |  | 32,9 | 21,4 | -11,6 |
| README exp_5, tableau et l.47-50 | sans jitter, contraste figé, contraste sév. 5 |  | 19,0 | 5,1 | -14,0 |
| README exp_5, tableau et l.47-50 | sans jitter, contraste figé, brouillard |  | 35,8 | 24,7 | -11,1 |

## Ordres entre modèles qui s'inversent

5 modèles entraînés propres, 19 corruptions, sévérités 1 à 5 et leur moyenne : 12 paires inversées sur 1140.

| corruption | sév. | A | B | brute A / B | corrigée A / B |
|---|---|---|---|---|---|
| gaussian_noise | 5 | lejepa | ijepa_pixels | 36,8 / 37,8 | 28,7 / 26,8 |
| impulse_noise | 4 | mae | mae_latent | 33,4 / 32,8 | 21,3 / 21,3 |
| snow | 3 | lejepa | ijepa | 69,7 / 69,9 | 65,7 / 64,9 |
| snow | 1-5 | lejepa | ijepa_pixels | 70,7 / 71,4 | 66,9 / 66,3 |
| contrast | 2 | ijepa | mae | 48,0 / 48,0 | 39,4 / 38,4 |
| contrast | 4 | ijepa | ijepa_pixels | 21,8 / 22,4 | 8,9 / 8,5 |
| contrast | 5 | ijepa | ijepa_pixels | 20,6 / 20,8 | 7,5 / 6,7 |
| contrast | 1-5 | ijepa | mae | 37,6 / 38,3 | 27,3 / 27,0 |
| jpeg_compression | 3 | ijepa_pixels | mae_latent | 98,3 / 98,3 | 98,0 / 98,0 |
| speckle_noise | 1 | lejepa | mae_latent | 93,9 / 94,0 | 93,1 / 92,9 |
| gaussian_blur | 1-5 | lejepa | ijepa | 75,0 / 75,2 | 71,7 / 71,1 |
| spatter | 2 | lejepa | mae | 89,8 / 90,2 | 88,5 / 88,4 |
