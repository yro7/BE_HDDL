Corruptions à l'entraînement

Question :

Abîmer une partie des images d'entraînement abîme-t-il le backbone LeJEPA ?
Cadre commun : on modifie une fraction p des images du train (non labellisé), jamais la recette d'entraînement. Le backbone est évalué sur le test propre, avec une sonde entraînée sur le train propre.


Expériences :

- exp_1_noise_effect : 4 corruptions de Hendrycks (gaussian_noise, impulse_noise, fog, contrast) figées dans le train, sévérités 1, 3, 5, p ∈ {0.25, 0.5, 1}, 2 seeds.
  La dégradation croît avec p et la sévérité, mais presque tout se joue à p = 1 : à p = 0.25, rien ne dépasse 1,6 pt (dans le bruit entre seeds). Seul contrast 5 à p = 1 empêche l'apprentissage.
  test_corrompu.ipynb évalue aussi ces modèles sur le test corrompu, ce qui fait le pont avec test_corruption.
- exp_2_backdoor (travail préliminaire) : backdoors à petit p, l'attaque connue pour marcher à petit p sur le SSL contrastif.
  Un déclencheur furtif ne passe pas. Un déclencheur flagrant passe à 21 % avec la recette par défaut, jusqu'à 59 % quand on baisse λ et 94 % avec VICReg à la place de SIGReg. Le poids du régulariseur est le seul levier qui a fait bouger l'attaque.
  Mais l'échec du déclencheur furtif vient du redimensionnement 160 → 128 px, qui efface ses hautes fréquences : ce n'est pas une preuve de robustesse.
- exp_3_ctrl (en cours) : CTRL dans son cadre d'origine (CIFAR-10 en 32 px, code des auteurs, 1 % d'empoisonnement). On reproduit d'abord le résultat du papier sur SimCLR (ASR 85 %), puis on lance la même attaque sur LeJEPA (même code, seule la perte change) et sur I-JEPA (code de Mehdi).


Bilan :

LeJEPA encaisse bien des images d'entraînement abîmées. Sur cet axe, la baseline perd trop peu pour qu'on puisse y comparer des variantes de la recette.
La suite du projet passe donc par test_corruption, où la baseline a de la marge, en gardant ces deux pistes : l'invariance apprise à partir des données (exp 1) et le régulariseur (exp 2).
