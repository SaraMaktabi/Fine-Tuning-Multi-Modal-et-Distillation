# Compte rendu : fine-tuning multimodal et distillation

**Sara Maktabi** · Activité pratique du Pr. Mohamed YOUSSFI

> Les mesures proviennent de l'exécution du notebook sur Google Colab. Elles sont regroupées dans `resultats/bilan.md`.

## 1. Objectif et méthode

L'objectif est d'extraire automatiquement les données d'une facture en image vers un JSON structuré, avec le modèle vision-langage `Qwen2.5-VL-3B-Instruct`. Le modèle est évalué avec un simple prompt, puis après un fine-tuning supervisé (SFT) avec des adaptateurs LoRA.

| Élément | Choix |
|---|---|
| Données | 240 factures d'entraînement, 30 de validation, 30 de test |
| Méthode | LoRA sur `q_proj` et `v_proj`, rang 8, alpha 16, dropout 0,05 |
| Entraînement | 2 époques, batch effectif de 4, learning rate 1e-4, warmup 5 % |
| Sélection du modèle | plus faible validation loss, mesurée tous les 20 pas |
| Matériel et durée | GPU Tesla T4 (Google Colab), précision FP16, sans QLoRA ; 42 min pour 120 pas, validations comprises |
| Taille des adaptateurs | 7,4 Mo |

## 2. Résultats

### Avant et après le fine-tuning (30 factures de test)

| Métrique | Avant | Avant, nom de clé corrigé | Après | Référence du professeur (avant → après) |
|---|---|---|---|---|
| JSON strict | 0 % | 0 % | 100 % | non comparable |
| Schéma conforme | 0 % | 3,33 % | 100 % | non mesuré |
| Champs exacts | 79,65 % | 98,47 % | 99,75 % | 98,47 % → 99,75 % |
| Facture exacte | 10,00 % (3/30) | 63,33 % (19/30) | 93,33 % (28/30) | 63,33 % → 93,33 % |
| Numéro exact | 100 % | 100 % | 100 % | 100 % → 100 % |
| TTC exact | 100 % | 100 % | 100 % | 100 % → 100 % |
| Lignes exactes | 13,33 % | 73,33 % | 93,33 % | 73,33 % → 93,33 % |

La colonne « nom de clé corrigé » est calculée dans la section 11 du notebook, à partir de `resultats/predictions_avant.json`. Sur 25 factures sur 30, le modèle de base écrit `prix_unitaire_HT` au lieu de `prix_unitaire_ht`. Le prix est lu, mais chaque ligne est comptée fausse. La colonne ignore cette différence de casse.

« JSON strict » n'est pas comparable : dans le notebook d'origine, les réponses sans JSON étaient écartées du calcul, donc le score valait toujours 100 %.

Les métriques « Champs exacts » et « Facture exacte » se lisent ensemble. Une facture compte des dizaines de champs : avec 98 % de champs justes, une bonne partie des factures contient encore au moins une erreur, et demande donc une relecture.

![Comparaison](resultats/comparaison.png)

**Interprétation.**

- **Le fine-tuning corrige surtout le format.** Avant, les 30 réponses étaient entourées de balises Markdown, malgré la consigne, et 29 contenaient des dates au format JJ/MM/AAAA. Après, les 30 réponses sont un JSON directement utilisable et conforme au schéma.
- **Le gain brut surestime le progrès en lecture.** Les factures exactes passent de 3 à 28 sur 30, mais de 19 à 28 si l'on corrige le nom de clé. Ce second écart reste significatif : 9 factures corrigées, aucune dégradée (test de McNemar, p = 0,004).
- **Le modèle de base lisait déjà bien.** Le numéro et le total TTC étaient exacts sur toutes les factures avant l'entraînement.
- **Les résultats du professeur sont retrouvés** après entraînement, et aussi avant une fois le nom de clé corrigé. L'écart initial vient probablement du prompt : la mention répétée `lignes(lignes(...))` y a été simplifiée, ce qui a retiré une des deux occurrences de `prix_unitaire_ht`. Cette cause n'a pas été vérifiée par un essai séparé.

Avec 30 factures, l'incertitude reste forte : l'intervalle de confiance à 95 % du score final va de 79 % à 98 %.

### Courbes d'apprentissage

![Historique](resultats/historique.png)

| Pas | 0 | 20 | 40 | 60 | 80 | 100 | 120 |
|---|---|---|---|---|---|---|---|
| Validation loss | 0,0687 | 0,0250 | 0,0089 | 0,0048 | 0,0031 | 0,0027 | 0,0026 |

- **Convergence :** la validation loss chute pendant les 40 premiers pas, puis se stabilise. Le gain n'est plus que de 4 % entre les pas 100 et 120.
- **Meilleur checkpoint :** le dernier, au pas 120.
- **Surapprentissage :** aucun signe visible, car la validation loss ne remonte jamais. La loss d'entraînement devient un peu plus basse pendant la seconde époque (0,0017 contre 0,0026 à la fin), un écart à surveiller si l'on ajoute des époques.
- **Entraînement plus long :** le gain attendu est faible, car la courbe est presque plate. Le learning rate, qui décroît jusqu'à zéro, explique aussi une partie de ce plateau.

### Erreurs d'extraction

| Erreur | Avant | Après |
|---|---|---|
| Clé `prix_unitaire_HT` au lieu de `prix_unitaire_ht` | 109 lignes | 0 |
| Apostrophe droite au lieu de typographique (« Station d’accueil ») | 7 | 0 |
| Noms de sociétés recopiés en majuscules | 6 | 0 |
| Accent erroné (« Cédres » au lieu de « Cèdres ») | 3 | 1 |
| Prix unitaire mal lu | 1 | 2 |

Le prix mal lu avant l'entraînement n'apparaît pas dans `bilan.md`, où il est masqué par l'erreur de clé.

Deux factures restent fausses après l'entraînement :

- **facture_00281 :** prix unitaire de 138,5 au lieu de 1138,5. Cette erreur est nouvelle : le modèle de base lisait ce prix correctement.
- **facture_00142 :** prix unitaire de 489,8 au lieu de 469,8, et « Cédres » au lieu de « Cèdres ». Ces deux erreurs existaient déjà avant.

Les erreurs de prix sont les plus graves, car le JSON paraît correct. Elles sont toutefois détectables : la quantité et le montant de la ligne sont justes, donc quantité × prix ne correspond plus au montant.

### Nouvelles factures

Six factures fictives ont été créées pour tester la généralisation : deux avec la mise en page du dataset, deux avec une autre mise en page (en euros, TVA à 10 % et 5,5 %) et deux imitant un scan de mauvaise qualité (TVA à 14 %).

| Groupe | Champs exacts avant → après | Factures exactes avant → après |
|---|---|---|
| A : mise en page du dataset | 75,2 % → 96,3 % | 0/2 → 1/2 |
| B : autre mise en page, euros | 100 % → 96,0 % | 2/2 → 0/2 |
| C : imitation de scan | 74,2 % → 96,3 % | 0/2 → 1/2 |

- **Le format se généralise.** Le nom de clé est corrigé dans les groupes A et C. Les euros et les nouveaux taux de TVA sont correctement extraits.
- **La lecture ne progresse pas.** Les quatre erreurs de lecture des groupes A et C sont identiques avant et après, par exemple « Béli Mellal » au lieu de « Béni Mellal ».
- **Le groupe B montre un effet secondaire.** La seule erreur est une apostrophe : le modèle écrit « l’Écluse » au lieu de « l'Écluse ». Il applique l'apostrophe typographique apprise sur le dataset. C'est sans gravité ici, mais cela montre que le modèle reproduit les habitudes de ses données d'entraînement.

Six factures ne suffisent pas pour conclure sur la généralisation : ces résultats sont indicatifs.

## 3. Rôle des principaux hyperparamètres

- **Rang `r`** : taille des matrices A et B, donc capacité d'adaptation. **`alpha`** règle la force de la correction, par le rapport `alpha / r`.
- **Learning rate** : taille des mises à jour. Trop élevé, l'entraînement devient instable ; trop faible, il n'apprend pas assez en 120 pas.
- **Accumulation de gradients** : simule un batch de 4 avec la mémoire d'un batch de 1.
- **Nombre d'époques** : davantage de passages améliore l'apprentissage jusqu'au surapprentissage, que surveille la validation loss.
- **`completion_only_loss`** : la loss ne porte que sur le JSON attendu, pas sur le prompt ni sur l'image.

## 4. Différences entre les techniques

| Technique | But | Principe |
|---|---|---|
| Fine-tuning | spécialiser un modèle | poursuivre l'entraînement sur des exemples de la tâche |
| LoRA | entraîner moins de paramètres | geler le modèle, apprendre deux petites matrices A et B |
| QLoRA | entraîner avec moins de mémoire | LoRA sur un modèle de base quantifié en 4 bits |
| Quantification | réduire l'empreinte mémoire | coder les poids avec moins de bits, sans apprentissage nécessaire |
| Distillation | obtenir un modèle plus petit | entraîner un élève à imiter un professeur |

**Démonstration de distillation.** Sur la reconnaissance de chiffres, un élève de 610 paramètres disposant de 100 images étiquetées atteint 83,7 % de précision seul, 93,9 % avec les réponses d'un professeur de 85 000 paramètres et 95,1 % avec ses logits. Le professeur atteint 97,2 %. Le transfert des représentations n'a rien apporté (84,0 %, avec un écart-type de 7,6 points). Ce sont les moyennes de cinq essais (`resultats/distillation.csv`).

## 5. Difficultés rencontrées

- **Matériel :** l'ordinateur utilisé n'a pas de GPU NVIDIA. Le code a été mis au point localement avec une version miniature du modèle, pour être exécuté ensuite sur un GPU en ligne.
- **Doublons :** `train.jsonl` contient 242 lignes pour 240 factures, car la facture 00184 y figure trois fois. Les doublons ont été retirés.
- **Évaluation :** ignorer les réponses illisibles aurait surestimé les scores. Elles comptent désormais comme des échecs.
- **Nom de clé :** une simple différence de casse faisait chuter le score initial de 98,47 % à 79,65 % de champs exacts. Il a fallu relire les réponses brutes pour comprendre que le modèle lisait bien les prix.
- **Durée :** l'entraînement a pris 42 min sur le GPU T4, ce qui limite le nombre d'essais possibles.

## 6. Limites et améliorations proposées

**Limites.** Avec 30 factures de test, une facture représente 3,3 points : les écarts de quelques points ne sont pas significatifs. Le dataset est synthétique, avec une seule mise en page, une seule devise (MAD) et un seul taux de TVA (20 %).

**Améliorations.**

1. Diversifier les données : mises en page, devises, taux de TVA, scans et photos réelles.
2. Augmenter la résolution des images si les erreurs portent sur de petits caractères, au prix de plus de mémoire.
3. Désactiver la pénalité de répétition du modèle (1,05 par défaut) : une facture répète légitimement des chiffres et des mots.
4. Contrôler automatiquement les calculs (quantité × prix, total HT, TVA, TTC) et envoyer les cas incohérents en relecture humaine. Ce contrôle signale les deux factures de test encore fausses.
5. Annoter davantage de factures avec un modèle professeur plus grand, c'est-à-dire par distillation.

## 7. Conclusion

Le fine-tuning LoRA rend le modèle directement exploitable pour cette tâche : 28 factures sur 30 sont extraites sans aucune erreur, contre 3 auparavant, avec 42 minutes d'entraînement et 7,4 Mo d'adaptateurs. L'essentiel du gain vient du respect du format demandé, car le modèle de base lisait déjà la plupart des valeurs.

Les erreurs de lecture restantes et les tests sur de nouvelles factures montrent les limites de l'approche : le modèle reproduit les conventions de ses données et peut encore se tromper sur un prix. Pour un usage réel, il faudrait des données plus variées et un contrôle automatique des calculs, avec relecture humaine des cas incohérents.
