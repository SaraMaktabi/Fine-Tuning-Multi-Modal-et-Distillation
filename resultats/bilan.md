# Bilan des mesures

Matériel : Tesla T4, précision torch.float16, QLoRA : False. Entraînement : 240 factures, 42.2 min. Adaptateurs : 7.4 Mo.

## Avant et après

| Métrique | Avant (%) | Après (%) | Gain (points) | Professeur avant (%) | Professeur après (%) |
|---|---|---|---|---|---|
| JSON strict | 0.0 | 100.0 | 100.0 | - | - |
| Schéma conforme | 0.0 | 100.0 | 100.0 | - | - |
| Champs exacts | 79.65 | 99.75 | 20.1 | 98.47 | 99.75 |
| Facture exacte | 10.0 | 93.33 | 83.33 | 63.33 | 93.33 |
| Numéro exact | 100.0 | 100.0 | 0.0 | 100.0 | 100.0 |
| TTC exact | 100.0 | 100.0 | 0.0 | 100.0 | 100.0 |
| Lignes exactes | 13.33 | 93.33 | 80.0 | 73.33 | 93.33 |

Factures exactes avant : 3/30 = 10%, intervalle à 95 % : [3% ; 26%]

Factures exactes après : 28/30 = 93%, intervalle à 95 % : [79% ; 98%]

Corrigées : 25, dégradées : 0, p = 6e-08

## Courbes

La validation loss est minimale au dernier pas : pas de surapprentissage visible, un entraînement plus long pourrait encore aider.

| step | eval_loss |
|---|---|
| 0 | 0.06869 |
| 20 | 0.02503 |
| 40 | 0.00891 |
| 60 | 0.00483 |
| 80 | 0.00314 |
| 100 | 0.00271 |
| 120 | 0.00259 |

## Erreurs par champ

| champ | type | Avant | Après |
|---|---|---|---|
| client.adresse | accent ou casse | 3 | 1 |
| client.nom | accent ou casse | 3 | 0 |
| fournisseur.nom | accent ou casse | 3 | 0 |
| lignes.designation | texte mal lu | 7 | 0 |
| lignes.prix_unitaire_HT | champ inventé | 109 | 0 |
| lignes.prix_unitaire_ht | champ manquant | 109 | 0 |
| lignes.prix_unitaire_ht | nombre mal lu | 0 | 2 |

## Erreurs restantes après fine-tuning

| image | champ | type | attendu | prédit |
|---|---|---|---|---|
| images/facture_00281.jpg | lignes.prix_unitaire_ht | nombre mal lu | 1138.5 | 138.5 |
| images/facture_00142.jpg | client.adresse | accent ou casse | 39, avenue des Cèdres | 39, avenue des Cédres |
| images/facture_00142.jpg | lignes.prix_unitaire_ht | nombre mal lu | 469.8 | 489.8 |

## Nouvelles factures

| facture | groupe | Champs exacts avant | Champs exacts après | Facture exacte avant | Facture exacte après |
|---|---|---|---|---|---|
| nouvelle_01_A.jpg | A | 73.3 | 92.6 | 0 | 0 |
| nouvelle_02_A.jpg | A | 77.1 | 100.0 | 0 | 100 |
| nouvelle_03_B.jpg | B | 100.0 | 96.3 | 100 | 0 |
| nouvelle_04_B.jpg | B | 100.0 | 95.7 | 100 | 0 |
| nouvelle_05_C.jpg | C | 73.3 | 92.6 | 0 | 0 |
| nouvelle_06_C.jpg | C | 75.0 | 100.0 | 0 | 100 |

### Erreurs du modèle fine-tuné

| image | champ | type | attendu | prédit |
|---|---|---|---|---|
| nouvelle_01_A.jpg | fournisseur.adresse | texte mal lu | 14, rue Ibn Khaldoun | 14, rue Ibn Khaidoun |
| nouvelle_01_A.jpg | fournisseur.nom | texte mal lu | Orphéa Matériel SARL | Orphée Matériel SARL |
| nouvelle_03_B.jpg | fournisseur.adresse | texte mal lu | 8 bis, quai de l'Écluse | 8 bis, quai de l’Écluse |
| nouvelle_04_B.jpg | fournisseur.adresse | texte mal lu | 8 bis, quai de l'Écluse | 8 bis, quai de l’Écluse |
| nouvelle_05_C.jpg | client.ville | texte mal lu | Béni Mellal | Béli Mellal |
| nouvelle_05_C.jpg | lignes.designation | texte mal lu | Chaise pliante | Chaise plante |

## Démonstration de distillation

| Méthode | Précision (%) | Écart-type |
|---|---|---|
| Professeur | 97.2 | 0.5 |
| Sans distillation | 83.7 | 4.4 |
| Par les réponses | 93.9 | 1.2 |
| Par les logits | 95.1 | 0.7 |
| Par les représentations | 84.0 | 7.6 |