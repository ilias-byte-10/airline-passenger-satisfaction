# Prédiction de la satisfaction des passagers aériens

Projet intégré de Machine Learning – UIR, année 2026/2027 (Sujet 12).
ELHATTAB Mohammed, SALHI Haitam, MOUSSAOUI Ilias, FAQDANE Sami Saif Islam.

Classification binaire : prédire si un passager est **satisfait** ou **neutre/insatisfait**
à partir de son profil, de son voyage et des notes qu'il donne aux services, comparer
plusieurs familles de modèles, puis identifier les variables les plus liées à la satisfaction.

## Structure

```
main.py                  # tout le projet : analyse, entraînement, évaluation, figures
test.py                  # inférence indépendante avec le modèle sauvegardé
configs/config.yaml      # chemins, colonnes, prétraitement, grilles d'hyperparamètres
src/data.py              # chargement et séparation X / y
src/eda.py               # analyse des données brutes (avant nettoyage)
src/preprocessing.py     # feature engineering, imputation, one-hot, standardisation
src/model.py             # les 9 modèles et l'assemblage en Pipeline
src/train.py             # comparaison des prétraitements, GridSearchCV, surapprentissage
src/evaluate.py          # métriques, matrice de confusion, interprétation
src/plots.py             # figures
src/utils.py             # configuration, sauvegarde/chargement
models/best_model.pkl    # meilleur modèle (Pipeline complet)
results/                 # tableaux produits par main.py
figures/                 # figures produites par main.py
```

## Installation

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate    macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt
```

Télécharger `train.csv` et `test.csv` depuis
[Kaggle – Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
et les placer dans `data/`.

## Entraîner

```bash
python main.py                 # analyse + 9 modèles + évaluation + figures
python main.py --experiments   # + comparaison des variantes de prétraitement
```

## Tester sur de nouveaux passagers

```bash
python test.py                          # trois passagers d'exemple
python test.py --input data/test.csv    # n'importe quel CSV au format Kaggle
```

## Démarche

1. **Avant nettoyage** (`src/eda.py`) : valeurs manquantes (310 retards à l'arrivée), notes à 0
   qui signifient « non applicable », doublons, retards extrêmes, corrélations (heatmap) et
   importance des variables brutes par information mutuelle.
2. **Préparation** (`src/preprocessing.py`), dans un `Pipeline` scikit-learn ajusté uniquement
   sur les plis d'entraînement :
   - feature engineering : moyenne des notes de service, nombre de notes basses, nombre de
     notes « non applicables », différence de retard arrivée − départ ;
   - indicateurs « note = 0 non applicable » ;
   - imputation des retards par la médiane, one-hot encoding des 4 catégories, standardisation.
3. **Comparaison des prétraitements** : 8 variantes, mêmes plis, mêmes modèles
   (`results/preprocessing_comparison.csv`). La variante retenue est fixée dans `config.yaml`.
4. **Modèles** : régression logistique, LDA, QDA, KNN, arbre de décision, Random Forest,
   Bagging, AdaBoost et Stacking. Hyperparamètres réglés par `GridSearchCV` en validation
   croisée stratifiée à 5 plis ; choix du modèle final sur le F1.
5. **Surapprentissage** : écart entre F1 d'entraînement et de validation pour chaque modèle,
   courbe selon la profondeur d'un arbre, courbe d'apprentissage.
6. **Évaluation** sur `test.csv` avec accuracy, précision, rappel, F1, ROC-AUC et rappel des
   insatisfaits, plus une référence à une seule variable (Online boarding).
7. **Interprétation** : importance par permutation, coefficients de la régression logistique,
   importance interne de la Random Forest, taux de satisfaction par modalité.

Les résultats chiffrés sont dans `results/` et les figures dans `figures/`.

## Résultats principaux

Comparaison des 9 modèles (F1 moyen en validation croisée à 5 plis sur `train.csv`) :

| Modèle | Meilleurs réglages | F1 (CV) | Écart entraînement − validation |
|---|---|---|---|
| Random Forest (**retenu**) | 200 arbres, profondeur libre | 0,956 | 0,044 |
| Bagging | 100 arbres, 100 % des lignes | 0,956 | 0,044 |
| Stacking | logistique + Random Forest + AdaBoost | 0,955 | 0,045 |
| Arbre de décision | gini, max_depth 15 | 0,943 | 0,026 |
| AdaBoost | 200 arbres de profondeur 3, learning_rate 1 | 0,938 | 0,002 |
| KNN | k = 25, pondéré par la distance | 0,926 | 0,074 |
| Régression logistique | C = 10, classes équilibrées | 0,898 | 0,000 |
| LDA | sans shrinkage | 0,893 | 0,000 |
| QDA | reg_param = 0,5 | 0,874 | 0,000 |

Random Forest, Bagging et Stacking sont à moins de 0,002 de F1 (l'ordre de grandeur de la
variation entre plis) : ils sont considérés à égalité et le plus rapide à entraîner est retenu,
le Random Forest (18 s contre 41 s pour le Bagging).

Sur `test.csv`, le Random Forest obtient **96,3 % d'accuracy**, F1 = 0,957, ROC-AUC = 0,994
et repère 97,9 % des passagers insatisfaits. Avec la seule note « Online boarding »
(règle : note ≥ 4 → satisfait), l'accuracy est de 78,3 %.

Effet de la préparation (`results/preprocessing_comparison.csv`) : les indicateurs
« note = 0 » et les variables créées font passer la régression logistique de 0,853 à 0,897
de F1, sans effet sur les modèles à base d'arbres ; sans les notes de service, le F1 tombe
entre 0,73 et 0,77.
