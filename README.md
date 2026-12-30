# Classification du cancer du sein avec un réseau de neurones artificiels (ANN)

## Présentation du projet

Ce projet porte sur la classification de tumeurs du sein en deux catégories — **bénigne** et **maligne** — à partir du jeu de données **Wisconsin Diagnostic Breast Cancer (WDBC)**.

L'objectif est de construire et d'évaluer un réseau de neurones artificiels (*Artificial Neural Network*, ANN), d'étudier l'effet de plusieurs hyperparamètres à l'aide de la méthode de Taguchi, puis de comparer les performances obtenues à celles de modèles classiques de Machine Learning.

> **Important :** ce projet est réalisé dans un cadre pédagogique et expérimental. Les modèles ne constituent pas un outil de diagnostic médical et ne doivent pas être utilisés pour prendre des décisions cliniques.

## Objectifs

- Explorer et préparer le dataset WDBC.
- Étudier les corrélations entre les variables et la possibilité de réduire leur dimension.
- Construire un modèle ANN de référence (*baseline*).
- Optimiser les hyperparamètres de l'ANN avec un plan d'expériences Taguchi L9.
- Analyser les résultats à l'aide de métriques de classification et de tests statistiques.
- Comparer l'ANN baseline et l'ANN optimisé à une régression logistique et à un SVM.

## Dataset

Le projet utilise le dataset **Wisconsin Diagnostic Breast Cancer (WDBC)**, disponible auprès de l'UCI Machine Learning Repository.

- **Nombre d'observations :** 569.
- **Nombre de variables explicatives :** 30.
- **Variable cible :** diagnostic.
- **Classes :** bénigne (`B`) et maligne (`M`).
- **Encodage de la cible :** `B = 0` et `M = 1`.

Les 30 variables décrivent des caractéristiques calculées à partir d'images de noyaux cellulaires. Elles correspondent à dix mesures (par exemple radius, texture, perimeter, area et smoothness), chacune déclinée en trois groupes : `mean`, `se` et `worst`.

Le notebook télécharge automatiquement `wdbc.data` depuis l'UCI si le fichier n'est pas présent dans le répertoire de travail.

## Organisation du notebook

Le fichier principal est `Projet_ANN.ipynb`. Il est organisé en sept parties.

### Partie 1 — Analyse exploratoire et prétraitement

- Chargement du dataset WDBC.
- Renommage des colonnes.
- Exploration des dimensions, statistiques descriptives, valeurs manquantes, doublons et répartition des classes.
- Suppression de la colonne identifiant.
- Encodage de la variable cible (`B = 0`, `M = 1`).
- Séparation des données en ensembles d'entraînement et de test avec `test_size=0.20`, `random_state=42` et stratification.
- Normalisation avec `StandardScaler`, ajusté uniquement sur l'ensemble d'entraînement.
- Sauvegarde des données préparées et du scaler.

La séparation obtenue est de **455 observations pour l'entraînement** et **114 pour le test**, avec 30 variables explicatives.

### Partie 2 — Corrélations, sélection de variables et PCA

Cette partie étudie les relations entre les variables explicatives :

- Calcul de la matrice de corrélation.
- Repérage des paires fortement corrélées avec un seuil de `|corrélation| > 0.90`.
- Sélection de variables en conservant, pour chaque paire redondante traitée, celle qui est la plus corrélée à la cible.
- Analyse en composantes principales (PCA) et recherche du nombre de composantes permettant d'expliquer au moins 95 % de la variance.
- Comparaison d'un ANN utilisant toutes les variables, les variables sélectionnées ou les composantes PCA.

Selon l'analyse documentée dans le notebook, 21 paires dépassent le seuil de corrélation, 10 variables sont supprimées par la procédure de sélection et 20 sont conservées. La PCA à 10 composantes obtient des résultats proches de ceux des 30 variables. Le projet conserve néanmoins les 30 variables pour la suite, notamment parce que la sélection de variables fait baisser le rappel observé pour la classe maligne.

### Partie 3 — ANN baseline et évaluation

Un premier réseau de neurones sert de modèle de référence.

Architecture :
- Entrée : 30 variables.
- Première couche cachée : 16 neurones, activation ReLU.
- Deuxième couche cachée : 8 neurones, activation ReLU.
- Sortie : 1 neurone, activation Sigmoid.

Configuration d'apprentissage :
- Optimiseur : Adam.
- Fonction de perte : Binary Crossentropy.
- Maximum : 100 époques.
- Taille du batch : 32.
- Early Stopping basé sur `val_loss`, avec une patience de 10 et restauration des meilleurs poids.

L'évaluation utilise notamment l'accuracy, la precision, le recall, le F1-score, le ROC-AUC, la matrice de confusion, le rapport de classification et la courbe ROC.

### Partie 4 — Taguchi : conception du plan d'expériences

La méthode de Taguchi est utilisée pour étudier quatre hyperparamètres de l'ANN, chacun avec trois niveaux.

| Facteur | Hyperparamètre | Niveau 1 | Niveau 2 | Niveau 3 |
|---|---|---:|---:|---:|
| A | Neurones de la première couche cachée | 8 | 16 | 32 |
| B | Learning rate | 0.001 | 0.005 | 0.01 |
| C | Batch size | 16 | 32 | 64 |
| D | Dropout | 0.0 | 0.1 | 0.2 |

Le tableau orthogonal **L9** permet d'étudier ces quatre facteurs en neuf essais au lieu des 81 combinaisons d'un plan factoriel complet (`3^4`). Une fonction `run_experiment(params)` construit, entraîne et évalue un modèle pour une combinaison donnée.

### Partie 5 — Exécution des essais et modèle optimisé

Chacun des neuf essais est répété avec cinq graines (`42`, `1`, `2`, `3`, `4`), soit **45 entraînements**.

La réponse étudiée pour l'optimisation est la perte de validation (`val_loss`). Le rapport signal/bruit utilisé est le critère *smaller-the-better* :

`S/N = -10 × log10(mean(val_loss²))`

La combinaison retenue à partir des effets moyens des facteurs est :

| Hyperparamètre | Valeur retenue |
|---|---:|
| Neurones | 16 |
| Learning rate | 0.005 |
| Batch size | 64 |
| Dropout | 0.1 |

La combinaison est ensuite réentraînée pour un essai de confirmation et comparée au baseline. Le modèle final est sauvegardé au format Keras et ses paramètres sont exportés en JSON.

### Partie 6 — Analyse statistique des résultats Taguchi

Cette partie exploite les résultats des 45 entraînements sans réentraîner les modèles.

Elle comprend :
- Le calcul du rapport S/N.
- L'analyse des effets principaux des facteurs.
- Le classement des facteurs selon leur effet.
- Une ANOVA sur les pertes de validation.
- La vérification des hypothèses avec Shapiro-Wilk et Levene.
- La comparaison de la combinaison optimale avec le baseline à l'aide d'un test de Student apparié.

**Résultats rapportés dans le notebook :**
- Le nombre de neurones est le facteur le plus influent selon le classement S/N.
- Aucun facteur n'est statistiquement significatif au seuil de 5 % dans l'ANOVA.
- La variabilité associée aux graines représente une part importante de la variation observée.
- Le S/N confirmé de la combinaison optimale est de 20,25 dB, contre 20,57 dB pour le baseline.
- Le test apparié donne `p ≈ 0.655` : la différence observée n'est pas statistiquement significative avec les cinq répétitions réalisées.

### Partie 7 — Évaluation finale et comparaison des modèles

Quatre modèles sont comparés :

1. ANN baseline.
2. ANN optimisé par Taguchi.
3. Régression logistique.
4. SVM avec noyau RBF.

Les évaluations comprennent :
- Accuracy, precision, recall, F1-score et ROC-AUC.
- Nombre de faux positifs et de faux négatifs.
- Courbes ROC et matrices de confusion.
- Validation croisée stratifiée à cinq plis.
- Test exact de McNemar sur les prédictions du jeu de test.
- Test t corrigé de Nadeau-Bengio sur les scores F1 de validation croisée.

**Principaux résultats rapportés dans le notebook :**
- Sur le jeu de test, l'ANN optimisé manque 1 observation maligne sur 42, contre 2 pour l'ANN baseline et 3 pour la régression logistique et le SVM.
- La meilleure ROC-AUC du test est rapportée pour l'ANN baseline : environ `0.9977`.
- En validation croisée, la régression logistique obtient le meilleur F1 moyen rapporté : `0.964`, contre `0.959` pour l'ANN optimisé.
- Les tests statistiques ne mettent pas en évidence de différence significative entre l'ANN optimisé et les autres modèles.

Ces résultats suggèrent que l'optimisation Taguchi n'apporte pas de gain statistiquement démontré dans les expériences réalisées. Les modèles classiques sont également très compétitifs sur ce dataset.

## Technologies et bibliothèques

Le projet est développé en Python dans un notebook Jupyter.

Bibliothèques utilisées :
- `numpy` : calcul numérique.
- `pandas` : manipulation des données.
- `matplotlib` et `seaborn` : visualisation.
- `scikit-learn` : prétraitement, PCA, modèles classiques et métriques.
- `tensorflow` / `keras` : construction et entraînement des ANN.
- `scipy` : analyses et tests statistiques.
- `joblib` : sauvegarde du scaler.
- `json`, `time`, `itertools` : modules Python standards.

## Installation

Il est recommandé de créer un environnement virtuel.

```bash
python -m venv .venv
```

Activation sous Windows :

```bash
.venv\Scripts\activate
```

Activation sous Linux ou macOS :

```bash
source .venv/bin/activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

Lancer Jupyter :

```bash
jupyter notebook
```

Ouvrir ensuite `Projet_ANN.ipynb`.

## Exécution

Exécuter les cellules dans l'ordre, de haut en bas, en respectant les dépendances entre les parties :

1. **Partie 1** : crée `wdbc.data`, les fichiers train/test normalisés et `scaler.pkl`.
2. **Partie 2** : utilise les fichiers produits par la partie 1 et exporte les variables sélectionnées.
3. **Partie 3** : entraîne et évalue l'ANN baseline.
4. **Partie 4** : construit le plan L9 et définit la fonction d'expérimentation.
5. **Partie 5** : exécute les 45 entraînements, calcule la combinaison retenue et sauvegarde le modèle final.
6. **Partie 6** : analyse les résultats Taguchi produits par la partie 5.
7. **Partie 7** : compare les quatre modèles et réalise la validation croisée et les tests statistiques.

Certaines parties effectuent plusieurs entraînements de réseaux de neurones. Leur exécution peut donc prendre plusieurs minutes selon la machine et l'environnement TensorFlow.

## Fichiers générés

Selon les cellules exécutées, le notebook génère notamment :

| Fichier | Description |
|---|---|
| `wdbc.data` | Dataset brut téléchargé depuis l'UCI si absent |
| `scaler.pkl` | Scaler `StandardScaler` ajusté sur le train |
| `X_train.csv`, `X_test.csv` | Variables explicatives normalisées |
| `y_train.csv`, `y_test.csv` | Cibles d'entraînement et de test |
| `X_train_selected.csv`, `X_test_selected.csv` | Variables sélectionnées dans la partie 2 |
| `selected_features.json` | Liste des variables sélectionnées |
| `taguchi_runs.csv` | Résultats des 45 entraînements Taguchi |
| `taguchi_results.csv` | Résumé des essais Taguchi |
| `best_params.json` | Hyperparamètres retenus et graine du modèle final |
| `ann_taguchi_optimise.keras` | Modèle ANN final sauvegardé |
| `comparaison_baseline_optimise.csv` | Comparaison baseline / optimisé |
| `taguchi_confirmation.csv` | Résultats de l'essai de confirmation |
| `anova_taguchi.csv` | Résultats de l'ANOVA |
| `effets_taguchi.png` | Graphique des effets des facteurs |
| `roc_comparaison.png` | Courbes ROC des modèles |
| `confusion_comparaison.png` | Matrices de confusion comparatives |
| `cv_comparaison.png` | Graphiques de validation croisée |
| `comparaison_finale.csv` | Tableau comparatif final |
| `resultats_partie7.json` | Résultats de test, validation croisée et tests statistiques |

Tous ces fichiers ne sont pas présents dès le départ : ils sont créés au fur et à mesure de l'exécution des cellules correspondantes.

## Points de vigilance et limites

- **Jeu de test et sélection de variables :** dans la partie 2, les variantes (variables complètes, variables sélectionnées et PCA) sont comparées à l'aide des performances sur le jeu de test. Si ces résultats servent à choisir la représentation à conserver, le test intervient indirectement dans la décision. Pour une évaluation strictement indépendante, cette sélection devrait être faite sur les données d'entraînement et/ou de validation, puis le test réservé à l'évaluation finale.
- **Évaluation répétée du test pendant Taguchi :** la fonction `run_experiment` calcule des métriques de test pour chaque essai. La sélection des hyperparamètres est toutefois fondée sur `val_loss`, et non sur ces métriques. Pour préserver au mieux le rôle du test, il est préférable de ne calculer les métriques de test qu'après la sélection finale.
- **Taille des répétitions :** les cinq graines utilisées pour la confirmation donnent une première indication de la variabilité, mais restent un échantillon limité.
- **Plan L9 :** le plan réduit le nombre d'expériences, mais ne permet pas d'étudier exhaustivement toutes les interactions entre hyperparamètres.
- **Portée médicale :** les performances obtenues sur WDBC ne démontrent pas une aptitude à diagnostiquer des patientes dans un contexte clinique réel. Une validation externe et un protocole médical adapté seraient nécessaires.

## Conclusion

Ce projet met en œuvre une chaîne complète de classification supervisée : exploration des données, prétraitement, ANN baseline, optimisation expérimentale par Taguchi, analyse statistique et comparaison avec des modèles classiques.

Les expériences montrent que l'ANN optimisé obtient un bon rappel sur le jeu de test, mais que son avantage par rapport au baseline et aux modèles classiques n'est pas statistiquement démontré. Le projet souligne ainsi l'importance de ne pas se limiter à une seule métrique ou à un seul découpage des données, et de compléter les résultats expérimentaux par une analyse statistique.

## Référence du dataset

UCI Machine Learning Repository — Wisconsin Diagnostic Breast Cancer (WDBC) :

https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

---

**Fichier principal :** `Projet_ANN.ipynb`
