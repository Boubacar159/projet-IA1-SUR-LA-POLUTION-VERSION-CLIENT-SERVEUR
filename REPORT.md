# Rapport synthèse – Étude comparative de classification et prédiction en temps réel de la qualité de l’air

## 1. Jeux de données
- Source: `pollution.csv`
- Variables (features): `Temperature, Humidity, PM2.5, PM10, NO2, SO2, CO, Proximite_zones_industrielles, Densite_population`
- Cible (label): `Qualite_air` ∈ {0: Bonne, 1: Modérée, 2: Mauvaise, 3: Dangereuse}
- Prétraitement: imputation (médiane), normalisation (StandardScaler)

## 2. Modèles testés
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Logistic Regression
- SVM (RBF, probability=True)
- Naïve Bayes (Gaussien)

## 3. Protocole expérimental
- Split: train/test avec `test_size = 0.2`, `stratify = y`, `random_state = 42`
- Pipeline: `preprocess` (imputer + scaler) → `model`
- Métriques: Accuracy, Précision (pondérée), Rappel (pondéré), F1 (pondéré), Matrice de confusion

## 4. Résultats comparatifs (renseignez après entraînement)

| Modèle | Accuracy | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|
| KNN |  |  |  |  |
| DecisionTree |  |  |  |  |
| RandomForest |  |  |  |  |
| LogisticRegression |  |  |  |  |
| SVM |  |  |  |  |
| NaiveBayes |  |  |  |  |

- Matrices de confusion (copier/coller depuis la sortie ou ajouter captures):
  - KNN: `[[...], [...], [...], [...]]`
  - DecisionTree: `[[...], [...], [...], [...]]`
  - RandomForest: `[[...], [...], [...], [...]]`
  - LogisticRegression: `[[...], [...], [...], [...]]`
  - SVM: `[[...], [...], [...], [...]]`
  - NaiveBayes: `[[...], [...], [...], [...]]`

## 5. Discussion et justification du modèle retenu
- Analyse des compromis (biais/variance, robustesse, stabilité)
- Importance des variables (si applicable)
- Sensibilité aux hyperparamètres (bref)
- Justification finale du modèle choisi pour la production

## 6. API & Déploiement (résumé)
- Backend: FastAPI (`/train`, `/predict`, `/models`, `/schema`)
- Frontend: Streamlit (pages: Accueil, Apprentissage et comparaison, Prédiction, Backend)
- Modèles sauvegardés: `models/*.joblib` et `models/*.pkl`

## 7. Limites & pistes d’amélioration
- Équilibrage des classes, sélection de features, tuning (Grid/Random/Bayes)
- Validation croisée, temps d’inférence, monitoring
- Améliorations UI (matrice de confusion interactive, export PDF, etc.)
