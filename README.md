# Projet 2 – Classification de la qualité de l’air (FastAPI + Streamlit)

## Structure
- `pollution.csv` – Dataset de base.
- `backend/` – API FastAPI (`/train`, `/predict`, `/models`, `/schema`).
- `models/` – Dossier de sauvegarde des modèles `.pkl` (uniquement).
- `streamlit_app.py` – Interface utilisateur Streamlit.

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer le backend
```bash
uvicorn backend.app:app --reload --port 8000
```

## Lancer le frontend
```bash
streamlit run streamlit_app.py
```

## Utilisation
- Page "Apprentissage et comparaison": choisir les modèles, lancer l'entraînement (dataset par défaut `pollution.csv` ou uploader un CSV). Les modèles sont sauvegardés dans `models/`.
- Page "Prédiction": choisir un modèle sauvegardé, prédire via formulaire ou via upload d'un CSV. Les labels retournés sont `Bonne`, `Modérée`, `Mauvaise`, `Dangereuse`.
- Page "Backend": voir le schéma des features et les endpoints.

## Notes
- Les colonnes attendues: `Temperature, Humidity, PM2.5, PM10, NO2, SO2, CO, Proximite_zones_industrielles, Densite_population` et la cible `Qualite_air`.
- Les valeurs manquantes sont imputées par la médiane et les features normalisées.
- Les métriques reportées: Accuracy, Précision (pondérée), Rappel (pondéré), F1 (pondéré), Matrice de confusion.

## API FastAPI

- **GET `/schema`**: Retourne les features, labels et chemins par défaut.

- **GET `/models`**: Liste les modèles disponibles dans `models/` (fichiers `.pkl`).

- **POST `/train`**: Entraîne les modèles et les sauvegarde (format `.pkl`).
  Corps JSON:
  ```json
  {
    "selected_models": ["KNN","DecisionTree","RandomForest","LogisticRegression","SVM","NaiveBayes"],
    "test_size": 0.2,
    "dataset_path": null
  }
  ```

- **POST `/predict`**: Prédit la classe.
  Corps JSON:
  ```json
  {
    "model_name": "RandomForest.pkl",
    "records": [
      {
        "Temperature": 29.8,
        "Humidity": 59.1,
        "PM2.5": 5.2,
        "PM10": 17.9,
        "NO2": 18.9,
        "SO2": 9.2,
        "CO": 1.72,
        "Proximite_zones_industrielles": 6.3,
        "Densite_population": 319.0
      }
    ]
  }
  ```

## Résultats & livrables

- Les comparaisons (tableau + graphique) s’affichent dans Streamlit (page "Apprentissage et comparaison").
- Les modèles sont sauvegardés dans `models/` au format `.pkl` (seul format utilisé).
- Un modèle retenu peut être justifié dans `REPORT.md` (voir le template fourni) avec les métriques (Accuracy, Précision, Rappel, F1) et la matrice de confusion.
