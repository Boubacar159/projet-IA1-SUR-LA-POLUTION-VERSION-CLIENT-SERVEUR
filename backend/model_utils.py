import os
import json
from typing import Dict, List, Tuple, Any

import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
DEFAULT_DATASET_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'pollution.csv')

LABEL_MAP = {
    0: 'Bonne',
    1: 'Modérée',
    2: 'Mauvaise',
    3: 'Dangereuse',
}

REVERSE_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

FEATURE_COLUMNS = [
    'Temperature', 'Humidity', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO',
    'Proximite_zones_industrielles', 'Densite_population'
]
TARGET_COLUMN = 'Qualite_air'

os.makedirs(MODELS_DIR, exist_ok=True)


def load_dataset(path: str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy().astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = list(X.columns)
    numeric_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
        ]
    )
    return preprocessor


def build_models(selected: List[str]) -> Dict[str, Any]:
    catalog = {
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
        'LogisticRegression': LogisticRegression(max_iter=200, multi_class='auto'),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'NaiveBayes': GaussianNB(),
    }
    if not selected:
        return catalog
    return {k: v for k, v in catalog.items() if k in selected}


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }


def train_models(dataset_path: str = DEFAULT_DATASET_PATH, selected_models: List[str] = None,
                 test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    df = load_dataset(dataset_path)
    X, y = split_features_target(df)
    preprocessor = build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    models = build_models(selected_models or [])

    results: Dict[str, Any] = {}

    for name, clf in models.items():
        pipe = Pipeline(steps=[('preprocess', preprocessor), ('model', clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = evaluate(y_test, y_pred)
        # Save trained pipeline as .pkl only
        bundle = {'pipeline': pipe, 'features': FEATURE_COLUMNS, 'label_map': LABEL_MAP}
        pkl_path = os.path.join(MODELS_DIR, f'{name}.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump(bundle, f)
        results[name] = {
            'metrics': metrics,
            'model_path': pkl_path,
        }

    return {
        'labels': LABEL_MAP,
        'results': results,
    }


def list_models() -> List[str]:
    if not os.path.isdir(MODELS_DIR):
        return []
    return [f for f in os.listdir(MODELS_DIR) if f.endswith('.pkl')]


def _ensure_feature_order(df: pd.DataFrame) -> pd.DataFrame:
    return df.reindex(columns=FEATURE_COLUMNS)


def predict(model_filename: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    # Ensure .pkl extension
    if not model_filename.lower().endswith('.pkl'):
        model_filename = f"{model_filename}.pkl"
    model_path = os.path.join(MODELS_DIR, model_filename)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f'Model not found: {model_path}')

    with open(model_path, 'rb') as f:
        bundle = pickle.load(f)
    pipe = bundle['pipeline']
    df = pd.DataFrame(records)
    df = _ensure_feature_order(df)
    y_pred = pipe.predict(df)
    if hasattr(pipe[-1], 'predict_proba'):
        proba = pipe.predict_proba(df)
        conf = [float(np.max(p)) for p in proba]
    else:
        conf = [None for _ in range(len(y_pred))]

    labels = [LABEL_MAP.get(int(y), str(int(y))) for y in y_pred]
    return {
        'predictions': [int(x) for x in y_pred],
        'labels': labels,
        'confidence': conf,
    }
