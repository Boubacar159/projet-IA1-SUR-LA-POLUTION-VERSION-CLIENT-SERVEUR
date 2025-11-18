import json
import requests
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import tempfile
import numpy as np

try:
    API_URL = st.secrets["API_URL"]
except Exception:
    API_URL = os.environ.get("API_URL", "http://127.0.0.1:8001")

st.set_page_config(page_title="Qualité de l'air - Classification", page_icon="🌫️", layout="wide")

PAGES = ["Accueil", "Apprentissage et comparaison", "Prédiction", "Backend"]
page = st.sidebar.selectbox("Navigation", PAGES)


def get_schema():
    try:
        r = requests.get(f"{API_URL}/schema", timeout=10)
        if r.ok:
            return r.json()
    except Exception:
        pass
    return {"features": [], "labels": {}}


def get_models():
    try:
        r = requests.get(f"{API_URL}/models", timeout=10)
        return r.json().get("models", [])
    except Exception:
        return []


schema = get_schema()
FEATURES = schema.get("features", [
    'Temperature', 'Humidity', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO',
    'Proximite_zones_industrielles', 'Densite_population'
])
LABELS = schema.get("labels", {0: 'Bonne', 1: 'Modérée', 2: 'Mauvaise', 3: 'Dangereuse'})


if page == "Accueil":
    st.title("Étude comparative de classification et prédiction en temps réel de la qualité de l’air")
    st.markdown("""
    - **Objectif**: Entraîner et comparer plusieurs modèles de classification (KNN, Decision Tree, Random Forest, Logistic Regression, SVM, Naive Bayes) pour prédire la **Qualité de l'air**.
    - **Frontend**: Streamlit.  **Backend**: FastAPI.
    - **Data**: Fichier `pollution.csv` dans le dossier racine.
    """)
    st.info("Chargez le CSV sur la page 'Apprentissage et comparaison' si vous souhaitez utiliser un autre dataset.")

    try:
        df = pd.read_csv('pollution.csv').head(20)
        st.subheader("Aperçu du dataset (20 premières lignes)")
        st.dataframe(df)
    except Exception as e:
        st.warning(f"Impossible de lire 'pollution.csv': {e}")


elif page == "Apprentissage et comparaison":
    st.title("Apprentissage et comparaison des modèles")

    colL, colR = st.columns([2, 1])
    with colR:
        st.subheader("Paramètres d'entraînement")
        models_available = ['KNN', 'DecisionTree', 'RandomForest', 'LogisticRegression', 'SVM', 'NaiveBayes']
        selected = st.multiselect("Modèles à entraîner", models_available, default=models_available)
        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        uploaded = st.file_uploader("Dataset CSV (optionnel)", type=['csv'])

        if st.button("Lancer l'apprentissage", use_container_width=True):
            dataset_path = None
            if uploaded is not None:
                # Write to an absolute temporary file path accessible to the backend
                with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp:
                    tmp.write(uploaded.getbuffer())
                    dataset_path = tmp.name

            payload = {
                "selected_models": selected,
                "test_size": float(test_size),
                "dataset_path": dataset_path,
            }
            with st.spinner("Entraînement en cours..."):
                r = requests.post(f"{API_URL}/train", json=payload, timeout=120)
            if r.ok:
                res = r.json()
                st.session_state['last_train'] = res
                st.success("Entraînement terminé. Les modèles ont été sauvegardés dans /models.")
            else:
                st.error(f"Erreur d'entraînement: {r.status_code} - {r.text}")

    with colL:
        st.subheader("Résultats")
        res = st.session_state.get('last_train')
        if not res:
            st.info("Aucun résultat pour l'instant. Lancez un entraînement.")
        else:
            records = []
            for name, obj in res.get('results', {}).items():
                m = obj['metrics']
                records.append({
                    'Modèle': name,
                    'accuracy': m['accuracy'],
                    'precision': m['precision'],
                    'recall': m['recall'],
                    'f1': m['f1'],
                })
            if records:
                dfm = pd.DataFrame(records).set_index('Modèle')
                st.dataframe(dfm)
                fig = px.bar(dfm.reset_index(), x='Modèle', y='accuracy', title='Accuracy par modèle')
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("Matrices de confusion", expanded=False):
                    label_names = [LABELS.get(i, str(i)) for i in range(4)]
                    for name, obj in res.get('results', {}).items():
                        cm = obj['metrics'].get('confusion_matrix')
                        if not cm:
                            continue
                        st.markdown(f"**{name}**")
                        cm_arr = np.array(cm)
                        df_cm = pd.DataFrame(cm_arr, index=label_names, columns=label_names)
                        fig_cm = px.imshow(df_cm, text_auto=True, color_continuous_scale='Blues',
                                           title=f"Matrice de confusion - {name}")
                        st.plotly_chart(fig_cm, use_container_width=True)
                        st.download_button(
                            label=f"Télécharger la matrice ({name})",
                            data=df_cm.to_csv().encode('utf-8'),
                            file_name=f"confusion_matrix_{name}.csv",
                            mime='text/csv'
                        )
            else:
                st.info("Aucune métrique à afficher.")


elif page == "Prédiction":
    st.title("Prédiction en temps réel")

    models = get_models()
    if not models:
        st.warning("Aucun modèle trouvé. Veuillez entraîner sur la page précédente.")
    else:
        model_name = st.selectbox("Choisir un modèle sauvegardé", models)

        tab1, tab2 = st.tabs(["Formulaire", "CSV"])

        with tab1:
            st.caption("Saisissez les valeurs des capteurs")
            cols = st.columns(3)
            values = {}
            ranges = {
                'Temperature': (0.0, 60.0),
                'Humidity': (0.0, 100.0),
                'PM2.5': (0.0, 500.0),
                'PM10': (0.0, 800.0),
                'NO2': (-10.0, 150.0),
                'SO2': (-10.0, 200.0),
                'CO': (0.0, 10.0),
                'Proximite_zones_industrielles': (0.0, 20.0),
                'Densite_population': (0.0, 2000.0),
            }
            for i, feat in enumerate(FEATURES):
                mn, mx = ranges.get(feat, (0.0, 100.0))
                values[feat] = cols[i % 3].number_input(feat, value=float((mn + mx) / 2), min_value=float(mn), max_value=float(mx))

            if st.button("Prédire (formulaire)"):
                payload = {"model_name": model_name, "records": [values]}
                r = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
                if r.ok:
                    out = r.json()
                    label = out.get('labels', ['?'])[0]
                    conf = out.get('confidence', [None])[0]
                    st.success(f"Prédiction: {label} | Confiance: {conf:.2f}" if conf is not None else f"Prédiction: {label}")
                else:
                    st.error(f"Erreur: {r.status_code} - {r.text}")

        with tab2:
            st.caption("Charger un CSV avec les mêmes colonnes que le dataset")
            up = st.file_uploader("CSV", type=['csv'], key='pred_csv')
            if up is not None:
                pdf = pd.read_csv(up)
                st.dataframe(pdf.head())
                if st.button("Prédire (CSV)"):
                    recs = pdf[FEATURES].to_dict(orient='records') if all(c in pdf.columns for c in FEATURES) else pdf.to_dict(orient='records')
                    r = requests.post(f"{API_URL}/predict", json={"model_name": model_name, "records": recs}, timeout=60)
                    if r.ok:
                        out = r.json()
                        pred_labels = out.get('labels', [])
                        pdf_out = pdf.copy()
                        pdf_out['Prediction'] = pred_labels
                        st.success("Prédictions générées")
                        st.dataframe(pdf_out.head(50))
                        st.download_button("Télécharger les prédictions", data=pdf_out.to_csv(index=False).encode('utf-8'), file_name='predictions.csv', mime='text/csv')
                    else:
                        st.error(f"Erreur: {r.status_code} - {r.text}")


elif page == "Backend":
    st.title("Backend FastAPI")
    st.markdown("""
    - **/train**: Entraîne des modèles et les sauvegarde.
    - **/predict**: Prédit la classe pour un ou plusieurs enregistrements.
    - **/models**: Liste les modèles disponibles.
    - **/schema**: Donne les features et labels.
    """)

    with st.expander("Configuration actuelle"):
        st.write("API_URL:", API_URL)
        st.json(schema)

    st.subheader("Modèles disponibles")
    st.write(get_models() or "Aucun modèle")
