import base64
from pathlib import Path

import pandas as pd
import streamlit as st

from exploration import exploration_donnees
from importation import importation_fichie as importation
from modelisation_classification import (
    ALGOS,
    afficher_algorithme,
    afficher_comparaison,
    modelisation_classification,
)
from pretraitement import pretraitement_donnees

st.set_page_config(
    page_title="Data Mining Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _charger_css():
    image_path = Path("picture/1.png")
    bg_layer = "linear-gradient(135deg, #070d1e 0%, #0f1c3f 50%, #091228 100%)"
    if image_path.exists():
        encoded_image = base64.b64encode(image_path.read_bytes()).decode()
        bg_layer = (
            "linear-gradient(135deg, rgba(7, 13, 30, 0.80), rgba(12, 23, 52, 0.86)), "
            f'url("data:image/png;base64,{encoded_image}")'
        )

    st.markdown(
        f"""
        <style>
        /* Arrière-plan principal */
        .stApp {{
            background-image: {bg_layer};
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            color: #f1f5f9;
        }}

        /* Barre supérieure & toolbar */
        [data-testid="stHeader"],
        [data-testid="stToolbar"] {{
            background: transparent;
        }}

        /* Conteneur principal */
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }}

        /* Typographie */
        h1, h2, h3, h4 {{
            color: #f8fafc !important;
            letter-spacing: -0.02em;
        }}
        .stMarkdown p, .stMarkdown li, [data-testid="stCaptionContainer"] {{
            color: #cbd5e1;
        }}
        label, .stRadio label, .stSelectbox label, .stMultiSelect label,
        .stSlider label, .stNumberInput label, .stCheckbox label {{
            color: #e2e8f0 !important;
            font-weight: 500;
        }}

        /* Menu latéral (Glassmorphism) */
        [data-testid="stSidebar"] {{
            background: rgba(6, 11, 28, 0.88);
            backdrop-filter: blur(14px);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }}
        [data-testid="stSidebar"] * {{
            color: #e2e8f0;
        }}
        [data-testid="stSidebar"] .stRadio > div {{
            gap: 0.35rem;
        }}
        [data-testid="stSidebar"] .stRadio label {{
            padding: 0.45rem 0.75rem;
            border-radius: 10px;
            transition: background 0.2s ease;
        }}
        [data-testid="stSidebar"] .stRadio label:hover {{
            background: rgba(56, 189, 248, 0.12);
        }}

        /* Cartes Métriques */
        [data-testid="stMetric"] {{
            background: rgba(15, 23, 42, 0.65);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
        }}
        [data-testid="stMetricLabel"] p {{
            color: #94a3b8 !important;
            font-size: 0.85rem;
        }}
        [data-testid="stMetricValue"] {{
            color: #38bdf8 !important;
            font-weight: 700;
        }}

        /* Boutons principaux */
        button[kind="primary"] {{
            background: linear-gradient(135deg, #3b82f6 0%, #6366f1 100%) !important;
            border: none !important;
            border-radius: 10px !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            padding: 0.55rem 1.25rem !important;
            box-shadow: 0 6px 18px rgba(59, 130, 246, 0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }}
        button[kind="primary"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 10px 24px rgba(99, 102, 241, 0.45);
        }}

        /* Expanders & File Uploader */
        [data-testid="stExpander"] {{
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
        }}
        [data-testid="stFileUploader"] section {{
            background: rgba(15, 23, 42, 0.55);
            border: 1.5px dashed rgba(56, 189, 248, 0.45);
            border-radius: 14px;
        }}

        /* Onglets */
        [data-baseweb="tab-list"] {{
            background: rgba(15, 23, 42, 0.55);
            border-radius: 12px;
            padding: 0.3rem;
            gap: 0.3rem;
        }}
        [data-baseweb="tab"] {{
            border-radius: 8px;
            color: #cbd5e1 !important;
        }}
        [aria-selected="true"][data-baseweb="tab"] {{
            background: rgba(56, 189, 248, 0.18) !important;
            color: #38bdf8 !important;
            font-weight: 600;
        }}

        /* Cartes personnalisées pour l'accueil et la sidebar */
        .hero-card {{
            background: linear-gradient(135deg, rgba(30, 58, 138, 0.55), rgba(15, 23, 42, 0.78));
            backdrop-filter: blur(14px);
            border: 1px solid rgba(96, 165, 250, 0.28);
            border-radius: 18px;
            padding: 2rem 2.2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
        }}
        .hero-badge {{
            display: inline-block;
            background: rgba(56, 189, 248, 0.18);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 999px;
            padding: 0.25rem 0.85rem;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.75rem;
        }}
        .step-card {{
            background: rgba(15, 23, 42, 0.62);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1.25rem;
            height: 100%;
        }}
        .step-card h4 {{
            margin-top: 0;
            margin-bottom: 0.45rem;
            font-size: 1.05rem;
            color: #38bdf8 !important;
        }}
        .step-card p {{
            margin: 0;
            font-size: 0.9rem;
            color: #cbd5e1;
            line-height: 1.45;
        }}
        .status-box {{
            background: rgba(15, 23, 42, 0.70);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            font-size: 0.85rem;
            margin-top: 0.75rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _afficher_etat_sidebar():
    has_df = "df" in st.session_state
    has_prep = all(
        k in st.session_state
        for k in ("X_train_pretraite", "X_test_pretraite", "y_train_pretraite", "y_test_pretraite")
    )
    has_res = bool(st.session_state.get("resultats_classification"))

    df_txt = (
        f"✅ {st.session_state.get('nom_fichier', 'Chargé')} ({st.session_state['df'].shape[0]}×{st.session_state['df'].shape[1]})"
        if has_df
        else "⏳ Non importé"
    )
    prep_txt = (
        f"✅ Prêt ({st.session_state['X_train_pretraite'].shape[0]} train / {st.session_state['X_test_pretraite'].shape[0]} test)"
        if has_prep
        else "⏳ En attente"
    )
    res_txt = (
        f"✅ {len(st.session_state['resultats_classification'])} modèle(s) entraîné(s)"
        if has_res
        else "⏳ En attente"
    )

    st.sidebar.markdown(
        f"""
        <div class="status-box">
            <div style="font-weight:600; color:#38bdf8; margin-bottom:0.45rem;">État du pipeline</div>
            <div><b>Données :</b> {df_txt}</div>
            <div><b>Prétraitement :</b> {prep_txt}</div>
            <div><b>Modèles :</b> {res_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_accueil():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Data Mining &amp; Machine Learning</div>
            <h1 style="margin:0 0 0.5rem 0; font-size:2.3rem;">📊 Data Mining Studio</h1>
            <p style="margin:0; font-size:1.05rem; color:#cbd5e1; max-width:760px;">
                Plateforme interactive complète pour importer, explorer, prétraiter et modéliser vos jeux de données
                avec des algorithmes de classification supervisée (KNN, Naïve Bayes, C4.5 et CART).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    r1_c1, r1_c2, r1_c3 = st.columns(3)
    with r1_c1:
        st.markdown(
            """
            <div class="step-card">
                <h4>1. Importation</h4>
                <p>Chargez vos fichiers CSV, Excel (.xlsx) ou ARFF et visualisez immédiatement un aperçu structuré.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r1_c2:
        st.markdown(
            """
            <div class="step-card">
                <h4>2. Exploration</h4>
                <p>Analysez les types, doublons, distributions statistiques et corrélations de vos attributs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r1_c3:
        st.markdown(
            """
            <div class="step-card">
                <h4>3. Prétraitement</h4>
                <p>Séparez Train/Test, imputez les valeurs manquantes et traitez les outliers avant la modélisation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        st.markdown(
            """
            <div class="step-card">
                <h4>4. Modélisation</h4>
                <p>Entraînez et comparez KNN, Naïve Bayes, C4.5 et CART directement sur vos données prétraitées.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2_c2:
        st.markdown(
            """
            <div class="step-card">
                <h4>5. Évaluation des modèles</h4>
                <p>Consultez les matrices de confusion, scores de validation croisée et courbes comparatives des modèles.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2_c3:
        st.markdown(
            """
            <div class="step-card">
                <h4>6. Prédiction sur de nouvelles données</h4>
                <p>Saisissez une nouvelle observation et obtenez la classe prédite ainsi que les probabilités associées.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("État actuel de votre session")
    m1, m2, m3 = st.columns(3)
    if "df" in st.session_state:
        df = st.session_state["df"]
        m1.metric("Dataset actif", st.session_state.get("nom_fichier", "Chargé"), f"{df.shape[0]} lignes × {df.shape[1]} col.")
    else:
        m1.metric("Dataset actif", "Aucun", "Importez un fichier")

    if "X_train_pretraite" in st.session_state:
        m2.metric(
            "Prétraitement",
            "Terminé",
            f"{st.session_state['X_train_pretraite'].shape[0]} train / {st.session_state['X_test_pretraite'].shape[0]} test",
        )
    else:
        m2.metric("Prétraitement", "En attente", "Étape requise avant modélisation")

    if st.session_state.get("resultats_classification"):
        res = st.session_state["resultats_classification"]
        meilleur = max(res.items(), key=lambda kv: kv[1]["metriques"]["Accuracy CV (moy.)"])
        m3.metric("Meilleur modèle (CV)", meilleur[0].replace("Arbre de décision ", ""), f"Acc : {meilleur[1]['metriques']['Accuracy CV (moy.)']:.3f}")
    else:
        m3.metric("Modélisation", "En attente", "Aucun modèle entraîné")


def page_evaluation():
    st.title("📈 Évaluation des modèles")
    resultats = st.session_state.get("resultats_classification")
    ctx = st.session_state.get("resultats_ctx")
    if not resultats or not ctx:
        st.warning("Aucun modèle entraîné pour le moment. Lancez d'abord l'étape **Modélisation et classification**.")
        return

    noms_actifs = [n for n in ALGOS if n in resultats]
    onglets = st.tabs(["📊 Comparaison globale"] + [f"🔹 {n.replace('Arbre de décision ', '')}" for n in noms_actifs])
    with onglets[0]:
        afficher_comparaison(resultats, ctx)
    for idx, nom in enumerate(noms_actifs, start=1):
        with onglets[idx]:
            afficher_algorithme(nom, resultats[nom])


def page_prediction():
    st.title("🔮 Prédiction sur de nouvelles données")
    resultats = st.session_state.get("resultats_classification")
    if not resultats:
        st.warning("Aucun modèle entraîné pour le moment. Lancez d'abord l'étape **Modélisation et classification**.")
        return

    nom_modele = st.selectbox("Choisissez le modèle à utiliser", [n for n in ALGOS if n in resultats])
    res = resultats[nom_modele]
    pipe = res["modele"]
    features = res["features"]
    X_ref = res["X_train"]

    st.caption(f"Variable cible prédite : **{res['cible']}** — {len(features)} attribut(s) requis.")

    with st.form("form_prediction"):
        valeurs = {}
        cols = st.columns(2)
        for idx, col in enumerate(features):
            c = cols[idx % 2]
            if pd.api.types.is_numeric_dtype(X_ref[col]):
                val_def = float(X_ref[col].median()) if not X_ref[col].dropna().empty else 0.0
                valeurs[col] = c.number_input(f"{col}", value=val_def, key=f"pred_{col}")
            else:
                options = sorted(X_ref[col].dropna().astype(str).unique().tolist()) or [""]
                valeurs[col] = c.selectbox(f"{col}", options, key=f"pred_{col}")

        soumis = st.form_submit_button("Prédire la classe", type="primary")

    if soumis:
        df_nouveau = pd.DataFrame([valeurs])
        pred_code = int(pipe.predict(df_nouveau)[0])
        classe_predite = res["classes"][pred_code]
        st.success(f"Classe prédite : **{classe_predite}**")

        if hasattr(pipe, "predict_proba"):
            probas = pipe.predict_proba(df_nouveau)[0]
            df_proba = pd.DataFrame({"Classe": res["classes"], "Probabilité": probas}).sort_values(
                "Probabilité", ascending=False
            )
            st.dataframe(df_proba, hide_index=True, use_container_width=True)


_charger_css()

st.sidebar.markdown("## 📊 Data Mining Studio")
st.sidebar.caption("Prétraitement & Classification")

page = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Importation des données",
        "Exploration des données",
        "Prétraitement des données",
        "Modélisation et classification",
        "Évaluation des modèles",
        "Prédiction sur de nouvelles données",
    ],
)

_afficher_etat_sidebar()

if page == "Accueil":
    page_accueil()
elif page == "Importation des données":
    importation()
elif page == "Exploration des données":
    exploration_donnees()
elif page == "Prétraitement des données":
    pretraitement_donnees()
elif page == "Modélisation et classification":
    modelisation_classification()
elif page == "Évaluation des modèles":
    page_evaluation()
elif page == "Prédiction sur de nouvelles données":
    page_prediction()
