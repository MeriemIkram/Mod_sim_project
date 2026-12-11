

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def pretraitement_donnees():

    st.title("Prétraitement des données")

    st.caption(
        "Traitement des valeurs manquantes, encodage, "
        "détection des Outliers et normalisation."
    )

    # ==================================================
    # 1. VERIFICATION DU DATASET
    # ==================================================

    if "df" not in st.session_state:
        st.warning("Veuillez importer un dataset.")
        return

    df = st.session_state["df"].copy()

    if df.empty or len(df.columns) < 2:
        st.warning("Dataset vide ou insuffisant.")
        return

    st.subheader("1. Séparation Train / Test")

    cible = st.selectbox(
        "Choisir la variable cible",
        df.columns,
        index=len(df.columns) - 1,
        key="pt_cible"
    )

    pourcentage_test = st.slider(
        "Pourcentage des données de test",
        10, 40, 20, 5,
        key="pt_test_size"
    )

    if st.button("Effectuer la séparation", type="primary"):

        donnees = df.dropna(subset=[cible]).copy()

        X = donnees.drop(columns=[cible])
        y = donnees[cible]

        if X.empty:
            st.error("Aucun attribut explicatif disponible.")
            return

        if y.nunique() < 2:
            st.error("La variable cible doit contenir au moins deux classes.")
            return

        # Stratification pour la classification
        stratification = None
        effectifs = y.value_counts()

        if (
            y.nunique() <= 20
            and effectifs.min() >= 2
        ):
            stratification = y

        try:

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=pourcentage_test / 100,
                random_state=42,
                stratify=stratification
            )

        except ValueError as erreur:

            st.error(f"Impossible de séparer les données : {erreur}")
            return

        # Sauvegarde des données initiales
        st.session_state["X_train_initial"] = X_train.copy()
        st.session_state["X_test_initial"] = X_test.copy()

        st.session_state["y_train_initial"] = y_train.copy()
        st.session_state["y_test_initial"] = y_test.copy()

        # Invalidation des anciens résultats
        cles = [
            "X_train_pretraite",
            "X_test_pretraite",
            "y_train_pretraite",
            "y_test_pretraite",
            "label_encoders",
            "colonnes_onehot",
            "pretraitement_effectue"
        ]

        for cle in cles:
            st.session_state.pop(cle, None)

        st.success("Séparation effectuée avec succès.")

    # Vérification de la séparation
    if "X_train_initial" not in st.session_state:
        st.info("Effectuez d'abord la séparation Train/Test.")
        return

    X_train = st.session_state["X_train_initial"].copy()
    X_test = st.session_state["X_test_initial"].copy()

    y_train = st.session_state["y_train_initial"].copy()
    y_test = st.session_state["y_test_initial"].copy()

    st.success("Données Train/Test disponibles.")

    col1, col2 = st.columns(2)

    col1.metric("Train", f"{len(X_train)} lignes")
    col2.metric("Test", f"{len(X_test)} lignes")

    with st.expander("Dimensions et répartition des données"):

        st.write("Dimensions Train :", X_train.shape)
        st.write("Dimensions Test :", X_test.shape)

        st.write("Répartition des classes Train :")
        st.dataframe(y_train.value_counts())

        st.write("Répartition des classes Test :")
        st.dataframe(y_test.value_counts())

    # ==================================================
    # 2. TRAITEMENT DES VALEURS MANQUANTES
    # ==================================================

    st.divider()
    st.subheader("2. Traitement des valeurs manquantes")

    numeriques = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    categorielles = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    st.write("Variables numériques :", numeriques)
    st.write("Variables catégorielles :", categorielles)

    st.write("Valeurs manquantes avant traitement :")

    manquants = pd.DataFrame({
        "Train": X_train.isna().sum(),
        "Test": X_test.isna().sum()
    })

    st.dataframe(manquants)

    # Suppression des colonnes entièrement manquantes dans Train
    colonnes_vides = [
        col for col in X_train.columns
        if X_train[col].isna().all()
    ]

    if colonnes_vides:

        st.warning(
            "Colonnes supprimées car entièrement manquantes dans Train : "
            + ", ".join(colonnes_vides)
        )

        X_train.drop(columns=colonnes_vides, inplace=True)
        X_test.drop(columns=colonnes_vides, inplace=True)

        numeriques = [
            col for col in numeriques if col not in colonnes_vides
        ]

        categorielles = [
            col for col in categorielles if col not in colonnes_vides
        ]

    # Imputation numérique
    if numeriques:

        methode_num = st.radio(
            "Méthode pour les variables numériques",
            ["Moyenne", "Médiane"],
            horizontal=True,
            key="pt_methode_num"
        )

        if methode_num == "Moyenne":
            valeurs_num = X_train[numeriques].mean()
        else:
            valeurs_num = X_train[numeriques].median()

        X_train[numeriques] = X_train[numeriques].fillna(
            valeurs_num
        )

        X_test[numeriques] = X_test[numeriques].fillna(
            valeurs_num
        )

        st.success(
            f"Imputation numérique par {methode_num.lower()} terminée."
        )

    # Imputation catégorielle
    if categorielles:

        valeurs_mode = X_train[categorielles].mode()

        choix_modes = {}

        for colonne in categorielles:

            modes = valeurs_mode[colonne].dropna().tolist()

            if modes:

                choix_modes[colonne] = st.selectbox(
                    f"Mode pour {colonne}",
                    modes,
                    key=f"pt_mode_{colonne}"
                )

        if choix_modes:

            X_train[categorielles] = X_train[categorielles].fillna(
                choix_modes
            )

            X_test[categorielles] = X_test[categorielles].fillna(
                choix_modes
            )

        st.success("Imputation catégorielle par le mode terminée.")

    # Vérification des valeurs manquantes
    col1, col2 = st.columns(2)

    col1.metric(
        "Manquants Train",
        int(X_train.isna().sum().sum())
    )

    col2.metric(
        "Manquants Test",
        int(X_test.isna().sum().sum())
    )

    # ==================================================
    # 3. ENCODAGE DES VARIABLES CATEGORIELLES
    # ==================================================

    st.divider()
    st.subheader("3. Encodage des variables catégorielles")

    colonnes_cat = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    label_encoders = {}
    colonnes_onehot = []

    if colonnes_cat:

        for colonne in colonnes_cat:

            st.write(f"### Variable : {colonne}")

            methode = st.selectbox(
                f"Méthode d'encodage pour {colonne}",
                ["One-Hot Encoding", "Encodage ordinal"],
                key=f"pt_encodage_{colonne}"
            )

            # ------------------------------------------
            # ONE-HOT ENCODING
            # ------------------------------------------

            if methode == "One-Hot Encoding":

                train_encoded = pd.get_dummies(
                    X_train[colonne].astype(str),
                    prefix=colonne,
                    dtype=int
                )

                test_encoded = pd.get_dummies(
                    X_test[colonne].astype(str),
                    prefix=colonne,
                    dtype=int
                )

                # Gestion des catégories inconnues
                test_encoded = test_encoded.reindex(
                    columns=train_encoded.columns,
                    fill_value=0
                )

                colonnes_onehot.extend(train_encoded.columns.tolist())

                X_train = X_train.drop(columns=[colonne])
                X_test = X_test.drop(columns=[colonne])

                X_train = pd.concat(
                    [X_train, train_encoded], axis=1
                )

                X_test = pd.concat(
                    [X_test, test_encoded], axis=1
                )

                st.success(
                    f"One-Hot Encoding appliqué à {colonne}."
                )

            # ------------------------------------------
            # ENCODAGE ORDINAL
            # ------------------------------------------

            else:

                categories_train = sorted(
                    X_train[colonne].astype(str).unique().tolist()
                )

                st.info(
                    "Définissez les catégories dans leur ordre logique."
                )

                ordre = st.text_input(
                    f"Ordre des catégories pour {colonne}",
                    value=", ".join(categories_train),
                    key=f"pt_ordre_{colonne}"
                )

                categories = [
                    c.strip()
                    for c in ordre.split(",")
                    if c.strip()
                ]

                # Vérification de l'ordre
                if (
                    not categories
                    or len(categories) != len(set(categories))
                    or not set(categories_train).issubset(set(categories))
                ):

                    st.error(
                        f"Ordre invalide pour {colonne}. "
                        "Toutes les catégories de Train doivent être "
                        "présentes une seule fois."
                    )
                    return

                # Création du dictionnaire
                mapping = {
                    categorie: i
                    for i, categorie in enumerate(categories)
                }

                # Encodage Train
                X_train[colonne] = (
                    X_train[colonne]
                    .astype(str)
                    .map(mapping)
                )

                # Encodage Test
                valeurs_test = X_test[colonne].astype(str)

                inconnues = ~valeurs_test.isin(mapping.keys())

                X_test[colonne] = valeurs_test.map(mapping)

                # Catégories inconnues : -1
                X_test.loc[inconnues, colonne] = -1

                label_encoders[colonne] = mapping

                if inconnues.any():

                    st.warning(
                        f"{inconnues.sum()} catégorie(s) inconnue(s) "
                        f"dans Test pour {colonne}. Code utilisé : -1."
                    )

                st.success(
                    f"Encodage ordinal appliqué à {colonne}."
                )

    else:

        st.info("Aucune variable catégorielle à encoder.")

    st.success("Encodage terminé.")

    # ==================================================
    # 4. DETECTION ET TRAITEMENT DES OUTLIERS
    # ==================================================

    st.divider()
    st.subheader("4. Détection et traitement des Outliers (IQR)")

    colonnes_num = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    # Les variables binaires One-Hot ne sont pas concernées
    colonnes_iqr = [
        col for col in colonnes_num
        if col not in colonnes_onehot
    ]

    if colonnes_iqr:

        resultats = {}

        for colonne in colonnes_iqr:

            Q1 = X_train[colonne].quantile(0.25)
            Q3 = X_train[colonne].quantile(0.75)

            IQR = Q3 - Q1

            borne_inf = Q1 - 1.5 * IQR
            borne_sup = Q3 + 1.5 * IQR

            nombre = int(
                (
                    (X_train[colonne] < borne_inf)
                    | (X_train[colonne] > borne_sup)
                ).sum()
            )

            resultats[colonne] = {
                "Q1": Q1,
                "Q3": Q3,
                "IQR": IQR,
                "Borne inférieure": borne_inf,
                "Borne supérieure": borne_sup,
                "Nombre d'Outliers": nombre
            }

        st.write("Résultats de la détection :")

        st.dataframe(
            pd.DataFrame(resultats).T
        )

        appliquer_capping = st.checkbox(
            "Appliquer le Capping par les bornes IQR",
            value=False,
            key="pt_capping"
        )

        if appliquer_capping:

            for colonne in colonnes_iqr:

                borne_inf = resultats[colonne]["Borne inférieure"]
                borne_sup = resultats[colonne]["Borne supérieure"]

                # Bornes calculées uniquement sur Train
                X_train[colonne] = X_train[colonne].clip(
                    lower=borne_inf,
                    upper=borne_sup
                )

                X_test[colonne] = X_test[colonne].clip(
                    lower=borne_inf,
                    upper=borne_sup
                )

            st.success("Capping IQR appliqué.")

    else:

        st.info("Aucune variable numérique disponible.")

    # ==================================================
    # 5. NORMALISATION
    # ==================================================

    st.divider()
    st.subheader("5. Normalisation des données")

    colonnes_num = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    # Exclusion des colonnes One-Hot
    colonnes_a_normaliser = [
        col for col in colonnes_num
        if col not in colonnes_onehot
    ]

    # Exclusion des variables numériques binaires
    colonnes_a_normaliser = [
        col for col in colonnes_a_normaliser
        if X_train[col].nunique() > 2
    ]

    if colonnes_a_normaliser:

        methode_norm = st.radio(
            "Choisir la méthode de normalisation",
            [
                "Aucune",
                "StandardScaler (Z-score)",
                "MinMaxScaler"
            ],
            key="pt_normalisation"
        )

        if methode_norm != "Aucune":

            if methode_norm == "StandardScaler (Z-score)":

                scaler = StandardScaler()

            else:

                scaler = MinMaxScaler()

            # Sauvegarde des valeurs avant normalisation
            moyennes_avant = X_train[
                colonnes_a_normaliser
            ].mean()

            # Apprentissage uniquement sur Train
            X_train[colonnes_a_normaliser] = scaler.fit_transform(
                X_train[colonnes_a_normaliser]
            )

            # Application des paramètres de Train sur Test
            X_test[colonnes_a_normaliser] = scaler.transform(
                X_test[colonnes_a_normaliser]
            )

            st.success(f"{methode_norm} appliqué.")

            with st.expander("Comparer les échelles"):

                comparaison = pd.DataFrame({
                    "Moyenne avant": moyennes_avant,
                    "Moyenne après": X_train[
                        colonnes_a_normaliser
                    ].mean(),
                    "Écart-type après": X_train[
                        colonnes_a_normaliser
                    ].std()
                })

                st.dataframe(comparaison)

    else:

        st.info("Aucune variable numérique à normaliser.")

    # ==================================================
    # 6. SAUVEGARDE DES DONNEES PRETRAITEES
    # ==================================================

    st.divider()
    st.subheader("6. Résultat du prétraitement")

    st.session_state["X_train_pretraite"] = X_train.copy()
    st.session_state["X_test_pretraite"] = X_test.copy()

    st.session_state["y_train_pretraite"] = y_train.copy()
    st.session_state["y_test_pretraite"] = y_test.copy()

    st.session_state["label_encoders"] = label_encoders

    st.session_state["colonnes_onehot"] = colonnes_onehot

    st.session_state["pretraitement_effectue"] = True

    col1, col2, col3 = st.columns(3)

    col1.metric("Lignes Train", X_train.shape[0])
    col2.metric("Lignes Test", X_test.shape[0])
    col3.metric("Nombre d'attributs", X_train.shape[1])

    st.write("Aperçu des données d'entraînement :")

    st.dataframe(
        X_train.head(),
        use_container_width=True
    )

    st.write("Aperçu des données de test :")

    st.dataframe(
        X_test.head(),
        use_container_width=True
    )

    st.write(
        "Valeurs manquantes restantes (Train) :",
        int(X_train.isna().sum().sum())
    )

    st.write(
        "Valeurs manquantes restantes (Test) :",
        int(X_test.isna().sum().sum())
    )

    st.success(
        "Prétraitement terminé. Les données sont sauvegardées "
        "pour la classification."
    )
