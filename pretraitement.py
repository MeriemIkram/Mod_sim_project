import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def pretraitement_donnees():
    st.title("🧹 Prétraitement des données")
    st.caption("Séparez vos données, imputez les valeurs manquantes et traitez les valeurs aberrantes avant la modélisation.")

    if "df" not in st.session_state:
        st.warning("Veuillez d'abord importer un jeu de données dans l'onglet **Importation des données**.")
        return

    df = st.session_state["df"]

    # --------------------------------------------------
    # 1. SÉLECTION DE LA CIBLE & SÉPARATION TRAIN / TEST
    # --------------------------------------------------
    st.subheader("1. Variable cible et séparation Train / Test")

    default_idx = len(df.columns) - 1
    if st.session_state.get("pretraitement_cible") in df.columns:
        default_idx = list(df.columns).index(st.session_state["pretraitement_cible"])

    colonne_cible = st.selectbox(
        "Sélectionnez l'attribut cible (Target)",
        df.columns,
        index=default_idx,
    )

    y = df[colonne_cible]
    nombre_manquants = int(y.isna().sum())
    pourcentage_manquants = (nombre_manquants / len(y)) * 100 if len(y) > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Valeurs manquantes (cible)", nombre_manquants)
    c2.metric("% manquants", f"{pourcentage_manquants:.2f} %")
    c3.metric("Type de la cible", str(y.dtype))
    c4.metric("Valeurs distinctes", int(y.nunique()))

    pourcentage_test = st.slider(
        "Pourcentage des données pour le test (%)",
        min_value=10,
        max_value=40,
        value=int(st.session_state.get("pretraitement_pourcentage_test", 20)),
        step=5
    )

    if st.button("Effectuer la séparation", type="primary"):
        df_valide = df.dropna(subset=[colonne_cible])
        X = df_valide.drop(columns=[colonne_cible])
        y_valide = df_valide[colonne_cible]

        if y_valide.dtype == "object" or y_valide.dtype.name == "category":
            stratification = y_valide
        else:
            stratification = None

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y_valide,
                test_size=pourcentage_test / 100,
                random_state=42,
                stratify=stratification
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y_valide,
                test_size=pourcentage_test / 100,
                random_state=42
            )

        st.session_state["X_train"] = X_train
        st.session_state["X_test"] = X_test
        st.session_state["y_train"] = y_train
        st.session_state["y_test"] = y_test
        st.session_state["pretraitement_cible"] = colonne_cible
        st.session_state["pretraitement_pourcentage_test"] = pourcentage_test

    if "X_train" not in st.session_state:
        return

    X_train = st.session_state["X_train"].copy()
    X_test = st.session_state["X_test"].copy()
    y_train = st.session_state["y_train"].copy()
    y_test = st.session_state["y_test"].copy()

    st.success("Séparation effectuée avec succès !")

    with st.expander("Répartition des classes et dimensions initiales", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Données d'entraînement", len(X_train))
            st.write("Répartition (%) — Entraînement")
            st.dataframe(
                (y_train.value_counts(normalize=True) * 100).round(2).rename("Pourcentage (%)"),
                use_container_width=True
            )
        with col2:
            st.metric("Données de test", len(X_test))
            st.write("Répartition (%) — Test")
            st.dataframe(
                (y_test.value_counts(normalize=True) * 100).round(2).rename("Pourcentage (%)"),
                use_container_width=True
            )

    # --------------------------------------------------
    # 2. TRAITEMENT DES VALEURS MANQUANTES
    # --------------------------------------------------
    st.divider()
    st.subheader("2. Traitement des valeurs manquantes")

    colonnes_numeriques = X_train.select_dtypes(include=["number"]).columns
    colonnes_categorielles = X_train.select_dtypes(exclude=["number"]).columns

    c_num, c_cat = st.columns(2)
    c_num.info(f"**Variables numériques ({len(colonnes_numeriques)}) :** {', '.join(colonnes_numeriques) if len(colonnes_numeriques) else 'Aucune'}")
    c_cat.info(f"**Variables catégorielles ({len(colonnes_categorielles)}) :** {', '.join(colonnes_categorielles) if len(colonnes_categorielles) else 'Aucune'}")

    with st.expander("Valeurs manquantes détectées avant traitement", expanded=False):
        na_df = pd.DataFrame({
            "Train": X_train.isna().sum(),
            "Test": X_test.isna().sum()
        })
        st.dataframe(na_df, use_container_width=True)

    # Numériques
    methode_numerique = "Moyenne"
    if len(colonnes_numeriques) > 0:
        methode_numerique = st.radio(
            "Méthode d'imputation pour les variables numériques :",
            ["Moyenne", "Médiane"],
            horizontal=True
        )
        if methode_numerique == "Moyenne":
            valeurs_remplacement = X_train[colonnes_numeriques].mean()
        else:
            valeurs_remplacement = X_train[colonnes_numeriques].median()

        with st.expander(f"Valeurs calculées ({methode_numerique})", expanded=False):
            st.dataframe(valeurs_remplacement.rename("Valeur d'imputation"), use_container_width=True)

        X_train[colonnes_numeriques] = X_train[colonnes_numeriques].fillna(valeurs_remplacement)
        X_test[colonnes_numeriques] = X_test[colonnes_numeriques].fillna(valeurs_remplacement)
        st.success(f"Valeurs manquantes numériques imputées par la **{methode_numerique.lower()}**.")

    # Catégorielles
    if len(colonnes_categorielles) > 0:
        valeurs_remplacement_cat = X_train[colonnes_categorielles].mode()
        choix_modes = {}

        for colonne in colonnes_categorielles:
            modes = valeurs_remplacement_cat[colonne].dropna().tolist()
            if len(modes) == 1:
                choix_modes[colonne] = modes[0]
            elif len(modes) > 1:
                choix_modes[colonne] = st.selectbox(
                    f"{colonne} possède plusieurs modes — choisissez celui à utiliser :",
                    modes,
                    key=f"mode_{colonne}"
                )

        if choix_modes:
            X_train[colonnes_categorielles] = X_train[colonnes_categorielles].fillna(choix_modes)
            X_test[colonnes_categorielles] = X_test[colonnes_categorielles].fillna(choix_modes)
        st.success("Valeurs manquantes catégorielles imputées par le mode.")

    col1, col2 = st.columns(2)
    col1.metric("Manquants restants (Train)", int(X_train.isna().sum().sum()))
    col2.metric("Manquants restants (Test)", int(X_test.isna().sum().sum()))

    # --------------------------------------------------
    # 3. DÉTECTION ET TRAITEMENT DES VALEURS ABERRANTES (OUTLIERS)
    # --------------------------------------------------
    st.divider()
    st.subheader("3. Détection et traitement des valeurs aberrantes (Outliers)")

    X_train_traite = X_train.copy()
    X_test_traite = X_test.copy()
    y_train_traite = y_train.copy()
    methodes_outliers = {}

    if len(colonnes_numeriques) > 0:
        resultats_outliers = {}
        for colonne in colonnes_numeriques:
            Q1 = X_train[colonne].quantile(0.25)
            Q3 = X_train[colonne].quantile(0.75)
            IQR = Q3 - Q1
            borne_inf = Q1 - 1.5 * IQR
            borne_sup = Q3 + 1.5 * IQR
            nombre_outliers = int(((X_train[colonne] < borne_inf) | (X_train[colonne] > borne_sup)).sum())
            resultats_outliers[colonne] = {
                "Borne inférieure": round(borne_inf, 4),
                "Borne supérieure": round(borne_sup, 4),
                "Nombre d'Outliers": nombre_outliers
            }

        df_outliers = pd.DataFrame.from_dict(resultats_outliers, orient="index")
        st.dataframe(df_outliers, use_container_width=True)

        with st.expander("Configurer le traitement par variable", expanded=True):
            for colonne in colonnes_numeriques:
                methode = st.selectbox(
                    f"Méthode pour **{colonne}** :",
                    ["Aucun traitement", "Remplacement par les bornes IQR", "Capping par percentiles", "Suppression"],
                    key=f"outlier_{colonne}"
                )
                methodes_outliers[colonne] = methode

                if methode == "Remplacement par les bornes IQR":
                    Q1 = X_train[colonne].quantile(0.25)
                    Q3 = X_train[colonne].quantile(0.75)
                    IQR = Q3 - Q1
                    borne_inf = Q1 - 1.5 * IQR
                    borne_sup = Q3 + 1.5 * IQR
                    X_train_traite[colonne] = X_train_traite[colonne].clip(borne_inf, borne_sup)
                    X_test_traite[colonne] = X_test_traite[colonne].clip(borne_inf, borne_sup)

                elif methode == "Capping par percentiles":
                    c_inf, c_sup = st.columns(2)
                    pourcentage_inf = c_inf.number_input(
                        f"Borne inférieure (%) pour {colonne} :",
                        min_value=0.0, max_value=49.0, value=1.0, step=0.5,
                        key=f"borne_inf_{colonne}"
                    )
                    pourcentage_sup = c_sup.number_input(
                        f"Borne supérieure (%) pour {colonne} :",
                        min_value=51.0, max_value=100.0, value=99.0, step=0.5,
                        key=f"borne_sup_{colonne}"
                    )
                    borne_inf = X_train[colonne].quantile(pourcentage_inf / 100)
                    borne_sup = X_train[colonne].quantile(pourcentage_sup / 100)
                    X_train_traite[colonne] = X_train_traite[colonne].clip(borne_inf, borne_sup)
                    X_test_traite[colonne] = X_test_traite[colonne].clip(borne_inf, borne_sup)

                elif methode == "Suppression":
                    type_suppression = st.selectbox(
                        f"Quels outliers supprimer pour {colonne} ?",
                        ["Inférieurs uniquement", "Supérieurs uniquement", "Les deux"],
                        key=f"suppression_{colonne}"
                    )
                    Q1 = X_train[colonne].quantile(0.25)
                    Q3 = X_train[colonne].quantile(0.75)
                    IQR = Q3 - Q1
                    borne_inf = Q1 - 1.5 * IQR
                    borne_sup = Q3 + 1.5 * IQR

                    if type_suppression == "Inférieurs uniquement":
                        lignes_a_garder = X_train_traite[colonne] >= borne_inf
                    elif type_suppression == "Supérieurs uniquement":
                        lignes_a_garder = X_train_traite[colonne] <= borne_sup
                    else:
                        lignes_a_garder = (X_train_traite[colonne] >= borne_inf) & (X_train_traite[colonne] <= borne_sup)

                    nombre_supprime = int((~lignes_a_garder).sum())
                    st.caption(f"→ {nombre_supprime} ligne(s) supprimée(s) pour {colonne}.")
                    X_train_traite = X_train_traite.loc[lignes_a_garder]
                    y_train_traite = y_train_traite.loc[X_train_traite.index]



        if len(colonnes_numeriques) > 0:
            with st.expander("Outliers restants après traitement", expanded=False):
                resultats_finaux = {}

                for colonne in colonnes_numeriques:
                    borne_inf = resultats_outliers[colonne]["Borne inférieure"]
                    borne_sup = resultats_outliers[colonne]["Borne supérieure"]
                    nombre_restant = int(
                         (
                             (X_train_traite[colonne] < borne_inf) |
                             (X_train_traite[colonne] > borne_sup)
                             ).sum()
                    )
                    resultats_finaux[colonne] = nombre_restant
                st.dataframe(
                    pd.Series(resultats_finaux, name="Outliers restants"),
                    use_container_width=True
                )
    #---------------------------------------------------------------
    #             4. Encodage des variables catégorielles
    #---------------------------------------------------------------
    st.divider()
    st.subheader("4. Encodage des variables catégorielles")

    colonnes_categorielles = X_train_traite.select_dtypes(
    exclude=["number"]
    ).columns.tolist()

    methodes_encodage = {}

    if colonnes_categorielles:
        for colonne in colonnes_categorielles:
            st.write(f"Attribut : {colonne}")

            methode = st.selectbox(
                f"Choisir une méthode d'encodage pour {colonne}",
                [
                    "Aucun encodage",
                    "Label Encoding",
                    "One-Hot Encoding",
                    "Ordinal Encoding"
                ],
                key=f"encodage_{colonne}"
            )
            methodes_encodage[colonne] = methode
    else:
        st.info("Aucune variable catégorielle à encoder.")

    st.session_state["methodes_encodage"] = methodes_encodage

    correspondances_label = {}
    
    for colonne, methode in methodes_encodage.items():
        if methode == "Label Encoding":
            categories = X_train_traite[colonne].unique()
            correspondance = {
                categorie: i
                for i, categorie in enumerate(categories)
            }
            X_train_traite[colonne] = (
                X_train_traite[colonne].map(correspondance)
            )
            X_test_traite[colonne] = (
                X_test_traite[colonne].map(correspondance).fillna(-1)
            )
            correspondances_label[colonne] = correspondance
    st.session_state["correspondances_label"] = correspondances_label  

    # Application du One-Hot Encoding

    encodeurs_onehot = {}

    for colonne, methode in methodes_encodage.items():

        if methode == "One-Hot Encoding":

            encodeur = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )

            train_encode = encodeur.fit_transform(
                X_train_traite[[colonne]]
            )

            test_encode = encodeur.transform(
                X_test_traite[[colonne]]
            )

            nouvelles_colonnes = encodeur.get_feature_names_out([colonne])

            df_train_encode = pd.DataFrame(
                train_encode,
                columns=nouvelles_colonnes,
                index=X_train_traite.index
            )

            df_test_encode = pd.DataFrame(
                test_encode,
                columns=nouvelles_colonnes,
                index=X_test_traite.index
            )

            X_train_traite = X_train_traite.drop(columns=[colonne])
            X_test_traite = X_test_traite.drop(columns=[colonne])

            X_train_traite = pd.concat([X_train_traite, df_train_encode], axis=1)
            X_test_traite = pd.concat([X_test_traite, df_test_encode], axis=1)

            encodeurs_onehot[colonne] = encodeur

    st.session_state["encodeurs_onehot"] = encodeurs_onehot


    # Application du Ordinal Encoding

    correspondances_ordinal = {}

    for colonne, methode in methodes_encodage.items():
        if methode == "Ordinal Encoding":
            categories = list(X_train_traite[colonne].unique())
            st.write(f"Définir l'ordre des catégories de {colonne}")
            ordre_categories = []

            for i in range(len(categories)):
                categorie = st.selectbox(
                    f"Choisir la catégorie de priorité {i + 1}",
                    categories,
                    key=f"ordre_{colonne}_{i}"
                )
                ordre_categories.append(categorie)
                categories.remove(categorie)
            correspondance = {
                categorie: i
                for i, categorie in enumerate(ordre_categories)
            }

            X_train_traite[colonne] = (
                X_train_traite[colonne].map(correspondance)
            )

            X_test_traite[colonne] = (
                X_test_traite[colonne].map(correspondance).fillna(-1)
            )

            correspondances_ordinal[colonne] = correspondance

    st.session_state["correspondances_ordinal"] = correspondances_ordinal
    #---------------------------------------------------------------
    #            Normalisation des donner
    #----------------------------------------------------------
    # 5. Normalisation des variables numériques

    st.subheader("5. Normalisation des variables numériques")

    colonnes_numeriques = X_train_traite.select_dtypes(
        include=["number"]
    ).columns.tolist()

    methodes_normalisation = {}

    if colonnes_numeriques:

        for colonne in colonnes_numeriques:

            st.write(f"Attribut : {colonne}")

            methode = st.selectbox(
                f"Choisir une méthode de normalisation pour {colonne}",
                [
                    "Aucune normalisation",
                    "Min-Max Scaling",
                    "Standardisation"
                ],
                key=f"normalisation_{colonne}"
            )

            methodes_normalisation[colonne] = methode

    else:
        st.info("Aucune variable numérique à normaliser.")

    st.session_state["methodes_normalisation"] = methodes_normalisation
    # Application de la normalisation

    scalers = {}

    for colonne, methode in methodes_normalisation.items():

        if methode == "Min-Max Scaling":

            scaler = MinMaxScaler()

        elif methode == "Standardisation":

            scaler = StandardScaler()

        else:
            continue

        X_train_traite[[colonne]] = scaler.fit_transform(
            X_train_traite[[colonne]]
        )

        X_test_traite[[colonne]] = scaler.transform(
            X_test_traite[[colonne]]
        )

        scalers[colonne] = scaler

    st.session_state["scalers"] = scalers



    # Sauvegarde dans st.session_state pour la modélisation
    st.session_state["X_train_pretraite"] = X_train_traite
    st.session_state["X_test_pretraite"] = X_test_traite
    st.session_state["y_train_pretraite"] = y_train_traite
    st.session_state["y_test_pretraite"] = y_test
    st.session_state["pretraitement_methode_num"] = methode_numerique
    st.session_state["pretraitement_methodes_outliers"] = methodes_outliers

    st.divider()
    st.success("✅ Prétraitement terminé et sauvegardé ! Ces données sont prêtes pour l'étape **Modélisation et classification**.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("X_train (lignes)", X_train_traite.shape[0])
    c2.metric("X_test (lignes)", X_test_traite.shape[0])
    c3.metric("Attributs", X_train_traite.shape[1])
    c4.metric("Variables cat. à encoder", len(X_train_traite.select_dtypes(exclude=["number"]).columns))


