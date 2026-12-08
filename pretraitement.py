
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split

def pretraitement_donnees():
    st.title("Prétraitement des données")

    if "df" not in st.session_state:
        st.warning("Veuillez d'abord importer un jeu de données.")
        return

    df = st.session_state["df"]
    st.success("Jeu de données récupéré avec succès !")

    colonne_cible = st.selectbox(
        "Sélectionnez l'attribut cible (Target)",
        df.columns
    )

    X = df.drop(columns=[colonne_cible])
    y = df[colonne_cible]

    nombre_manquants = y.isna().sum()
    pourcentage_manquants = (nombre_manquants / len(y)) * 100

    st.write("Nombre de valeurs manquantes :", nombre_manquants)
    st.write("Pourcentage de valeurs manquantes :", round(pourcentage_manquants, 2), "%")
    st.write("Type de la variable cible :", y.dtype)
    st.write("Nombre de valeurs différentes :", y.nunique())

    pourcentage_test = st.slider(
        "Pourcentage des données pour le test",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    if st.button("Effectuer la séparation"):

        # Supprimer les lignes dont la cible est manquante
        df = df.dropna(subset=[colonne_cible])

        X = df.drop(columns=[colonne_cible])
        y = df[colonne_cible]

        # Vérifier si la cible est catégorielle
        if y.dtype == "object" or y.dtype.name == "category":
            stratification = y
        else:
            stratification = None

    # Séparation des données
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=pourcentage_test / 100,
            random_state=42,
            stratify=stratification
        )

        st.session_state["X_train"] = X_train
        st.session_state["X_test"] = X_test
        st.session_state["y_train"] = y_train
        st.session_state["y_test"] = y_test

    # Vérifier si la séparation a déjà été effectuée
    if "X_train" in st.session_state:

        X_train = st.session_state["X_train"]
        X_test = st.session_state["X_test"]

        y_train = st.session_state["y_train"]
        y_test = st.session_state["y_test"]
        
        st.success("Séparation effectuée avec succès !")

        st.subheader("Répartition des classes")

        col1, col2 = st.columns(2)

        with col1:
            st.write("Ensemble d'entraînement")
            st.write(y_train.value_counts(normalize=True) * 100)

        with col2:
            st.write("Ensemble de test")
            st.write(y_test.value_counts(normalize=True) * 100)

        st.subheader("Dimensions des ensembles")

        col1, col2 = st.columns(2)

        col1.metric("Données d'entraînement", len(X_train))
        col2.metric("Données de test", len(X_test))

        st.write("X_train :", X_train.shape)
        st.write("X_test :", X_test.shape)
        st.write("y_train :", y_train.shape)
        st.write("y_test :", y_test.shape)

        #tretment des valeurs manquant
        st.subheader("Valeurs manquantes dans les variables explicatives")
        st.write(X_train.isna().sum())

        # Identifier les colonnes numériques
        colonnes_numeriques = X_train.select_dtypes(include=["number"]).columns

        # Identifier les colonnes catégorielles
        colonnes_categorielles = X_train.select_dtypes(exclude=["number"]).columns

        st.write("Colonnes numériques :", list(colonnes_numeriques))
        st.write("Colonnes catégorielles :", list(colonnes_categorielles))

        st.subheader("Traitement des valeurs manquantes numériques")

        methode_numerique = st.radio(
            "Choisissez la méthode de remplacement :",
            ["Moyenne", "Médiane"]
        )

        if methode_numerique == "Moyenne":
            st.write("Méthode sélectionnée : Moyenne")
            valeurs_remplacement = X_train[colonnes_numeriques].mean()

        else:
            st.write("Méthode sélectionnée : Médiane")
            valeurs_remplacement = X_train[colonnes_numeriques].median()

        st.write("Valeurs calculées pour le remplacement :")
        st.write(valeurs_remplacement)

        # Remplacer les valeurs manquantes dans Train
        X_train[colonnes_numeriques] = X_train[colonnes_numeriques].fillna(valeurs_remplacement)

        # Remplacer les valeurs manquantes dans Test avec les mêmes valeurs
        X_test[colonnes_numeriques] = X_test[colonnes_numeriques].fillna(valeurs_remplacement)

        st.success("Les valeurs manquantes numériques ont été traitées !")

        st.write("Valeurs manquantes restantes dans Train :")
        st.write(X_train[colonnes_numeriques].isna().sum())

        st.write("Valeurs manquantes restantes dans Test :")
        st.write(X_test[colonnes_numeriques].isna().sum())

        st.subheader("Traitement des valeurs manquantes catégorielles")

        valeurs_remplacement_cat = X_train[colonnes_categorielles].mode()

        choix_modes = {}

        for colonne in colonnes_categorielles:

            modes = valeurs_remplacement_cat[colonne].dropna().tolist()

            if len(modes) == 1:
                choix_modes[colonne] = modes[0]
                st.write(f"{colonne} : Mode unique = {modes[0]}")

            elif len(modes) > 1:
                st.write(f"{colonne} possède plusieurs modes :")

            choix_modes[colonne] = st.selectbox(
                f"Choisissez le mode pour {colonne} :",
                modes,
                key=f"mode_{colonne}"
            )
        # Remplacer les valeurs manquantes dans Train
        X_train[colonnes_categorielles] = X_train[colonnes_categorielles].fillna(choix_modes)

        # Remplacer les valeurs manquantes dans Test avec les mêmes modes
        X_test[colonnes_categorielles] = X_test[colonnes_categorielles].fillna(choix_modes)

        st.success("Les valeurs manquantes catégorielles ont été traitées !")

        st.subheader("Vérification après traitement")

        col1, col2 = st.columns(2)

        with col1:
            st.write("Valeurs manquantes dans Train :")
            st.write(X_train.isna().sum())

        with col2:
            st.write("Valeurs manquantes dans Test :")
            st.write(X_test.isna().sum())

        st.write("Total des valeurs manquantes dans Train :", X_train.isna().sum().sum())
        st.write("Total des valeurs manquantes dans Test :", X_test.isna().sum().sum())

        #trtment des outlirs
        st.subheader("Détection des valeurs aberrantes (Outliers)")
        X_train_traite = X_train.copy()
        X_test_traite = X_test.copy()
        y_train_traite = y_train.copy()

        resultats_outliers = {}

        for colonne in colonnes_numeriques:

            Q1 = X_train[colonne].quantile(0.25)
            Q3 = X_train[colonne].quantile(0.75)

            IQR = Q3 - Q1

            borne_inf = Q1 - 1.5 * IQR
            borne_sup = Q3 + 1.5 * IQR

            nombre_outliers = (
                (X_train[colonne] < borne_inf) |
                (X_train[colonne] > borne_sup)
            ).sum()

            resultats_outliers[colonne] = {
                "Borne inférieure": borne_inf,
                "Borne supérieure": borne_sup,
                "Nombre d'Outliers": nombre_outliers
            }
        df_outliers = pd.DataFrame.from_dict(resultats_outliers, orient="index")

        st.write("Résultats de la détection :")
        st.dataframe(df_outliers)

        st.subheader("Traitement des valeurs aberrantes")

        methodes_outliers = {}

        for colonne in colonnes_numeriques:
            methode = st.selectbox(
            f"Choisissez une méthode pour {colonne} :",
            ["Aucun traitement", "Remplacement par les bornes IQR", "Capping par percentiles", "Suppression"],
            key=f"outlier_{colonne}"
        )

            methodes_outliers[colonne] = methode

        X_train_traite = X_train.copy()
        X_test_traite = X_test.copy()

        for colonne in colonnes_numeriques:
            if methodes_outliers[colonne] == "Aucun traitement":
                st.write(f"{colonne} : aucun traitement appliqué.")
            elif methodes_outliers[colonne] == "Remplacement par les bornes IQR":

                Q1 = X_train[colonne].quantile(0.25)
                Q3 = X_train[colonne].quantile(0.75)

                IQR = Q3 - Q1

                borne_inf = Q1 - 1.5 * IQR
                borne_sup = Q3 + 1.5 * IQR

                X_train_traite[colonne] = X_train_traite[colonne].clip(borne_inf, borne_sup)
                X_test_traite[colonne] = X_test_traite[colonne].clip(borne_inf, borne_sup)

            elif methodes_outliers[colonne] == "Capping par percentiles":

                pourcentage_inf = st.number_input(
                    f"Pourcentage de la borne inférieure pour {colonne} :",
                    min_value=0.0,
                    max_value=49.0,
                    value=1.0,
                    step=0.5,
                    key=f"borne_inf_{colonne}"
                )
                pourcentage_sup = st.number_input(
                    f"Pourcentage de la borne supérieure pour {colonne} :",
                    min_value=51.0,
                    max_value=100.0,
                    value=99.0,
                    step=0.5,
                    key=f"borne_sup_{colonne}"
                )
                borne_inf = X_train[colonne].quantile(pourcentage_inf / 100)
                borne_sup = X_train[colonne].quantile(pourcentage_sup / 100)

                X_train_traite[colonne] = X_train_traite[colonne].clip(borne_inf, borne_sup)
                X_test_traite[colonne] = X_test_traite[colonne].clip(borne_inf, borne_sup)

            elif methodes_outliers[colonne] == "Suppression":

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
                    lignes_a_garder = (
                    (X_train_traite[colonne] >= borne_inf) &
                    (X_train_traite[colonne] <= borne_sup)
                    )
                        
                nombre_supprime = (~lignes_a_garder).sum()

                st.write(
                f"Pour {colonne} : {nombre_supprime} ligne(s) supprimée(s)."
                )
                X_train_traite = X_train_traite.loc[lignes_a_garder]
                y_train_traite = y_train_traite.loc[X_train_traite.index]
        st.session_state["X_train_pretraite"] = X_train_traite
        st.session_state["X_test_pretraite"] = X_test_traite
        st.session_state["y_train_pretraite"] = y_train_traite
        st.session_state["y_test_pretraite"] = y_test

        st.success("Prétraitement des données terminé et sauvegardé !")

        st.subheader("Dimensions des données après prétraitement")

        st.write("X_train :", X_train_traite.shape)
        st.write("X_test :", X_test_traite.shape)
        st.write("y_train :", y_train_traite.shape)
        st.write("y_test :", y_test.shape)

        st.subheader("Vérification des outliers après traitement")

        resultats_finaux = {}

        for colonne in colonnes_numeriques:

            borne_inf = resultats_outliers[colonne]["Borne inférieure"]
            borne_sup = resultats_outliers[colonne]["Borne supérieure"]

            nombre_outliers = (
                (X_train_traite[colonne] < borne_inf) |
                (X_train_traite[colonne] > borne_sup)
            ).sum()

            resultats_finaux[colonne] = nombre_outliers

        st.write("Nombre d'outliers restants par attribut :")
        st.write(pd.Series(resultats_finaux))

        #encodage
        st.subheader("Encodage des attributs catégoriels")

        colonnes_categorielles = X_train_traite.select_dtypes(
            exclude=["number"]
        ).columns.tolist()

        st.write("Attributs catégoriels détectés :")
        st.write(colonnes_categorielles)