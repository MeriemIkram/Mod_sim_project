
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