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

    colonne_cible = st.selectbox(       #demander à l'utilisateur de choisir la variable cible y
    "Sélectionnez l'attribut cible (Target)",
    df.columns
    )
    X = df.drop(columns=[colonne_cible])
    y = df[colonne_cible]
    st.write("Nombre de valeurs manquantes dans la cible :", y.isna().sum())
    st.write("Valeurs manquantes par colonne :", df.isna().sum())

    pourcentage_test = st.slider(    #permettre à l'utilisateur de choisir le pourcentage des données réservé au test
    "Pourcentage des données pour le test",
    min_value=10,
    max_value=40,
    value=20,
    step=5
    )

    if st.button("Effectuer la séparation"):    #séparation des données et crée les quatre variables
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=pourcentage_test / 100,
            random_state=42
        )  

        st.subheader("Répartition des classes")

        col1, col2 = st.columns(2)

        with col1:
            st.write("Ensemble d'entraînement")
            st.write(y_train.value_counts(normalize=True) * 100)

        with col2:
            st.write("Ensemble de test")
            st.write(y_test.value_counts(normalize=True) * 100)
    

    st.success("Séparation effectuée avec succès !")

    col1, col2 = st.columns(2)

    col1.metric("Données d'entraînement", len(X_train))
    col2.metric("Données de test", len(X_test))
    st.write("Dimensions des ensembles :")

    st.write("X_train :", X_train.shape)
    st.write("X_test :", X_test.shape)
    st.write("y_train :", y_train.shape)
    st.write("y_test :", y_test.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=pourcentage_test / 100,
        random_state=42,
        stratify=y  #cherche à conserver approximativement les proportions des classes dans Train et Test
    )



    
