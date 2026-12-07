import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split

def afficher_page():
    st.title("Prétraitement des données")

    if "df" not in st.session_state:
        st.warning("Veuillez d'abord importer un jeu de données.")
        return

    df = st.session_state["df"]
    st.success("Jeu de données récupéré avec succès !")