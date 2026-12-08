import streamlit as st
import base64
from pathlib import Path
from importation import importation_fichie as importation
from exploration import exploration_donnees
from modelisation_classification import modelisation_classification
from pretraitement import pretraitement_donnees

st.set_page_config(
    page_title="Projet_DATA-MINIG",
    page_icon="📊",
    layout="wide"
)
#----------------------------------------------------------------
image_path = Path("picture/1.png")
with open(image_path, "rb") as image_file:
    encoded_image = base64.b64encode(image_file.read()).decode()

st.markdown(
    f"""
    <style>
    /* Arrière-plan principal */
    .stApp {{
        background-image: linear-gradient(
            rgba(0, 15, 40, 0.55),
            rgba(0, 15, 40, 0.55)
        ), url("data:image/png;base64,{encoded_image}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        
    }}

    /* Barre supérieure */
    [data-testid="stHeader"] {{
        background: transparent;
    }}

    /* Menu latéral */
    [data-testid="stSidebar"] {{
         background: rgba(0, 5, 25, 0.80);
    }}

    /* Barre des options */
    [data-testid="stToolbar"] {{
        background: transparent;
    }}

    /* Texte du menu latéral */
    [data-testid="stSidebar"] * {{
        color: white;
    }}

    </style>
    """,
    unsafe_allow_html=True
)

#-----------------------------------------------
st.title("DATA MINIG - Project")
st.write("Application de prétraitement et de classification des données.")
st.success("Bienvenue dans notre application ")

# le menu
st.sidebar.title("")
page = st.sidebar.radio(
    "Navigateur",
    ["Accueil",
    "Importation des données",
    "Exploration des données",
    "Prétraitement des données",
    "Modélisation et classification",
    "Évaluation des modèles",
    "Prédiction sur de nouvelles données"]
)
if page == "Importation des données":
    importation()
elif page == "Exploration des données":
    exploration_donnees()
elif page == "Modélisation et classification":
    modelisation_classification()
elif page == "Prétraitement des données":
    pretraitement_donnees()
