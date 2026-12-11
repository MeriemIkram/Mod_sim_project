import streamlit as st
import pandas as pd
import arff


def importation_fichie():
    st.title("📥 Importation des données")
    st.caption("Chargez votre jeu de données depuis un fichier CSV, Excel (.xlsx) ou ARFF.")

    fichier = st.file_uploader(
        "Choisissez votre fichier",
        type=["csv", "xlsx", "arff"]
    )

    if fichier is not None:
        # Pour les fichiers CSV
        if fichier.name.endswith(".csv"):
            df = pd.read_csv(fichier)
        # Pour les fichiers Excel
        elif fichier.name.endswith(".xlsx"):
            df = pd.read_excel(fichier)
        # Pour les fichiers ARFF
        elif fichier.name.endswith(".arff"):
            contenu = arff.load(fichier)
            df = pd.DataFrame(
                contenu["data"],
                columns=[attribut[0] for attribut in contenu["attributes"]]
            )
        else:
            st.error("Format non pris en charge. Veuillez choisir un fichier CSV, Excel ou ARFF.")
            return

        st.session_state["df"] = df
        st.session_state["nom_fichier"] = fichier.name
        st.success(f"Dataset **{fichier.name}** chargé avec succès !")

    if "df" in st.session_state:
        df = st.session_state["df"]
        nom = st.session_state.get("nom_fichier", "Dataset")

        st.subheader(f"Aperçu : {nom}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Lignes", f"{df.shape[0]:,}")
        c2.metric("Colonnes", f"{df.shape[1]:,}")
        c3.metric("Valeurs manquantes", f"{int(df.isna().sum().sum()):,}")

        st.dataframe(df.head(10), use_container_width=True)
