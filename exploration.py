
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io


def exploration_donnees():

        st.title("Exploration et visualisation des données")

        # Vérifier l'importation
        if "df" not in st.session_state:
            st.warning("Veuillez importer un dataset avant de continuer.")
            return

        df = st.session_state["df"]

        colonnes_num = df.select_dtypes(
        include="number"
        ).columns.tolist()

        colonnes_cat = df.select_dtypes(
        include=["object", "category", "bool"]
        ).columns.tolist()

        # --------------------------------------------------
        # 1. APERÇU DU DATASET
        # --------------------------------------------------
        st.header("1. Aperçu du dataset")

        st.subheader("Premières lignes")
        st.dataframe(df.head(5), use_container_width=True)

        st.subheader("Dimensions du dataset")

        col1, col2 = st.columns(2)
        col1.metric("Nombre de lignes", df.shape[0])
        col2.metric("Nombre de colonnes", df.shape[1])

        # --------------------------------------------------
        # 2. INFORMATIONS SUR LES ATTRIBUTS
        # --------------------------------------------------
        st.header("2. Informations sur les attributs")

        buffer = io.StringIO()
        df.info(buf=buffer)

        with st.expander("Informations générales du dataset"):
            st.text(buffer.getvalue())

        types = pd.DataFrame({
            "Attribut": df.columns,
            "Type": df.dtypes.astype(str).values,
            "Valeurs manquantes": df.isna().sum().values,
            "Valeurs uniques": df.nunique(dropna=True).values
        })

        st.dataframe(types, use_container_width=True)
        #==========================================================
        #      changment se type
        #=======================================================
        st.write("Attributs numériques :", colonnes_num)
        st.write("Attributs catégoriels :", colonnes_cat)



        st.subheader("3. Correction des types de données")

        modifier_types = st.radio(
            "Souhaitez-vous modifier le type d'un ou plusieurs attributs ?",
            ["Non", "Oui"],
            horizontal=True,
            key="modifier_types"
        )
        
        if modifier_types == "Oui":

            attributs_selectionnes = st.multiselect(
                "Sélectionnez les attributs dont vous souhaitez modifier le type :",
                df.columns.tolist(),
                key="attributs_selectionnes"
            )

            for colonne in attributs_selectionnes:

                st.write(f"Modification du type de : **{colonne}**")

                nouveau_type = st.selectbox(
                    f"Choisir le nouveau type pour {colonne}",
                    ["Conserver le type actuel", "int", "float", "str", "category"],
                    key=f"type_{colonne}"
                )
            
            if st.button("Appliquer les modifications", type="primary"):

                df_modifie = df.copy()
                erreurs = []

                for colonne in attributs_selectionnes:

                    nouveau_type = st.session_state[f"type_{colonne}"]

                    try:
                        if nouveau_type == "int":
                            df_modifie[colonne] = (
                                df_modifie[colonne]
                                .astype(str)
                                .str.replace('"', '', regex=False)
                                .str.replace("'", '', regex=False)
                                .astype(int)
                            )

                        elif nouveau_type == "float":
                            df_modifie[colonne] = (
                                df_modifie[colonne]
                                .astype(str)
                                .str.replace('"', '', regex=False)
                                .str.replace("'", '', regex=False)
                                .astype(float)
                            )

                        elif nouveau_type == "str":
                            df_modifie[colonne] = df_modifie[colonne].astype(str)

                        elif nouveau_type == "category":
                            df_modifie[colonne] = df_modifie[colonne].astype("category")

                    except (ValueError, TypeError) as e:
                        erreurs.append(f"{colonne} : {e}")

                if erreurs:
                    for erreur in erreurs:
                        st.error(f"Conversion impossible — {erreur}")

                else:
                    st.session_state["df"] = df_modifie
                    st.success("Les types de données ont été modifiés et sauvegardés avec succès !")
                    st.rerun()


        colonnes_categorielles = df.select_dtypes(
        include=["object", "category"]
        ).columns

        for colonne in colonnes_categorielles:
            df[colonne] = df[colonne].apply(
                lambda x: x.strip().lower() if isinstance(x, str) else x
            )

        st.session_state["df"] = df
        #=====================================================
        #   le supprsion des doblen
        #====================================================

        st.subheader("4. Détection et suppression des doublons")

        nombre_doublons = int(df.duplicated().sum())

        if nombre_doublons == 0:
            st.success("Votre dataset ne contient aucun doublon. Vous pouvez continuer.")

        else:
            st.warning(
                f"Votre dataset contient {nombre_doublons} doublon(s). "
                "Vous devez les supprimer avant de continuer."
            )

            if st.button("Supprimer les doublons", type="primary"):
                df = df.drop_duplicates().copy()

                st.session_state["df"] = df
                st.success("Les doublons ont été supprimés avec succès !")

                st.write("Dimensions du dataset après suppression :", df.shape)

                st.rerun()

        colonnes_num = df.select_dtypes(
            include="number"
            ).columns.tolist()

        colonnes_cat = df.select_dtypes(
            include=["object", "category", "bool"]
            ).columns.tolist()



        # --------------------------------------------------
        # 3. STATISTIQUES DESCRIPTIVES
        # --------------------------------------------------
        st.header("5. Statistiques descriptives")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        # Diagnostic des valeurs manquantes et doublons
        st.subheader("Valeurs manquantes et doublons")

        col1, col2 = st.columns(2)

        col1.metric(
            "Valeurs manquantes",
            int(df.isna().sum().sum())
        )

        col2.metric(
            "Lignes dupliquées",
            int(df.duplicated().sum())
        )

        # --------------------------------------------------
        # 4. VISUALISATION DES DONNEES
        # --------------------------------------------------
        # Histogrammes
        st.subheader("6.1 Histogrammes")

        if colonnes_num:

            variable = st.selectbox(
                "Choisir une variable numérique",
                colonnes_num,
                key="hist_variable"
            )

            fig, ax = plt.subplots()

            sns.histplot(
                df[variable].dropna(),
                kde=True,
                ax=ax
            )

            ax.set_title(f"Distribution de {variable}")
            ax.set_xlabel(variable)

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info("Aucune variable numérique disponible.")

        # Diagrammes en barres
        st.subheader("6.2 Distribution des variables catégorielles")

        if colonnes_cat:

            variable_cat = st.selectbox(
                "Choisir une variable catégorielle",
                colonnes_cat,
                key="cat_variable"
            )

            effectifs = df[variable_cat].value_counts(
                dropna=False
            )

            st.dataframe(
                effectifs.rename("Effectif"),
                use_container_width=True
            )

            fig, ax = plt.subplots()

            effectifs.plot(kind="bar", ax=ax)

            ax.set_title(f"Distribution de {variable_cat}")
            ax.set_ylabel("Effectif")
            ax.tick_params(axis="x", rotation=45)

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info("Aucune variable catégorielle disponible.")

        # Boxplots
        st.subheader("6.3 Boxplots")

        if colonnes_num:

            choix = st.multiselect(
                "Choisir les variables numériques",
                colonnes_num,
                default=colonnes_num[:min(3, len(colonnes_num))],
                key="choix_boxplot"
            )

            if choix:

                fig, ax = plt.subplots(figsize=(10, 5))

                sns.boxplot(
                    data=df[choix],
                    ax=ax
                )

                ax.set_title("Boxplots des variables numériques")

                st.pyplot(fig)
                plt.close(fig)

        # Matrice de corrélation
        st.subheader("6.4 Matrice de corrélation")

        if len(colonnes_num) >= 2:

            fig, ax = plt.subplots(figsize=(10, 6))

            sns.heatmap(
                df[colonnes_num].corr(),
                annot=True,
                cmap="coolwarm",
                fmt=".2f",
                ax=ax
            )

            ax.set_title("Matrice de corrélation")

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info("Il faut au moins deux variables numériques.")
