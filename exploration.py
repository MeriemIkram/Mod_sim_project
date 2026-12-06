
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def exploration_donnees():

    st.title("Exploration et prétraitement des données")

    # Vérifier l'importation
    if "df" not in st.session_state:
        st.warning("Veuillez importer un dataset avant de continuer.")
        return

    # Initialiser une copie de travail
    df_original = st.session_state["df"]

    if st.session_state.get("_exploration_df_id") != id(df_original):
        st.session_state["df_nettoye"] = df_original.copy(deep=True)
        st.session_state["_exploration_df_id"] = id(df_original)

    df = st.session_state["df_nettoye"]

    # --------------------------------------------------
    # 1. AFFICHAGE DES 5 PREMIÈRES LIGNES
    # --------------------------------------------------
    st.header("1. Aperçu du dataset")
    st.dataframe(df.head(5), use_container_width=True)

    # --------------------------------------------------
    # 2. AFFICHAGE DES TYPES
    # --------------------------------------------------
    st.header("2. Types des attributs")

    types = pd.DataFrame({
        "Attribut": df.columns,
        "Type": df.dtypes.astype(str).values,
        "Valeurs uniques": df.nunique(dropna=False).values
    })

    st.dataframe(types, use_container_width=True)

    # --------------------------------------------------
    # 3. AFFICHAGE DES DOUBLONS
    # --------------------------------------------------
    st.header("3. Détection des doublons")

    nombre_doublons = int(df.duplicated().sum())
    st.metric("Nombre de lignes dupliquées", nombre_doublons)

    if nombre_doublons > 0:
        with st.expander("Afficher les lignes dupliquées"):
            st.dataframe(
                df[df.duplicated(keep=False)],
                use_container_width=True
            )
    else:
        st.success("Aucun doublon détecté.")

    # --------------------------------------------------
    # 4. DISTRIBUTION DES VARIABLES NUMÉRIQUES
    # --------------------------------------------------
    st.header("4. Distribution des variables numériques")

    colonnes_numeriques = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if colonnes_numeriques:
        variable = st.selectbox(
            "Choisir une variable numérique",
            colonnes_numeriques,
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

    # --------------------------------------------------
    # 5. DISTRIBUTION DES VALEURS UNIQUES
    # --------------------------------------------------
    st.header("5. Distribution des valeurs uniques")

    colonnes_categorielles = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if colonnes_categorielles:
        variable_cat = st.selectbox(
            "Choisir une variable catégorielle",
            colonnes_categorielles,
            key="cat_variable"
        )

        distribution = (
            df[variable_cat]
            .value_counts(dropna=False)
            .rename_axis("Valeur")
            .reset_index(name="Effectif")
        )

        distribution["Pourcentage (%)"] = (
            distribution["Effectif"] / len(df) * 100
        ).round(2)

        st.dataframe(distribution, use_container_width=True)

        fig, ax = plt.subplots()
        sns.barplot(
            data=distribution,
            x="Valeur",
            y="Effectif",
            ax=ax
        )
        ax.set_title(f"Distribution de {variable_cat}")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Aucune variable catégorielle disponible.")

    # --------------------------------------------------
    # 6. BOXPLOTS ET MATRICE DE CORRELATION
    # --------------------------------------------------
    st.header("6. Boxplots et matrice de corrélation")

    if colonnes_numeriques:

        st.subheader("Boxplots")

        variables_boxplot = st.multiselect(
            "Choisir les variables à afficher",
            colonnes_numeriques,
            default=colonnes_numeriques[:min(3, len(colonnes_numeriques))]
        )

        if variables_boxplot:
            fig, ax = plt.subplots(
                figsize=(10, 5)
            )

            sns.boxplot(
                data=df[variables_boxplot],
                ax=ax
            )

            ax.set_title("Boxplots des variables numériques")
            ax.tick_params(axis="x", rotation=45)

            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Matrice de corrélation")

        if len(colonnes_numeriques) >= 2:
            fig, ax = plt.subplots(figsize=(10, 6))

            sns.heatmap(
                df[colonnes_numeriques].corr(),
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
    else:
        st.info("Aucune variable numérique disponible.")

    # --------------------------------------------------
    # 7. TRAITEMENT SIMPLE SANS FUITE DE DONNEES
    # --------------------------------------------------
    st.header("7. Préparation des données sans fuite")

    st.write(
        "Séparation des données en entraînement et test, "
        "puis imputation et normalisation apprises uniquement "
        "sur les données d'entraînement."
    )

    if len(df.columns) < 2:
        st.warning("Le dataset doit contenir au moins deux attributs.")
    else:
        cible = st.selectbox(
            "Choisir la variable cible à prédire",
            df.columns,
            key="cible_preparation"
        )

        if st.button("Préparer les données", key="preparer_donnees"):

            donnees = df.dropna(subset=[cible]).copy()

            X = donnees.drop(columns=[cible])
            y = donnees[cible]

            if X.empty:
                st.error("Aucun attribut explicatif disponible.")
            else:
                try:
                    # Stratification si les classes le permettent
                    effectifs = y.value_counts()

                    stratification = None

                    if (
                        y.nunique() <= 20
                        and y.nunique() > 1
                        and len(effectifs) > 0
                        and effectifs.min() >= 2
                    ):
                        stratification = y

                    # Séparation AVANT l'imputation et la normalisation
                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=0.2,
                        random_state=42,
                        stratify=stratification
                    )

                    numeriques = X.select_dtypes(
                        include="number"
                    ).columns.tolist()

                    categorielles = X.select_dtypes(
                        exclude="number"
                    ).columns.tolist()

                    transformations = []

                    if numeriques:
                        pipeline_num = Pipeline([
                            ("imputation", SimpleImputer(strategy="median")),
                            ("normalisation", StandardScaler())
                        ])

                        transformations.append(
                            ("numerique", pipeline_num, numeriques)
                        )

                    if categorielles:
                        pipeline_cat = Pipeline([
                            ("imputation", SimpleImputer(strategy="most_frequent")),
                            ("encodage", OneHotEncoder(handle_unknown="ignore"))
                        ])

                        transformations.append(
                            ("categorielle", pipeline_cat, categorielles)
                        )

                    preprocesseur = ColumnTransformer(
                        transformations
                    )

                    # FIT uniquement sur X_train
                    X_train_transforme = preprocesseur.fit_transform(X_train)

                    # TEST : transformation uniquement
                    X_test_transforme = preprocesseur.transform(X_test)

                    noms_variables = preprocesseur.get_feature_names_out()

                    X_train_final = pd.DataFrame(
                        X_train_transforme,
                        columns=noms_variables,
                        index=X_train.index
                    )

                    X_test_final = pd.DataFrame(
                        X_test_transforme,
                        columns=noms_variables,
                        index=X_test.index
                    )

                    # Sauvegarder les résultats
                    st.session_state["X_train"] = X_train_final
                    st.session_state["X_test"] = X_test_final
                    st.session_state["y_train"] = y_train
                    st.session_state["y_test"] = y_test
                    st.session_state["preprocesseur"] = preprocesseur

                    st.success("Préparation terminée sans fuite de données.")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("Lignes d'entraînement", len(X_train_final))

                    with col2:
                        st.metric("Lignes de test", len(X_test_final))

                    st.write("Aperçu des données d'entraînement :")
                    st.dataframe(X_train_final.head())

                except Exception as erreur:
                    st.error(f"Erreur pendant la préparation : {erreur}")

    # --------------------------------------------------
    # 8. SUPPRESSION DES ATTRIBUTS NON SIGNIFICATIFS
    # --------------------------------------------------
    st.header("8. Suppression des attributs non significatifs")

    st.write(
        "Sélectionnez manuellement les attributs que vous jugez "
        "inutiles pour votre analyse."
    )

    colonnes_a_supprimer = st.multiselect(
        "Choisir les attributs à supprimer",
        df.columns.tolist(),
        key="colonnes_supprimer"
    )

    if st.button("Supprimer les attributs", key="supprimer_attributs"):

        if colonnes_a_supprimer:
            df = df.drop(columns=colonnes_a_supprimer)

            st.session_state["df_nettoye"] = df

            # Invalider les anciennes données préparées
            for cle in ["X_train", "X_test", "y_train", "y_test", "preprocesseur"]:
                st.session_state.pop(cle, None)

            st.success("Attributs supprimés avec succès.")
            st.rerun()
        else:
            st.warning("Veuillez sélectionner au moins un attribut.")

    # --------------------------------------------------
    # 9. SUPPRESSION DES DOUBLONS
    # --------------------------------------------------
    st.header("9. Suppression des doublons")

    nombre_doublons = int(df.duplicated().sum())

    st.write(f"Nombre de doublons à supprimer : {nombre_doublons}")

    if st.button("Supprimer les doublons", key="supprimer_doublons"):

        if nombre_doublons > 0:
            df = df.drop_duplicates().reset_index(drop=True)

            st.session_state["df_nettoye"] = df

            for cle in ["X_train", "X_test", "y_train", "y_test", "preprocesseur"]:
                st.session_state.pop(cle, None)

            st.success(
                f"{nombre_doublons} doublon(s) supprimé(s)."
            )
            st.rerun()
        else:
            st.info("Aucun doublon à supprimer.")

    st.divider()

    st.subheader("Dataset après nettoyage")
    st.write(f"Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    st.dataframe(df.head(), use_container_width=True)
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


def exploration_donnees():
    st.title("Exploration des données")

    # ------------------------------------------------------------
    # Vérifier qu'un dataset a été importé
    # ------------------------------------------------------------
    if "df" not in st.session_state:
        st.warning("Veuillez d'abord importer un dataset.")
        return

    # Copie de travail : on ne touche jamais au dataset original.
    # On la recrée seulement si l'utilisateur importe un nouveau fichier.
    if st.session_state.get("_nom_exploration") != st.session_state["nom_fichier"]:
        st.session_state["df_nettoye"] = st.session_state["df"].copy()
        st.session_state["_nom_exploration"] = st.session_state["nom_fichier"]

    df = st.session_state["df_nettoye"]

    # ------------------------------------------------------------
    # 1. Affichage des 5 premières lignes  ->  df.head()
    # ------------------------------------------------------------
    st.header("1. Affichage des 5 premières lignes")
    st.dataframe(df.head())
    st.write("Dimensions :", df.shape[0], "lignes ×", df.shape[1], "colonnes")

    # ------------------------------------------------------------
    # 2. Affichage des types  ->  df.dtypes, df.info(), isnull().sum()
    # ------------------------------------------------------------
    st.header("2. Affichage des types des attributs")
    types = pd.DataFrame({
        "Attribut": df.columns,
        "Type": df.dtypes.astype(str).values,
        "Valeurs manquantes": df.isnull().sum().values,
        "Valeurs uniques": df.nunique().values
    })
    st.dataframe(types)

    # ------------------------------------------------------------
    # 3. Affichage des doublons  ->  df.duplicated()
    # ------------------------------------------------------------
    st.header("3. Affichage des doublons")
    nb_doublons = int(df.duplicated().sum())
    st.write("Nombre de lignes dupliquées :", nb_doublons)
    if nb_doublons > 0:
        st.dataframe(df[df.duplicated(keep=False)])
    else:
        st.success("Aucun doublon détecté.")

    # ------------------------------------------------------------
    # 4. Distribution des valeurs numériques  ->  df.describe(), histogramme
    # ------------------------------------------------------------
    st.header("4. Distribution des valeurs numériques")
    colonnes_num = df.select_dtypes(include="number").columns.tolist()

    if colonnes_num:
        st.write("Statistiques descriptives :")
        st.dataframe(df[colonnes_num].describe())

        var_num = st.selectbox("Choisir une variable numérique",
                               colonnes_num, key="var_num")
        fig, ax = plt.subplots()
        sns.histplot(df[var_num].dropna(), kde=True, ax=ax)
        ax.set_title("Distribution de " + var_num)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Aucune variable numérique.")

    # ------------------------------------------------------------
    # 5. Distribution des valeurs uniques  ->  value_counts()
    # ------------------------------------------------------------
    st.header("5. Distribution des valeurs uniques")
    colonnes_cat = df.select_dtypes(exclude="number").columns.tolist()

    if colonnes_cat:
        var_cat = st.selectbox("Choisir une variable catégorielle",
                               colonnes_cat, key="var_cat")
        effectifs = df[var_cat].value_counts()
        st.dataframe(effectifs)

        fig, ax = plt.subplots()
        effectifs.plot(kind="bar", ax=ax)
        ax.set_title("Distribution de " + var_cat)
        ax.set_ylabel("Effectif")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Aucune variable catégorielle.")

    # ------------------------------------------------------------
    # 6. Boxplots et matrice de corrélation  ->  boxplot, df.corr()
    # ------------------------------------------------------------
    st.header("6. Boxplots et matrice de corrélation")

    if colonnes_num:
        st.subheader("Boxplots")
        choix = st.multiselect("Choisir les variables",
                               colonnes_num,
                               default=colonnes_num[:3],
                               key="choix_boxplot")
        if choix:
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.boxplot(data=df[choix], ax=ax)
            ax.set_title("Boxplots")
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Matrice de corrélation")
        if len(colonnes_num) >= 2:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(df[colonnes_num].corr(), annot=True,
                        cmap="coolwarm", fmt=".2f", ax=ax)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Il faut au moins 2 variables numériques.")
    else:
        st.info("Aucune variable numérique.")

    # ------------------------------------------------------------
    # 7. Traitement simple sans fuite de données
    #    Train/Test split AVANT, puis SimpleImputer : fit sur Train, transform sur Test
    # ------------------------------------------------------------
    st.header("7. Traitement simple sans fuite de données")
    st.write("Séparation Train 80 % / Test 20 %, puis remplacement des valeurs "
             "manquantes : les valeurs (médiane / mode) sont calculées "
             "uniquement sur Train.")

    cible = st.selectbox("Choisir la variable cible", df.columns, key="cible")

    if st.button("Appliquer le traitement", key="btn_traitement"):
        data = df.dropna(subset=[cible])      # on ne peut pas imputer la cible
        X = data.drop(columns=[cible])
        y = data[cible]

        # 1) Séparation AVANT tout traitement
        # stratify seulement si la cible est une classe avec assez d'exemples
        stratif = None
        if 1 < y.nunique() <= 20 and y.value_counts().min() >= 2:
            stratif = y

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratif)

        # 2) Imputation : fit sur Train, transform sur Test
        num = X.select_dtypes(include="number").columns
        cat = X.select_dtypes(exclude="number").columns

        if len(num) > 0:
            imp_num = SimpleImputer(strategy="median")
            X_train[num] = imp_num.fit_transform(X_train[num])
            X_test[num] = imp_num.transform(X_test[num])

        if len(cat) > 0:
            imp_cat = SimpleImputer(strategy="most_frequent")
            X_train[cat] = imp_cat.fit_transform(X_train[cat])
            X_test[cat] = imp_cat.transform(X_test[cat])

        st.session_state["X_train"] = X_train
        st.session_state["X_test"] = X_test
        st.session_state["y_train"] = y_train
        st.session_state["y_test"] = y_test

        st.success("Traitement terminé sans fuite de données.")
        st.write("Train :", X_train.shape, "| Test :", X_test.shape)
        st.write("Valeurs manquantes restantes (Train) :",
                 int(X_train.isnull().sum().sum()))
        st.dataframe(X_train.head())

    # ------------------------------------------------------------
    # 8. Suppression des attributs non significatifs  ->  df.drop(columns=...)
    # ------------------------------------------------------------
    st.header("8. Suppression des attributs non significatifs")
    a_supprimer = st.multiselect("Choisir les attributs à supprimer",
                                 df.columns.tolist(), key="a_supprimer")

    if st.button("Supprimer les attributs", key="btn_drop_cols"):
        if a_supprimer:
            st.session_state["df_nettoye"] = df.drop(columns=a_supprimer)
            # les anciennes données Train/Test ne sont plus valables
            for cle in ["X_train", "X_test", "y_train", "y_test"]:
                st.session_state.pop(cle, None)
            st.rerun()
        else:
            st.warning("Sélectionnez au moins un attribut.")

    # ------------------------------------------------------------
    # 9. Suppression des doublons  ->  df.drop_duplicates()
    # ------------------------------------------------------------
    st.header("9. Suppression des doublons")
    st.write("Nombre de doublons :", nb_doublons)

    if st.button("Supprimer les doublons", key="btn_drop_dup"):
        if nb_doublons > 0:
            st.session_state["df_nettoye"] = df.drop_duplicates().reset_index(drop=True)
            for cle in ["X_train", "X_test", "y_train", "y_test"]:
                st.session_state.pop(cle, None)
            st.rerun()
        else:
            st.info("Aucun doublon à supprimer.")

    st.divider()
    st.subheader("Dataset après nettoyage")
    st.write("Dimensions :", df.shape[0], "lignes ×", df.shape[1], "colonnes")
    st.dataframe(df.head())