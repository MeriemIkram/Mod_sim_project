import streamlit as st
import pandas as pd
import arff

def importation_fichie():
    st.title("Importation des données")

    st.write(
        "Importez votre dataset  depuis un fichier CSV, Excel ou ARFF."
    )
    fichier = st.file_uploader(            #cree un bouton 
        "Choisissez votre fichier",
        type=["csv", "xlsx", "arff"]
    )
    if fichier is not None:     #le fichie a ete bien selectionne
       st.success(f"Fichier sélectionné : {fichier.name}")  # message de confirmation 
       
       #pour les fichie csv
       if fichier.name.endswith(".csv"):
          df = pd.read_csv(fichier)  #verification si le fichoe est de type csv 
          
        #pour les fichie xlsx  
       elif fichier.name.endswith(".xlsx"):
           df = pd.read_excel(fichier)  #verification si le fichoe est de type xlsx 
       
        #poue les fichies ARFF  
       elif fichier.name.endswith(".arff"):
           contenu = arff.load(fichier) #lit le fichie de form arff
           df = pd.DataFrame(            #tronsformer les donnee en tableau pandas 
               contenu["data"],         #recuprer les lignes des donnee
               columns=[attribut[0] for attribut in contenu["attributes"]]  #recuprer les noms des colonnes
           )

        # dans le cas ou l'utlisateur fait entrer un fichie pas de ces type
       else:
         st.error("Format non pris en charge. Veuillez choisir un fichier CSV, Excel ou ARFF.")
         return

       st.write("Aperçu du dataset :")
       st.dataframe(df.head())
       st.session_state["df"] = df
       st.session_state["nom_fichier"] = fichier.name
       st.success("DataSet chargé avec succès !")
    