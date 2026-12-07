import time
import streamlit as st                      # interface web
import pandas as pd                         # manipulation des données (DataFrame)
import numpy as np                          # calculs numériques
import matplotlib.pyplot as plt             # graphiques
import seaborn as sns                       # graphiques statistiques

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import (train_test_split, GridSearchCV, StratifiedKFold,
                                     RepeatedStratifiedKFold, cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)

KNN = "KNN"
NB = "Naïve Bayes"
C45_NOM = "Arbre de décision C4.5"
CART_NOM = "Arbre de décision CART"
ALGOS = [KNN, NB, C45_NOM, CART_NOM]
CLES = {KNN: "knn", NB: "nb", C45_NOM: "c45", CART_NOM: "cart"}      # clés uniques des widgets



def _entropie_lignes(counts):
    tot = counts.sum(axis=1, keepdims=True)
    p = counts / np.where(tot == 0, 1, tot)
    return -np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0).sum(axis=1)


class C45(ClassifierMixin, BaseEstimator):
    def __init__(self, max_depth=5, min_leaf=5):
        self.max_depth = max_depth
        self.min_leaf = min_leaf

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        self.n_features_in_ = X.shape[1]
        self.tree_ = self._grow(X, yi, 0)
        return self

    def _coupures(self, X, y):
        k, n = len(self.classes_), len(y)
        Y = np.eye(k)[y]
        total = Y.sum(axis=0)
        base = _entropie_lignes(total[None, :])[0]
        G, R, F, T = [], [], [], []
        for j in range(X.shape[1]):
            ordre = np.argsort(X[:, j], kind="mergesort")
            xs = X[ordre, j]
            cum = np.cumsum(Y[ordre], axis=0)
            idx = np.where(xs[:-1] < xs[1:])[0]
            if len(idx) == 0:
                continue
            nl = idx + 1
            ok = (nl >= self.min_leaf) & (n - nl >= self.min_leaf)
            idx, nl = idx[ok], nl[ok]
            if len(idx) == 0:
                continue
            cl = cum[idx]
            cr = total - cl
            gain = base - (nl / n) * _entropie_lignes(cl) - ((n - nl) / n) * _entropie_lignes(cr)
            pl = nl / n
            split_info = -(pl * np.log2(pl) + (1 - pl) * np.log2(1 - pl))
            G.append(gain)
            R.append(gain / split_info)
            F.append(np.full(len(idx), j))
            T.append((xs[idx] + xs[idx + 1]) / 2)
        if not G:
            return None
        return np.concatenate(G), np.concatenate(R), np.concatenate(F), np.concatenate(T)

    def _grow(self, X, y, depth):
        compte = np.bincount(y, minlength=len(self.classes_))
        feuille = {"leaf": True, "pred": int(compte.argmax()), "proba": compte / compte.sum()}
        if (self.max_depth is not None and depth >= self.max_depth) \
                or len(np.unique(y)) == 1 or len(y) < 2 * self.min_leaf:
            return feuille
        c = self._coupures(X, y)
        if c is None:
            return feuille
        gain, gr, feat, seuil = c
        valides = (gain >= gain.mean() - 1e-12) & (gain > 0)      
        if not valides.any():
            return feuille
        i = np.argmax(np.where(valides, gr, -np.inf))              
        j, t = int(feat[i]), float(seuil[i])
        m = X[:, j] <= t
        return {"leaf": False, "j": j, "t": t,
                "l": self._grow(X[m], y[m], depth + 1),
                "r": self._grow(X[~m], y[~m], depth + 1)}

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        sortie = []
        for x in X:
            nd = self.tree_
            while not nd["leaf"]:
                nd = nd["l"] if x[nd["j"]] <= nd["t"] else nd["r"]
            sortie.append(self.classes_[nd["pred"]])
        return np.array(sortie)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        sortie = []
        for x in X:
            nd = self.tree_
            while not nd["leaf"]:
                nd = nd["l"] if x[nd["j"]] <= nd["t"] else nd["r"]
            sortie.append(nd["proba"])
        return np.array(sortie)


def regles_c45(noeud, noms_vars, noms_classes, classes_int, niveau=0, max_niveau=4):
    """Convertit l'arbre C4.5 en règles texte lisibles."""
    pad = "    " * niveau
    if noeud["leaf"]:
        return f"{pad}→ classe : {noms_classes[int(classes_int[noeud['pred']])]}\n"
    if niveau >= max_niveau:
        return f"{pad}… (sous-arbre masqué)\n"
    v, t = noms_vars[noeud["j"]], noeud["t"]
    return (f"{pad}si {v} <= {t:.4g} :\n"
            + regles_c45(noeud["l"], noms_vars, noms_classes, classes_int, niveau + 1, max_niveau)
            + f"{pad}sinon ({v} > {t:.4g}) :\n"
            + regles_c45(noeud["r"], noms_vars, noms_classes, classes_int, niveau + 1, max_niveau))

#  Outils : prétraitement, construction des modèles, grilles

def construire_preprocesseur(X, standardiser):
    """Imputation + encodage One-Hot des variables catégorielles (+ standardisation pour KNN)."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    blocs = []
    if num:
        etapes = [("imp", SimpleImputer(strategy="median"))]
        if standardiser:
            etapes.append(("sc", StandardScaler()))
        blocs.append(("num", Pipeline(etapes), num))
    if cat:
        blocs.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(blocs)


def construire_modele(nom, p, seed):
    if nom == KNN:
        return KNeighborsClassifier(n_neighbors=p.get("k", 5), weights=p.get("weights", "uniform"),
                                    metric=p.get("metric", "euclidean"))
    if nom == NB:
        return GaussianNB(var_smoothing=p.get("var_smoothing", 1e-9))
    if nom == C45_NOM:
        return C45(max_depth=p.get("max_depth", 5), min_leaf=p.get("min_leaf", 5))
    return DecisionTreeClassifier(criterion="gini", max_depth=p.get("max_depth", 5),
                                  min_samples_leaf=p.get("min_samples_leaf", 1),
                                  ccp_alpha=p.get("ccp_alpha", 0.0), random_state=seed)


GRILLES = {
    KNN: {"clf__n_neighbors": list(range(1, 31)), "clf__weights": ["uniform", "distance"]},
    NB: {"clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]},
    C45_NOM: {"clf__max_depth": [3, 4, 5, 6, 8], "clf__min_leaf": [3, 5, 10, 15]},
    CART_NOM: {"clf__max_depth": [3, 4, 5, 6, 8, None], "clf__min_samples_leaf": [1, 3, 5, 10],
               "clf__ccp_alpha": [0, 0.002, 0.005, 0.01]},
}

DESCRIPTIONS = {
    KNN: "Classe chaque exemple selon la majorité de ses **k plus proches voisins** "
         "(les données sont standardisées avant le calcul des distances).",
    NB: "Classifieur **probabiliste** basé sur le théorème de Bayes avec l'hypothèse "
        "d'indépendance des attributs (loi gaussienne).",
    C45_NOM: "Arbre de décision qui choisit chaque coupure avec le **gain ratio** "
             "(entropie) ; coupures binaires sur les attributs continus.",
    CART_NOM: "Arbre de décision **binaire** qui choisit chaque coupure avec l'**indice de Gini**, "
              "avec élagage par coût-complexité (ccp_alpha).",
}

#  Étape commune : cible, attributs, découpage

def preparer_donnees(df):
    st.subheader("1. Variable cible et attributs")
    cible = st.selectbox("Variable cible (classe à prédire)", df.columns, index=len(df.columns) - 1)
    possibles = [c for c in df.columns if c != cible]
    features = st.multiselect("Attributs utilisés pour la prédiction", possibles, default=possibles)
    st.caption("Retirez les colonnes inutiles (identifiant, index…) ou redondantes avec la cible "
               "(par exemple une copie de la cible multipliée par une constante).")
    if not features:
        st.warning("Sélectionnez au moins un attribut.")
        return None

    y_brut = df[cible]
    desc_disc = None
    # Cible numérique continue -> discrétisation en classes
    if pd.api.types.is_numeric_dtype(y_brut) and y_brut.nunique() > 10:
        st.info("La cible est numérique continue : elle doit être transformée en classes pour la classification.")
        c1, c2 = st.columns(2)
        n_classes = c1.slider("Nombre de classes", 2, 6, 3)
        methode = c2.radio("Méthode de découpage",
                           ["Effectifs égaux (quantiles)", "Intervalles de même largeur"], horizontal=True)
        if methode.startswith("Effectifs"):
            codes, bornes = pd.qcut(y_brut, n_classes, labels=False, retbins=True, duplicates="drop")
        else:
            codes, bornes = pd.cut(y_brut, n_classes, labels=False, retbins=True)
        noms = {i: f"C{i + 1} [{bornes[i]:.4g} ; {bornes[i + 1]:.4g}]" for i in range(len(bornes) - 1)}
        y_brut = codes.map(noms)
        desc_disc = (n_classes, methode)
        st.write("Classes obtenues :", y_brut.value_counts().sort_index().to_dict())

    masque = y_brut.notna()
    X = df.loc[masque, features].copy()
    le = LabelEncoder()
    y = pd.Series(le.fit_transform(y_brut[masque].astype(str)), index=X.index)
    classes = list(le.classes_)
    if len(classes) < 2:
        st.error("La cible doit contenir au moins 2 classes.")
        return None
    if len(classes) > 20:
        st.warning(f"La cible contient {len(classes)} classes : vérifiez que c'est bien une variable de classe.")

    st.subheader("2. Paramètres communs")
    c1, c2, c3 = st.columns(3)
    taille_test = c1.slider("Taille du jeu de test (%)", 10, 40, 20, step=5) / 100
    seed = int(c2.number_input("Graine aléatoire", value=42, step=1))
    n_plis = c3.slider("Plis de validation croisée (GridSearch)", 3, 10, 5)

    return {"X": X, "y": y, "classes": classes, "le": le, "cible": cible, "features": features,
            "taille_test": taille_test, "seed": seed, "n_plis": n_plis,
            "signature": (cible, tuple(features), taille_test, seed, desc_disc)}


# =====================================================================
#  Entraînement d'UN algorithme (chaque algorithme est traité séparément)
# =====================================================================
def entrainer(nom, ctx, params, optimiser):
    X, y, seed = ctx["X"], ctx["y"], ctx["seed"]
    try:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ctx["taille_test"], stratify=y, random_state=seed)
    except ValueError:                       # une classe a trop peu d'exemples pour stratifier
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ctx["taille_test"], random_state=seed)

    pipe = Pipeline([("prep", construire_preprocesseur(X, standardiser=(nom == KNN))),
                     ("clf", construire_modele(nom, params, seed))])
    t0 = time.time()
    if optimiser:                            # choix des hyperparamètres sur le jeu d'ENTRAÎNEMENT seulement
        plis = max(2, min(ctx["n_plis"], int(ytr.value_counts().min())))
        cv = StratifiedKFold(n_splits=plis, shuffle=True, random_state=seed)
        gs = GridSearchCV(pipe, GRILLES[nom], cv=cv, scoring="accuracy").fit(Xtr, ytr)
        pipe = gs.best_estimator_
        retenus = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    else:
        pipe.fit(Xtr, ytr)
        retenus = params
    duree = time.time() - t0

    pred = pipe.predict(Xte)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)

    # Estimation plus FIABLE : validation croisée répétée (5 plis x 2) sur tout le jeu de données.
    # Le jeu de test seul est petit, donc son accuracy varie de plusieurs points d'un découpage à l'autre.
    plis = max(2, min(5, int(y.value_counts().min())))
    scores = cross_val_score(clone(pipe), X, y, scoring="accuracy",
                             cv=RepeatedStratifiedKFold(n_splits=plis, n_repeats=2, random_state=seed))
    return {"modele": pipe, "X_train": Xtr, "y_train": ytr, "X_test": Xte, "y_test": yte,
            "pred": pred, "classes": ctx["classes"], "label_encoder": ctx["le"],
            "cible": ctx["cible"], "features": ctx["features"], "params": retenus,
            "signature": ctx["signature"], "duree": duree,
            "metriques": {"Accuracy (test)": accuracy_score(yte, pred), "Précision (macro)": pr,
                          "Rappel (macro)": rc, "F1 (macro)": f1,
                          "Accuracy CV (moy.)": scores.mean(), "Accuracy CV (écart-type)": scores.std()}}

#  Graphiques (uniquement les plus utiles)

def graphe_confusion(ax, res, titre):
    k = len(res["classes"])
    cm = confusion_matrix(res["y_test"], res["pred"], labels=range(k))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=res["classes"], yticklabels=res["classes"])
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(titre)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)


def dessiner_c45(clf, noms_vars, noms_classes, max_niveau, titre):
    """Dessine l'arbre C4.5 (nœuds = attribut et seuil, feuilles = classe)."""
    pos, cpt = {}, [0]

    def placer(nd, niv):
        if nd["leaf"] or niv >= max_niveau:
            x = cpt[0]
            cpt[0] += 1
        else:
            x = (placer(nd["l"], niv + 1) + placer(nd["r"], niv + 1)) / 2
        pos[id(nd)] = (x, -niv)
        return x

    placer(clf.tree_, 0)
    palette = sns.color_palette("pastel", len(noms_classes))
    fig, ax = plt.subplots(figsize=(max(9, cpt[0] * 1.4), 2.2 + 1.6 * max_niveau))

    def tracer(nd, niv):
        x, y = pos[id(nd)]
        if nd["leaf"]:
            c = int(clf.classes_[nd["pred"]])
            ax.text(x, y, noms_classes[c].split(" ")[0], ha="center", va="center", fontsize=9, zorder=3,
                    bbox=dict(boxstyle="round", fc=palette[c], ec="gray"))
            return
        if niv >= max_niveau:
            ax.text(x, y, "…", ha="center", va="center", fontsize=12, zorder=3)
            return
        for enfant, lab in ((nd["l"], "oui"), (nd["r"], "non")):
            x2, y2 = pos[id(enfant)]
            ax.plot([x, x2], [y, y2], color="gray", lw=1, zorder=1)
            ax.text((x + x2) / 2, (y + y2) / 2, lab, fontsize=7, color="dimgray", ha="center", zorder=2,
                    bbox=dict(fc="white", ec="none", pad=0.5))
            tracer(enfant, niv + 1)
        ax.text(x, y, f"{noms_vars[nd['j']]}\n<= {nd['t']:.4g} ?", ha="center", va="center", fontsize=8, zorder=3,
                bbox=dict(boxstyle="round", fc="#fff2cc", ec="gray"))

    tracer(clf.tree_, 0)
    ax.set_title(titre + "\n" + "   |   ".join(noms_classes), fontsize=9)
    ax.axis("off")
    ax.margins(0.08)
    plt.tight_layout()
    return fig

#  Affichage

def afficher_algorithme(nom, res):
    met = res["metriques"]
    pipe = res["modele"]
    clf = pipe.named_steps["clf"]
    noms_vars = list(pipe.named_steps["prep"].get_feature_names_out())

    st.markdown(f"## {nom}")
    st.write(DESCRIPTIONS[nom])
    c = st.columns(4)
    c[0].metric("Accuracy (test)", f"{met['Accuracy (test)']:.3f}")
    c[1].metric("F1 macro (test)", f"{met['F1 (macro)']:.3f}")
    c[2].metric("Accuracy CV (moy.)", f"{met['Accuracy CV (moy.)']:.3f}")
    c[3].metric("Écart-type CV", f"± {met['Accuracy CV (écart-type)']:.3f}")
    st.caption(f"Hyperparamètres utilisés : {res['params']} — temps : {res['duree']:.1f} s")

    # 1 graphique commun : la matrice de confusion
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    graphe_confusion(ax, res, f"Matrice de confusion - {nom}")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # arbres : leur représentation graphique est essentielle
    if nom == CART_NOM:
        prof = st.slider("Profondeur affichée de l'arbre CART", 1, 5, 3, key="prof_cart")
        fig, ax = plt.subplots(figsize=(20, 8))
        plot_tree(clf, feature_names=noms_vars, class_names=res["classes"],
                  filled=True, rounded=True, fontsize=8, max_depth=prof, ax=ax)
        ax.set_title("Arbre de décision CART (indice de Gini)")
        st.pyplot(fig)
        plt.close(fig)
    elif nom == C45_NOM:
        niv = st.slider("Niveaux affichés de l'arbre C4.5", 1, 5, 3, key="niv_c45")
        fig = dessiner_c45(clf, noms_vars, res["classes"], niv, "Arbre de décision C4.5 (gain ratio)")
        st.pyplot(fig)
        plt.close(fig)


def afficher_comparaison(resultats, ctx):
    st.markdown("## Comparaison des algorithmes")
    if any(r["signature"] != ctx["signature"] for r in resultats.values()):
        st.warning("Certains résultats ne correspondent plus aux réglages actuels : relancez l'entraînement.")
    table = pd.DataFrame([{"Modèle": n, **r["metriques"]} for n, r in resultats.items()]).round(3)
    st.dataframe(table, hide_index=True)

    meilleur = table.loc[table["Accuracy CV (moy.)"].idxmax()]
    ecart = table["Accuracy CV (écart-type)"].mean()
    st.success(f"Meilleure accuracy en validation croisée : **{meilleur['Modèle']}** "
               f"({meilleur['Accuracy CV (moy.)']:.3f})")
    st.caption(f"L'écart-type est d'environ {ecart:.3f} : des écarts d'accuracy plus petits que cela entre "
               "deux algorithmes ne sont pas significatifs.")

    # 1 seul graphique de comparaison : accuracy test et accuracy CV (avec barre d'erreur)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["Accuracy (test)"], 0.4, label="Test (1 découpage)", color="#9ecae1")
    ax.bar(x + 0.2, table["Accuracy CV (moy.)"], 0.4, yerr=table["Accuracy CV (écart-type)"],
           capsize=4, label="Validation croisée (moy. ± écart-type)", color="#3182bd")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("Arbre de décision ", "") for n in table["Modèle"]])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Comparaison des algorithmes")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


#  Page Streamlit

def parametres_manuels():
    """Hyperparamètres manuels pour les 4 algorithmes (utilisés si GridSearch est désactivé)."""
    P = {}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**KNN**")
        P[KNN] = {"k": st.slider("Nombre de voisins (k)", 1, 30, 5, key="k_knn"),
                  "weights": st.selectbox("Pondération", ["uniform", "distance"], key="w_knn"),
                  "metric": st.selectbox("Distance", ["euclidean", "manhattan", "minkowski"], key="m_knn")}
        st.markdown("**Naïve Bayes**")
        P[NB] = {"var_smoothing": 10.0 ** st.slider("log10(var_smoothing)", -12, -3, -9, key="vs_nb")}
    with c2:
        st.markdown("**C4.5**")
        P[C45_NOM] = {"max_depth": st.slider("Profondeur maximale", 1, 15, 5, key="md_c45"),
                      "min_leaf": st.slider("Effectif minimal par feuille", 1, 30, 5, key="ml_c45")}
        st.markdown("**CART**")
        P[CART_NOM] = {"max_depth": st.slider("Profondeur maximale", 1, 15, 5, key="md_cart"),
                       "min_samples_leaf": st.slider("Effectif minimal par feuille", 1, 30, 1, key="ml_cart"),
                       "ccp_alpha": st.number_input("ccp_alpha (élagage)", 0.0, 0.1, 0.0, step=0.001,
                                                    format="%.3f", key="cc_cart")}
    return P


def modelisation_classification():
    st.title("Modélisation et classification des données")

    # Vérifier l'importation
    if "df" not in st.session_state:
        st.warning("Veuillez importer un dataset avant de continuer.")
        return

    # Initialiser une copie de travail
    df_original = st.session_state["df"]
    if st.session_state.get("_exploration_df_id") != id(df_original):
        st.session_state["df_nettoye"] = df_original.copy(deep=True)
        st.session_state["_exploration_df_id"] = id(df_original)
        st.session_state.pop("resultats_classification", None)
    df = st.session_state["df_nettoye"]

    ctx = preparer_donnees(df)
    if ctx is None:
        return

    st.subheader("3. Algorithmes et hyperparamètres")
    algos = st.multiselect("Algorithmes à appliquer", ALGOS, default=ALGOS)
    optimiser = st.checkbox("Rechercher automatiquement les meilleurs hyperparamètres (GridSearchCV)", value=True)
    params = {n: {} for n in ALGOS}
    if not optimiser:
        with st.expander("Hyperparamètres manuels", expanded=True):
            params = parametres_manuels()

    if st.button("Appliquer les algorithmes", type="primary"):
        if not algos:
            st.warning("Choisissez au moins un algorithme.")
            return
        resultats = {}
        barre = st.progress(0.0, text="Entraînement…")
        for i, nom in enumerate(algos):
            barre.progress(i / len(algos), text=f"Entraînement : {nom}…")
            resultats[nom] = entrainer(nom, ctx, params[nom], optimiser)   # chaque algorithme séparément
        barre.empty()
        st.session_state["resultats_classification"] = resultats
        st.success("Tous les algorithmes ont été appliqués.")

    resultats = st.session_state.get("resultats_classification")
    if not resultats:
        return

    # une section (avec ses graphiques) par algorithme, puis la comparaison
    
    for nom in ALGOS:
        if nom in resultats:
            st.divider()
            afficher_algorithme(nom, resultats[nom])
    st.divider()
    afficher_comparaison(resultats, ctx)