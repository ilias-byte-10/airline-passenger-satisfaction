"""Pipeline de prétraitement et de représentation des données.

Toutes les étapes apprises (médiane, moyennes et écarts-types, catégories)
sont ajustées dans un `Pipeline` scikit-learn. Placé avec le modèle, il est
réajusté sur chaque pli d'entraînement de la validation croisée, ce qui évite
toute fuite d'information vers la validation.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ENGINEERED_FEATURES = ["Service Mean", "Low Ratings Count",
                       "Not Applicable Count", "Delay Difference"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Crée des variables résumant l'expérience du passager.

    - Service Mean : moyenne des notes de service, sans les 0 « non applicable » ;
    - Low Ratings Count : nombre de notes à 1 ou 2 ;
    - Not Applicable Count : nombre de notes à 0 ;
    - Delay Difference : retard à l'arrivée moins retard au départ
      (positif = retard aggravé pendant le vol).

    Ces calculs n'apprennent rien sur les données : ils sont faits ligne par
    ligne, donc sans risque de fuite.

    Args:
        ratings: noms des 14 notes de service.
        enabled: si False, le transformer ne fait rien.
    """

    def __init__(self, ratings=(), enabled=True):
        self.ratings = ratings
        self.enabled = enabled

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not self.enabled:
            return X
        X = X.copy()
        notes = X[list(self.ratings)]
        X["Service Mean"] = notes.where(notes > 0).mean(axis=1)
        X["Low Ratings Count"] = notes.isin([1, 2]).sum(axis=1)
        X["Not Applicable Count"] = (notes == 0).sum(axis=1)
        X["Delay Difference"] = (X["Arrival Delay in Minutes"]
                                 - X["Departure Delay in Minutes"])
        return X


class NotApplicableFlags(BaseEstimator, TransformerMixin):
    """Ajoute une colonne binaire « non applicable » pour certaines notes.

    Dans ce jeu de données, une note de 0 ne veut pas dire « très mauvais » :
    elle signifie que le service n'était pas concerné. La colonne ajoutée permet
    au modèle de traiter ce cas à part au lieu de le placer sous la note 1.

    Args:
        flagged_columns: noms des notes pour lesquelles ajouter un indicateur.
    """

    def __init__(self, flagged_columns=()):
        self.flagged_columns = flagged_columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.flagged_ = [c for c in self.flagged_columns if c in X.columns]
        return self

    def transform(self, X):
        X = X.copy()
        for column in self.flagged_:
            X[f"{column} (non applicable)"] = (X[column] == 0).astype(int)
        return X

    def get_feature_names_out(self, input_features=None):
        flags = [f"{c} (non applicable)" for c in self.flagged_]
        return np.asarray([*self.feature_names_in_, *flags], dtype=object)


def build_column_transformer(features, options):
    """Construit l'encodage et la mise à l'échelle des colonnes.

    Args:
        features: section `features` de la configuration (listes de colonnes).
        options: dict d'options booléennes (section `preprocessing`).

    Returns:
        ColumnTransformer non ajusté qui produit une matrice numérique.
    """
    delay_columns = list(features["delays"])
    if options.get("drop_departure_delay"):
        delay_columns = [c for c in delay_columns if "Departure" not in c]

    delay_steps = []
    if options.get("log_delays"):
        # log1p laisse les NaN intacts : l'imputation qui suit les remplace.
        delay_steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    delay_steps += [
        ("impute", SimpleImputer(strategy="median",
                                 add_indicator=bool(options.get("missing_indicator")))),
        ("scale", StandardScaler()),
    ]

    flagged = features["ratings_with_not_applicable"] if options.get("not_applicable_flags") else []
    rating_pipeline = Pipeline([
        ("not_applicable", NotApplicableFlags(flagged)),
        ("scale", StandardScaler()),
    ])

    transformers = [
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(features["categorical"])),
        ("numeric", StandardScaler(), list(features["numeric"])),
        ("delays", Pipeline(delay_steps), delay_columns),
    ]
    if not options.get("drop_service_ratings"):
        transformers.append(("ratings", rating_pipeline, list(features["ratings"])))
        if options.get("feature_engineering"):
            transformers.append(("engineered", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), ENGINEERED_FEATURES))

    # Les colonnes non listées (aucune normalement) sont écartées.
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_preprocessor(features, options):
    """Prétraitement complet : création de variables puis encodage.

    Returns:
        Pipeline non ajusté (étapes « features » puis « encode »).
    """
    engineer = FeatureEngineer(features["ratings"],
                               enabled=bool(options.get("feature_engineering"))
                               and not options.get("drop_service_ratings"))
    return Pipeline([
        ("features", engineer),
        ("encode", build_column_transformer(features, options)),
    ])
