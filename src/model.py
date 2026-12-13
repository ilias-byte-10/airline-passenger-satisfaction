"""Définition des modèles et de leurs espaces de recherche."""

from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_preprocessor

MODEL_LABELS = {
    "logistic_regression": "Régression logistique",
    "lda": "LDA",
    "qda": "QDA",
    "knn": "KNN",
    "decision_tree": "Arbre de décision",
    "random_forest": "Random Forest",
    "bagging": "Bagging",
    "adaboost": "AdaBoost",
    "stacking": "Stacking",
}


def make_estimator(name, seed):
    """Crée un classifieur non entraîné à partir de son nom.

    Args:
        name: une clé de MODEL_LABELS (sauf « stacking », construit à part).
        seed: graine aléatoire pour la reproductibilité.
    """
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000)
    if name == "lda":
        return LinearDiscriminantAnalysis()
    if name == "qda":
        return QuadraticDiscriminantAnalysis()
    if name == "knn":
        return KNeighborsClassifier(n_jobs=-1)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1)
    if name == "bagging":
        # Bagging d'arbres de décision complets (le modèle de base par défaut).
        return BaggingClassifier(DecisionTreeClassifier(random_state=seed),
                                 random_state=seed, n_jobs=-1)
    if name == "adaboost":
        return AdaBoostClassifier(DecisionTreeClassifier(random_state=seed),
                                  random_state=seed)
    raise ValueError(f"Modèle inconnu : {name}")


def build_pipeline(name, features, preprocessing_options, seed):
    """Assemble prétraitement et classifieur dans un seul Pipeline.

    Le Pipeline complet est ce qui est sauvegardé : à l'inférence, il suffit de
    lui donner les colonnes brutes d'un passager.
    """
    return Pipeline([
        ("preprocess", build_preprocessor(features, preprocessing_options)),
        ("classifier", make_estimator(name, seed)),
    ])


def build_stacking(base_pipelines, cv):
    """Stacking : une régression logistique combine les probabilités des modèles de base.

    Args:
        base_pipelines: dict nom -> Pipeline réglé (prétraitement inclus).
        cv: nombre de plis internes pour produire les prédictions de base.
    """
    return StackingClassifier(
        estimators=list(base_pipelines.items()),
        final_estimator=LogisticRegression(max_iter=2000),
        cv=cv, stack_method="predict_proba", n_jobs=1,
    )


def param_grid(model_config):
    """Préfixe les hyperparamètres de la config pour GridSearchCV."""
    return {f"classifier__{key}": values for key, values in model_config["params"].items()}
