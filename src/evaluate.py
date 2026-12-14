"""Évaluation sur le jeu de test et interprétation des modèles."""

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

CLASS_NAMES = ["neutral or dissatisfied", "satisfied"]


def test_metrics(model, X_test, y_test):
    """Métriques globales d'un modèle sur le jeu de test."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
        # Rappel de la classe 0 : part des insatisfaits correctement repérés.
        "recall_dissatisfied": recall_score(y_test, predictions, pos_label=0),
    }


def compare_on_test(models, X_test, y_test):
    """Évalue tous les modèles déjà choisis sur le jeu de test.

    Le choix du modèle final reste fait en validation croisée : ce tableau sert
    seulement à vérifier que le classement tient sur des données jamais vues.

    Returns:
        (table, roc) : métriques par modèle, et points des courbes ROC.
    """
    rows, roc_rows = [], []
    for name, model in models.items():
        rows.append({"model": name, **test_metrics(model, X_test, y_test)})
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
        step = max(1, len(fpr) // 300)  # courbe allégée pour le fichier CSV
        roc_rows += [{"model": name, "fpr": f, "tpr": t}
                     for f, t in zip(fpr[::step], tpr[::step])]
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(roc_rows)


def confusion_table(model, X_test, y_test):
    """Matrice de confusion (lignes = vraie classe, colonnes = prédiction)."""
    return pd.DataFrame(confusion_matrix(y_test, model.predict(X_test)),
                        index=[f"réel : {c}" for c in CLASS_NAMES],
                        columns=[f"prédit : {c}" for c in CLASS_NAMES])


def permutation_importances(model, X, y, repeats, seed, scoring="f1", n_jobs=1):
    """Importance de chaque variable d'origine par permutation.

    On mélange une colonne à la fois et on mesure la baisse du score : plus la
    baisse est forte, plus le modèle dépend de cette variable. Cette mesure se
    calcule sur des données non vues et s'applique à n'importe quel modèle.

    Returns:
        DataFrame trié : baisse moyenne du score et écart-type.
    """
    result = permutation_importance(model, X, y, n_repeats=repeats,
                                    random_state=seed, scoring=scoring, n_jobs=n_jobs)
    return (pd.DataFrame({"importance_mean": result.importances_mean,
                          "importance_std": result.importances_std}, index=X.columns)
            .sort_values("importance_mean", ascending=False))


def encoded_feature_names(pipeline):
    """Noms des colonnes après prétraitement (one-hot, indicateurs, variables créées)."""
    return pipeline.named_steps["preprocess"].named_steps["encode"].get_feature_names_out()


def logistic_coefficients(pipeline):
    """Coefficients d'une régression logistique sur variables standardisées.

    Un coefficient positif augmente la probabilité d'être satisfait. Les
    variables étant standardisées, les valeurs absolues sont comparables.
    """
    coefficients = pipeline.named_steps["classifier"].coef_[0]
    table = pd.DataFrame({"coefficient": coefficients}, index=encoded_feature_names(pipeline))
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index)


def impurity_importances(pipeline):
    """Importance interne (baisse d'impureté) d'un modèle à base d'arbres."""
    importances = pipeline.named_steps["classifier"].feature_importances_
    return (pd.DataFrame({"importance": importances}, index=encoded_feature_names(pipeline))
            .sort_values("importance", ascending=False))


def satisfaction_rates(df, target, positive_label, columns):
    """Taux de satisfaction observé par modalité de quelques variables.

    Ces taux décrivent des associations dans les données, pas des causes.
    """
    satisfied = df[target].eq(positive_label)
    tables = []
    for column in columns:
        grouped = satisfied.groupby(df[column])
        table = pd.DataFrame({"passengers": grouped.size(),
                              "satisfied_pct": (grouped.mean() * 100).round(1)})
        table.index = pd.MultiIndex.from_product([[column], table.index],
                                                 names=["variable", "value"])
        tables.append(table)
    return pd.concat(tables)
