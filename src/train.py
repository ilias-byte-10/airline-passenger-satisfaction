"""Entraînement : comparaison des prétraitements, réglage des modèles, surapprentissage."""

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     learning_curve, validation_curve)
from sklearn.tree import DecisionTreeClassifier

from src.model import build_pipeline, build_stacking, param_grid

NO_OPTION = {"missing_indicator": False, "log_delays": False, "drop_departure_delay": False,
             "not_applicable_flags": False, "feature_engineering": False,
             "drop_service_ratings": False}


def make_cv(config):
    """Validation croisée stratifiée : chaque pli garde la proportion de satisfaits."""
    return StratifiedKFold(n_splits=config["evaluation"]["cv_folds"],
                           shuffle=True, random_state=config["seed"])


def compare_preprocessing(X, y, config):
    """Évalue chaque variante de prétraitement avec les mêmes plis et les mêmes modèles.

    Les hyperparamètres sont fixés (section `experiments.models`) pour isoler
    l'effet du prétraitement. Chaque variante part de la référence sans option.

    Returns:
        DataFrame : une ligne par (variante, modèle), scores moyens et écarts-types.
    """
    metrics = config["evaluation"]["metrics"]
    rows = []
    for variant, overrides in config["experiments"]["variants"].items():
        options = {**NO_OPTION, **(overrides or {})}
        for name, params in config["experiments"]["models"].items():
            print(f"Variante {variant} – {name}")
            pipeline = build_pipeline(name, config["features"], options, config["seed"])
            pipeline.set_params(**{f"classifier__{k}": v for k, v in params.items()})
            scores = cross_validate(pipeline, X, y, cv=make_cv(config), scoring=metrics, n_jobs=config.get("n_jobs", 1))
            row = {"variant": variant, "model": name}
            for metric in metrics:
                row[metric] = scores[f"test_{metric}"].mean()
                row[f"{metric}_std"] = scores[f"test_{metric}"].std()
            rows.append(row)
    return pd.DataFrame(rows).set_index(["variant", "model"])


def tune_models(X, y, config):
    """Recherche les meilleurs hyperparamètres de chaque modèle activé (hors stacking).

    Returns:
        (searches, summary) : dict nom -> GridSearchCV ajusté, et DataFrame des
        scores de validation croisée du meilleur réglage, avec le score
        d'entraînement pour mesurer le surapprentissage.
    """
    searches, rows = {}, []
    for name, model_config in config["models"].items():
        if name == "stacking" or not model_config.get("enabled", True):
            continue
        print(f"Recherche d'hyperparamètres : {name}")
        search = GridSearchCV(
            build_pipeline(name, config["features"], config["preprocessing"], config["seed"]),
            param_grid(model_config),
            scoring=config["evaluation"]["metrics"],
            refit=config["evaluation"]["refit_metric"],
            cv=make_cv(config), n_jobs=config.get("n_jobs", 1), return_train_score=True,
        )
        search.fit(X, y)
        searches[name] = search
        rows.append(_summary_row(name, search.cv_results_, search.best_index_,
                                 _short_params(search.best_params_), config))
    return searches, pd.DataFrame(rows).set_index("model")


def evaluate_stacking(X, y, config, searches):
    """Construit le stacking à partir des meilleurs modèles réglés, l'évalue et l'entraîne.

    Returns:
        (model, row) : StackingClassifier entraîné sur tout X, et ligne de résumé.
    """
    stack_config = config["models"]["stacking"]
    base = {name: clone(searches[name].best_estimator_)
            for name in stack_config["base_models"] if name in searches}
    print(f"Stacking de : {', '.join(base)}")
    model = build_stacking(base, stack_config["cv"])
    scores = cross_validate(model, X, y, cv=make_cv(config),
                            scoring=config["evaluation"]["metrics"],
                            n_jobs=config.get("n_jobs", 1), return_train_score=True)
    results = {f"mean_{k}": [v.mean()] for k, v in scores.items()}
    row = _summary_row("stacking", results, 0,
                       {"base": "+".join(base), "final": "logistic_regression"}, config)
    model.fit(X, y)
    return model, row


def depth_curve(X, y, config):
    """Score d'entraînement et de validation d'un arbre selon sa profondeur maximale.

    Un écart qui se creuse entre les deux courbes est le signe du surapprentissage.
    """
    depths = config["evaluation"]["depth_curve"]
    pipeline = build_pipeline("decision_tree", config["features"],
                              config["preprocessing"], config["seed"])
    train, valid = validation_curve(pipeline, X, y, param_name="classifier__max_depth",
                                    param_range=depths, cv=make_cv(config),
                                    scoring=config["evaluation"]["refit_metric"], n_jobs=config.get("n_jobs", 1))
    return pd.DataFrame({"max_depth": depths, "train": train.mean(axis=1),
                         "validation": valid.mean(axis=1),
                         "validation_std": valid.std(axis=1)}).set_index("max_depth")


def learning_curve_table(model, X, y, config):
    """Scores d'entraînement et de validation selon la quantité de données (3 plis)."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=config["seed"])
    sizes, train, valid = learning_curve(clone(model), X, y, cv=cv,
                                         train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
                                         scoring=config["evaluation"]["refit_metric"],
                                         n_jobs=config.get("n_jobs", 1))
    return pd.DataFrame({"train_size": sizes, "train": train.mean(axis=1),
                         "validation": valid.mean(axis=1)}).set_index("train_size")


def single_feature_baseline(X, y, config):
    """Référence minimale : un arbre à une seule question sur une seule variable.

    Returns:
        (model, scores) : arbre entraîné sur tout X et scores de validation croisée.
    """
    feature = config["features"]["single_feature"]
    model = DecisionTreeClassifier(max_depth=1, random_state=config["seed"])
    scores = cross_validate(model, X[[feature]], y, cv=make_cv(config),
                            scoring=config["evaluation"]["metrics"])
    model.fit(X[[feature]], y)
    summary = {m: scores[f"test_{m}"].mean() for m in config["evaluation"]["metrics"]}
    summary["threshold"] = float(model.tree_.threshold[0])
    return model, summary


def select_best(summary, metric, tolerance):
    """Choisit le modèle final parmi les meilleurs en validation croisée.

    Les modèles dont le score est à moins de `tolerance` du meilleur sont
    considérés à égalité (l'écart est du même ordre que la variation entre
    plis) ; parmi eux, on garde le plus rapide à entraîner.

    Returns:
        (nom du modèle retenu, liste des modèles à égalité).
    """
    scores = summary[f"cv_{metric}"]
    tied = summary[scores >= scores.max() - tolerance]
    return tied["fit_time_s"].idxmin(), list(tied.index)


def _summary_row(name, cv_results, index, params, config):
    metrics = config["evaluation"]["metrics"]
    refit = config["evaluation"]["refit_metric"]
    row = {"model": name, "best_params": params}
    for metric in metrics:
        row[f"cv_{metric}"] = cv_results[f"mean_test_{metric}"][index]
    row[f"train_{refit}"] = cv_results[f"mean_train_{refit}"][index]
    row["overfitting_gap"] = row[f"train_{refit}"] - row[f"cv_{refit}"]
    row["fit_time_s"] = cv_results["mean_fit_time"][index]
    return row


def _short_params(params):
    """Retire le préfixe « classifier__ » pour un affichage lisible."""
    return {key.replace("classifier__", ""): value for key, value in params.items()}
