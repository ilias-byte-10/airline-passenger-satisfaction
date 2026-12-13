"""Analyse des données brutes, avant tout nettoyage ou préparation."""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.preprocessing import build_preprocessor


def raw_quality_report(df, config):
    """État des données brutes : valeurs manquantes, zéros, doublons, valeurs extrêmes.

    Returns:
        (summary, columns) : dict de chiffres globaux, et DataFrame par colonne.
    """
    features = config["features"]
    ratings = features["ratings"]
    columns = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "unique_values": df.nunique(),
    })
    columns["zeros_not_applicable"] = [int((df[c] == 0).sum()) if c in ratings else 0
                                       for c in columns.index]
    delays = df[features["delays"]]
    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "removed_columns": config["data"]["drop_columns"],
        "duplicate_rows": int(df.drop(columns=config["data"]["drop_columns"],
                                      errors="ignore").duplicated().sum()),
        "duplicate_ids": int(df["id"].duplicated().sum()) if "id" in df else None,
        "missing_cells": int(df.isna().sum().sum()),
        "ratings_with_zero": int((df[ratings] == 0).any(axis=1).sum()),
        "delay_median_min": float(delays.median().iloc[0]),
        "delay_p99_min": float(np.nanpercentile(delays.values.ravel(), 99)),
        "delay_max_min": float(np.nanmax(delays.values)),
        "delays_correlation": float(delays.corr().iloc[0, 1]),
        "satisfied_pct": float((df[config["data"]["target"]]
                                == config["data"]["positive_label"]).mean() * 100),
    }
    return summary, columns.sort_values("missing", ascending=False)


def correlation_matrix(X, y, config):
    """Corrélations (Spearman) entre variables numériques, notes et cible.

    Spearman compare des rangs : adapté aux notes de 0 à 5 et aux retards
    très asymétriques. Les catégories binaires sont codées 0/1.
    """
    features = config["features"]
    frame = X[features["numeric"] + features["delays"] + features["ratings"]].copy()
    frame["Business travel"] = (X["Type of Travel"] == "Business travel").astype(int)
    frame["Loyal Customer"] = (X["Customer Type"] == "Loyal Customer").astype(int)
    frame["Class Business"] = (X["Class"] == "Business").astype(int)
    frame["satisfaction"] = y.values
    return frame.corr(method="spearman")


def mutual_information(X, y, config):
    """Importance des variables AVANT préparation : information mutuelle avec la cible.

    Mesure, pour chaque variable brute prise seule, combien elle réduit
    l'incertitude sur la satisfaction (0 = aucune information). Les catégories
    sont codées en entiers et les retards manquants remplis par la médiane
    uniquement pour ce calcul.
    """
    frame = X.copy()
    categorical = config["features"]["categorical"]
    for column in categorical:
        frame[column] = frame[column].astype("category").cat.codes
    frame = frame.fillna(frame.median(numeric_only=True))
    discrete = [c in categorical or c in config["features"]["ratings"] for c in frame.columns]
    scores = mutual_info_classif(frame, y, discrete_features=discrete,
                                 random_state=config["seed"])
    return (pd.DataFrame({"mutual_information": scores}, index=frame.columns)
            .sort_values("mutual_information", ascending=False))


def one_hot_example(X, n_rows=4):
    """Exemple avant/après encodage one-hot de la colonne « Class »."""
    sample = X.groupby("Class").head(1).head(n_rows)[["Class"]]
    encoded = pd.get_dummies(sample["Class"], prefix="Class").astype(int)
    return pd.concat([sample, encoded], axis=1)


def shape_after_preprocessing(X, config):
    """Nombre de colonnes avant et après le prétraitement retenu."""
    preprocessor = build_preprocessor(config["features"], config["preprocessing"])
    transformed = preprocessor.fit_transform(X)
    return {"raw_features": int(X.shape[1]), "model_features": int(transformed.shape[1]),
            "missing_after": int(np.isnan(transformed).sum())}
