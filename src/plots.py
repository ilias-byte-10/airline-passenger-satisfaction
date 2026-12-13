"""Figures du projet (PNG), utilisées dans le rapport et la présentation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.model import MODEL_LABELS  # noqa: E402
from src.utils import resolve_path  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#c5ccd6"
INK, MUTED, GRID = "#173863", "#5b6575", "#e6eaf0"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#eef5fe", "#84b9f3", "#1757ac"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef",
                                                      "#f4a3a3", "#c62e2f"])
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Précision", "recall": "Rappel",
                 "f1": "F1", "roc_auc": "ROC-AUC", "recall_dissatisfied": "Rappel insat."}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def _save(fig, figures_dir, name):
    path = resolve_path(figures_dir) / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _hbars(ax, labels, values, colors, fmt):
    """Barres horizontales triées du haut vers le bas, valeurs écrites au bout."""
    positions = np.arange(len(values))[::-1]
    ax.barh(positions, values, color=colors, height=0.62)
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    span = max(values) if len(values) else 1
    for pos, value in zip(positions, values):
        ax.text(value + span * 0.01, pos, fmt(value), va="center", color=INK, fontsize=10)
    ax.set_xlim(0, span * 1.15)


def raw_quality(columns, figures_dir):
    """Avant nettoyage : notes à 0 (« non applicable ») et valeurs manquantes."""
    counts = columns["zeros_not_applicable"].where(columns["zeros_not_applicable"] > 0,
                                                   columns["missing"])
    counts = counts[counts > 0].sort_values(ascending=False)
    labels = [f"{c} (manquants)" if columns.loc[c, "missing"] > 0 else f"{c} (= 0)"
              for c in counts.index]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _hbars(ax, labels, counts.values, BLUE, lambda v: f"{int(v):,}".replace(",", " "))
    ax.set_title("Avant nettoyage : valeurs à traiter dans train.csv")
    ax.set_xlabel("Nombre de passagers")
    return _save(fig, figures_dir, "01_avant_nettoyage")


def correlation_heatmap(corr, figures_dir):
    """Heatmap des corrélations de Spearman, cible incluse."""
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=9)
    ax.tick_params(length=0)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.values[i, j]
            ax.text(j, i, f"{value:.1f}".replace("-0.0", "0.0"), ha="center", va="center",
                    fontsize=6.5, color="white" if abs(value) > 0.6 else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    bar.outline.set_visible(False)
    bar.set_label("Corrélation de Spearman", color=MUTED)
    ax.set_title("Corrélations entre variables (train.csv)")
    return _save(fig, figures_dir, "02_heatmap_correlations")


def mutual_information_bars(mi, figures_dir):
    """Importance des variables avant préparation (information mutuelle)."""
    fig, ax = plt.subplots(figsize=(9, 7))
    _hbars(ax, mi.index, mi["mutual_information"].values, BLUE, lambda v: f"{v:.3f}")
    ax.set_title("Importance avant préparation : information mutuelle avec la cible")
    ax.set_xlabel("Information mutuelle (0 = aucune information)")
    return _save(fig, figures_dir, "03_importance_avant_preparation")


def single_feature_rates(rates, threshold, figures_dir):
    """Taux de satisfaction selon la seule note d'embarquement en ligne."""
    values = rates["satisfied_pct"].values
    labels = [str(int(v)) for v in rates.index]
    colors = [BLUE if float(v) > threshold else GRAY for v in rates.index]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(labels, values, color=colors, width=0.62)
    for x, v in zip(labels, values):
        ax.text(x, v + 1.5, f"{v:.1f} %".replace(".", ","), ha="center", color=INK, fontsize=10)
    ax.set_ylim(0, 105)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Note « Online boarding » (0 = non applicable)")
    ax.set_ylabel("% de passagers satisfaits")
    ax.set_title(f"Une seule variable : « satisfait » si note ≥ {int(threshold) + 1} (barres bleues)")
    return _save(fig, figures_dir, "04_une_seule_variable")


def model_comparison(summary, best, figures_dir):
    """F1 en validation croisée de tous les modèles, le meilleur en bleu."""
    ordered = summary.sort_values("cv_f1", ascending=False)
    labels = [MODEL_LABELS[m] for m in ordered.index]
    colors = [BLUE if m == best else GRAY for m in ordered.index]
    # Points plutôt que barres : l'axe ne part pas de 0, une barre tronquée tromperait.
    fig, ax = plt.subplots(figsize=(9, 4.8))
    positions = np.arange(len(ordered))[::-1]
    values = ordered["cv_f1"].values
    ax.hlines(positions, values.min() - 0.03, values, color=GRID, lw=1.5)
    ax.scatter(values, positions, s=90, color=colors, zorder=3)
    for pos, value in zip(positions, values):
        ax.text(value + 0.004, pos, f"{value:.3f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(values.min() - 0.03, 1.0)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Comparaison des modèles : F1 moyen en validation croisée (5 plis)")
    ax.set_xlabel("F1 (modèle retenu en bleu)")
    return _save(fig, figures_dir, "05_comparaison_modeles")


def metrics_heatmap(table, figures_dir):
    """Toutes les métriques de tous les modèles sur le jeu de test."""
    table = table.sort_values("f1", ascending=False)
    columns = ["accuracy", "precision", "recall", "f1", "roc_auc", "recall_dissatisfied"]
    values = table[columns].values
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.imshow(values, cmap=SEQUENTIAL, vmin=0.75, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(columns)), [METRIC_LABELS[c] for c in columns])
    ax.set_yticks(range(len(table)), [MODEL_LABELS[m] for m in table.index])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=10,
                    color="white" if values[i, j] > 0.93 else INK)
    ax.set_title("Évaluation sur plusieurs métriques (test.csv)", pad=32)
    return _save(fig, figures_dir, "06_metriques_test")


def roc_curves(roc, models, figures_dir):
    """Courbes ROC de quelques modèles représentatifs sur le jeu de test."""
    palette = [BLUE, ORANGE, "#00b894", "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
    for color, name in zip(palette, models):
        part = roc[roc["model"] == name]
        ax.plot(part["fpr"], part["tpr"], color=color, lw=2, label=MODEL_LABELS[name])
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.grid(True, color=GRID)
    ax.set_title("Courbes ROC (test.csv)")
    return _save(fig, figures_dir, "07_courbes_roc")


def depth_curve(curve, chosen_depth, figures_dir):
    """Surapprentissage d'un arbre : entraînement vs validation selon la profondeur."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = curve.index.values
    ax.plot(x, curve["train"], color=ORANGE, lw=2, marker="o", ms=5)
    ax.plot(x, curve["validation"], color=BLUE, lw=2, marker="o", ms=5)
    ax.text(x[-1] + 0.6, curve["train"].iloc[-1], "Entraînement", color=INK, va="center")
    ax.text(x[-1] + 0.6, curve["validation"].iloc[-1], "Validation", color=INK, va="center")
    if chosen_depth is not None:
        ax.axvline(chosen_depth, color=MUTED, lw=1, ls="--")
        ax.text(chosen_depth + 0.3, ax.get_ylim()[0] + 0.01,
                f"profondeur retenue : {chosen_depth}", color=MUTED, fontsize=9)
    ax.set_xlim(0, x[-1] + 6)
    ax.grid(True, color=GRID)
    ax.set_xlabel("Profondeur maximale de l'arbre (max_depth)")
    ax.set_ylabel("F1")
    ax.set_title("Surapprentissage : l'écart se creuse quand l'arbre devient trop profond")
    return _save(fig, figures_dir, "08_courbe_profondeur")


def overfitting_gap(summary, figures_dir):
    """Écart entre F1 d'entraînement et F1 de validation pour chaque modèle."""
    ordered = summary.sort_values("overfitting_gap", ascending=False)
    labels = [MODEL_LABELS[m] for m in ordered.index]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    _hbars(ax, labels, ordered["overfitting_gap"].values, BLUE, lambda v: f"{v:.3f}")
    ax.set_title("Écart entraînement – validation (F1) : plus il est grand, plus le modèle surapprend")
    ax.set_xlabel("F1 entraînement − F1 validation")
    return _save(fig, figures_dir, "09_ecart_surapprentissage")


def learning_curve(curve, name, figures_dir):
    """Courbe d'apprentissage du modèle final."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = curve.index.values
    ax.plot(x, curve["train"], color=ORANGE, lw=2, marker="o", ms=5)
    ax.plot(x, curve["validation"], color=BLUE, lw=2, marker="o", ms=5)
    ax.text(x[-1] * 1.02, curve["train"].iloc[-1], "Entraînement", color=INK, va="center")
    ax.text(x[-1] * 1.02, curve["validation"].iloc[-1], "Validation", color=INK, va="center")
    ax.set_xlim(0, x[-1] * 1.25)
    ax.grid(True, color=GRID)
    ax.set_xlabel("Nombre de passagers d'entraînement")
    ax.set_ylabel("F1")
    ax.set_title(f"Courbe d'apprentissage : {MODEL_LABELS[name]}")
    return _save(fig, figures_dir, "10_courbe_apprentissage")


def importance_bars(importances, title, filename, figures_dir, top=12):
    """Importance des variables d'un modèle (par permutation)."""
    top_rows = importances.head(top)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    _hbars(ax, top_rows.index, top_rows.iloc[:, 0].values, BLUE, lambda v: f"{v:.3f}")
    ax.set_title(title)
    ax.set_xlabel("Baisse du F1 quand la variable est mélangée")
    return _save(fig, figures_dir, filename)


def confusion(confusion_df, name, figures_dir):
    """Matrice de confusion du modèle final."""
    values = confusion_df.values
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(values, cmap=SEQUENTIAL)
    labels = ["Insatisfait / neutre", "Satisfait"]
    ax.set_xticks([0, 1], [f"Prédit {lab.lower()}" for lab in labels])
    ax.set_yticks([0, 1], [f"Réel {lab.lower()}" for lab in labels])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{values[i, j]:,}".replace(",", " "), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if values[i, j] > values.max() / 2 else INK)
    ax.set_title(f"Matrice de confusion : {MODEL_LABELS[name]} (test.csv)")
    return _save(fig, figures_dir, "12_matrice_confusion")
