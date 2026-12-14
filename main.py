"""Point d'entrée de l'entraînement.

Exécute tout le projet, dans l'ordre :
  1. analyse des données brutes (avant nettoyage) et importance avant préparation ;
  2. (option) comparaison des variantes de prétraitement ;
  3. réglage de tous les modèles en validation croisée sur train.csv ;
  4. choix et sauvegarde du meilleur modèle ;
  5. évaluation sur test.csv, surapprentissage et interprétation ;
  6. figures dans figures/ et tableaux dans results/.

Usage :
    python main.py                 # tout sauf la comparaison des prétraitements
    python main.py --experiments   # tout, comparaison des prétraitements incluse
"""

import argparse
import os

# Une seule thread BLAS par processus : sinon chaque processus de la validation
# croisée lance autant de threads que de cœurs et la mémoire s'épuise.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pandas as pd
import sklearn

from src import eda, plots
from src.data import load_dataset, split_features_target
from src.evaluate import (compare_on_test, confusion_table, impurity_importances,
                          logistic_coefficients, permutation_importances,
                          satisfaction_rates, test_metrics)
from src.train import (compare_preprocessing, depth_curve, evaluate_stacking,
                       learning_curve_table, select_best, single_feature_baseline,
                       tune_models)
from src.utils import load_config, save_json, save_model, save_table


def parse_args():
    parser = argparse.ArgumentParser(description="Entraîne et compare les modèles de satisfaction.")
    parser.add_argument("--config", default="configs/config.yaml", help="fichier de configuration")
    parser.add_argument("--experiments", action="store_true",
                        help="comparer les variantes de prétraitement définies dans la config")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    paths, data_config = config["paths"], config["data"]
    results, figures = paths["results_dir"], paths["figures_dir"]
    seed = config["seed"]

    # 1. Données brutes : test.csv n'est lu qu'à l'étape 5.
    train_df = load_dataset(paths["train_csv"])
    X_train, y_train = split_features_target(train_df, data_config)
    print(f"Entraînement : {X_train.shape[0]} passagers, {X_train.shape[1]} variables")

    summary, columns = eda.raw_quality_report(train_df, config)
    summary.update(eda.shape_after_preprocessing(X_train, config))
    save_json(summary, f"{results}/raw_quality_summary.json")
    save_table(columns, f"{results}/raw_quality_columns.csv")
    plots.raw_quality(columns, figures)

    corr = eda.correlation_matrix(X_train, y_train, config)
    save_table(corr.round(3), f"{results}/correlations.csv")
    plots.correlation_heatmap(corr, figures)

    mutual_info = eda.mutual_information(X_train, y_train, config)
    save_table(mutual_info, f"{results}/importance_before_preprocessing.csv")
    plots.mutual_information_bars(mutual_info, figures)
    save_table(eda.one_hot_example(X_train), f"{results}/one_hot_example.csv")

    single_feature = config["features"]["single_feature"]
    single_model, single_scores = single_feature_baseline(X_train, y_train, config)
    rates = satisfaction_rates(train_df, data_config["target"], data_config["positive_label"],
                               [single_feature]).loc[single_feature]
    plots.single_feature_rates(rates, single_scores["threshold"], figures)

    # 2. Comparaison des prétraitements (mêmes plis, mêmes modèles).
    if args.experiments:
        comparison = compare_preprocessing(X_train, y_train, config)
        save_table(comparison, f"{results}/preprocessing_comparison.csv")
        print(comparison.round(4).to_string())

    # 3. Réglage de tous les modèles en validation croisée.
    searches, model_summary = tune_models(X_train, y_train, config)
    final_models = {name: search.best_estimator_ for name, search in searches.items()}
    if config["models"].get("stacking", {}).get("enabled"):
        stacking_model, stacking_row = evaluate_stacking(X_train, y_train, config, searches)
        final_models["stacking"] = stacking_model
        model_summary = pd.concat([model_summary,
                                   pd.DataFrame([stacking_row]).set_index("model")])
    save_table(model_summary, f"{results}/model_comparison.csv")
    print(model_summary.drop(columns="best_params").round(4).to_string())

    # 4. Choix du modèle final : meilleur F1 de validation croisée, et à égalité
    #    (écart < selection_tolerance), le plus rapide à entraîner.
    best_name, tied = select_best(model_summary, config["evaluation"]["refit_metric"],
                                  config["evaluation"]["selection_tolerance"])
    print(f"À égalité en validation croisée : {', '.join(tied)}")
    best_model = final_models[best_name]
    save_model(best_model, paths["model"])
    print(f"Modèle retenu : {best_name}")
    plots.model_comparison(model_summary, best_name, figures)
    plots.overfitting_gap(model_summary, figures)

    # 5. Évaluation sur test.csv (le choix est déjà fait).
    X_test, y_test = split_features_target(load_dataset(paths["test_csv"]), data_config)
    test_table, roc = compare_on_test(final_models, X_test, y_test)
    test_table.loc["single_feature"] = test_metrics(single_model, X_test[[single_feature]], y_test)
    save_table(test_table, f"{results}/test_comparison.csv")
    save_table(roc, f"{results}/roc_curves.csv")
    plots.metrics_heatmap(test_table.drop(index="single_feature"), figures)
    roc_models = list(dict.fromkeys([best_name, "random_forest", "logistic_regression",
                                     "decision_tree"]))
    plots.roc_curves(roc, [m for m in roc_models if m in final_models][:4], figures)

    confusion = confusion_table(best_model, X_test, y_test)
    save_table(confusion, f"{results}/confusion_matrix.csv")
    plots.confusion(confusion, best_name, figures)
    save_json({"model": best_name,
               "params": model_summary.loc[best_name, "best_params"],
               "tied_in_cross_validation": tied,
               "test_metrics": test_table.loc[best_name].to_dict(),
               "single_feature_baseline": {"feature": single_feature,
                                           "rule": f"{single_feature} > {single_scores['threshold']}",
                                           "cv": single_scores,
                                           "test": test_table.loc["single_feature"].to_dict()},
               "sklearn_version": sklearn.__version__},
              f"{results}/test_metrics.json")
    print(test_table.round(4).to_string())

    # 6. Surapprentissage : profondeur d'un arbre et courbe d'apprentissage.
    curve = depth_curve(X_train, y_train, config)
    save_table(curve, f"{results}/depth_curve.csv")
    chosen_depth = searches["decision_tree"].best_params_.get("classifier__max_depth") \
        if "decision_tree" in searches else None
    plots.depth_curve(curve, chosen_depth, figures)
    curve_name = best_name if best_name != "stacking" else "random_forest"
    learning = learning_curve_table(final_models[curve_name], X_train, y_train, config)
    save_table(learning, f"{results}/learning_curve.csv")
    plots.learning_curve(learning, curve_name, figures)

    # 7. Interprétation du modèle retenu.
    importances = permutation_importances(best_model, X_test, y_test,
                                          config["evaluation"]["permutation_repeats"], seed,
                                          n_jobs=config.get("n_jobs", 1))
    save_table(importances, f"{results}/permutation_importance.csv")
    plots.importance_bars(importances, "Importance après préparation : permutation sur test.csv",
                          "11_importance_apres_preparation", figures)
    if "logistic_regression" in final_models:
        save_table(logistic_coefficients(final_models["logistic_regression"]),
                   f"{results}/logistic_coefficients.csv")
    if "random_forest" in final_models:
        save_table(impurity_importances(final_models["random_forest"]),
                   f"{results}/random_forest_importances.csv")
    save_table(satisfaction_rates(train_df, data_config["target"], data_config["positive_label"],
                                  [single_feature, "Inflight wifi service", "Type of Travel",
                                   "Class", "Customer Type"]),
               f"{results}/satisfaction_rates.csv")
    print(f"Modèle sauvegardé dans {paths['model']}, résultats dans {results}/, "
          f"figures dans {figures}/")


if __name__ == "__main__":
    main()
