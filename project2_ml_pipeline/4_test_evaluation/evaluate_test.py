"""Card 4 - Held-out test evaluation. The test set is used ONCE, here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
import p2_setup  # noqa: E402,F401  (stage folders -> import path)

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # save graphs to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score, precision_score, recall_score)


def evaluate_once(search, n_combos, X_train, X_test, y_train, y_test, base_pred, NUM, CAT):
    """Score the best Pipeline on the test set and collect every number in `results`."""
    best = search.best_estimator_
    pred = best.predict(X_test)

    results = {
        "target": "rain_tomorrow (rain >= 1 mm)",
        "seed": p2_setup.SEED,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "baseline_accuracy": round(accuracy_score(y_train, base_pred), 4),
        "baseline_f1": round(f1_score(y_train, base_pred, zero_division=0), 4),
        "total_fits": n_combos * p2_setup.N_FOLDS,
        "best_params": {k: str(v) for k, v in search.best_params_.items()},
        "cv_f1": round(search.best_score_, 4),
        "test_accuracy": round(accuracy_score(y_test, pred), 4),
        "test_precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "test_recall": round(recall_score(y_test, pred, zero_division=0), 4),
        "test_f1": round(f1_score(y_test, pred, zero_division=0), 4),
    }
    # extra numbers for the website (confusion matrix, model comparison, top features)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    results["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    results["best_model_name"] = type(best.named_steps["model"]).__name__
    cvr = pd.DataFrame(search.cv_results_)
    cvr["model_name"] = cvr["param_model"].map(lambda m: type(m).__name__)
    results["cv_by_model"] = {k: round(float(v), 4) for k, v in cvr.groupby("model_name")["mean_test_score"].max().items()}
    results["n_features_in"] = len(NUM + CAT)
    _m = best.named_steps["model"]
    if hasattr(_m, "feature_importances_"):
        _names = best.named_steps["prep"].get_feature_names_out()
        _imp = pd.Series(_m.feature_importances_, index=_names).sort_values(ascending=False).head(8)
        results["top_features"] = [{"name": n.split("__", 1)[-1], "importance": round(float(v), 4)} for n, v in _imp.items()]

    print("\n=== HELD-OUT TEST SET (touched once) ===")
    print(classification_report(y_test, pred, target_names=["no rain", "rain"], zero_division=0))
    print(f"CV F1 = {results['cv_f1']}   Test F1 = {results['test_f1']}   "
          f"gap = {abs(results['cv_f1'] - results['test_f1']):.3f}")
    print("A small gap means the model generalises. A big gap (CV much higher) means overfitting.")
    return best, pred, results


def save_plots(best, y_test, pred):
    """confusion_matrix.png and feature_importance.png (into ml_output/)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["no rain", "rain"],
                                            cmap="Blues", ax=ax)
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(p2_setup.OUT_DIR / "confusion_matrix.png", dpi=150)

    model = best.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        names = best.named_steps["prep"].get_feature_names_out()
        imp = pd.Series(model.feature_importances_, index=names).sort_values().tail(10)
        fig, ax = plt.subplots(figsize=(6, 4))
        imp.plot.barh(ax=ax)
        ax.set_title("Top 10 most important features")
        fig.tight_layout()
        fig.savefig(p2_setup.OUT_DIR / "feature_importance.png", dpi=150)
