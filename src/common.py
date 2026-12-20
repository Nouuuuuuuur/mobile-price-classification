"""Fonctions partagées par tous les notebooks (chemins, MLflow, entraînement)."""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import mlflow, mlflow.sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "train.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"
SEED = 42
TARGET = "price_range"
CLASS_NAMES = ["bas coût", "moyen", "élevé", "très élevé"]
EXPERIMENT = "mobile_price_classification"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def setup_mlflow():
    """Base MLflow locale à la racine du projet (ignorée par git)."""
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)


def load_split():
    """Charge le split train/test produit par le notebook 02 (variables retenues)."""
    X_tr = pd.read_csv(PROCESSED / "X_train.csv")
    X_te = pd.read_csv(PROCESSED / "X_test.csv")
    y_tr = pd.read_csv(PROCESSED / "y_train.csv")[TARGET]
    y_te = pd.read_csv(PROCESSED / "y_test.csv")[TARGET]
    return X_tr, X_te, y_tr, y_te


def run_model(name, estimator, grid, owner, X_tr, X_te, y_tr, y_te, scale=True):
    """GridSearchCV (CV 5 plis, F1 macro) + évaluation test + log MLflow + export JSON.

    La standardisation est dans le Pipeline : ajustée sur le train uniquement.
    `grid` utilise le préfixe `clf__` (ex. {"clf__C": [1, 10]}).
    """
    setup_mlflow()
    steps = ([("scaler", StandardScaler())] if scale else []) + [("clf", estimator)]
    pipe = Pipeline(steps)
    with mlflow.start_run(run_name=name):
        gs = GridSearchCV(pipe, grid, cv=CV, scoring="f1_macro", n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        cv_acc = cross_val_score(best, X_tr, y_tr, cv=CV, scoring="accuracy")

        pred = best.predict(X_te)
        acc = accuracy_score(y_te, pred)
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro")
        p_c, r_c, f_c, _ = precision_recall_fscore_support(y_te, pred, average=None)

        params = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        metrics = {"cv_f1_macro": gs.best_score_, "cv_accuracy_mean": cv_acc.mean(),
                   "cv_accuracy_std": cv_acc.std(), "test_accuracy": acc,
                   "test_precision_macro": p, "test_recall_macro": r, "test_f1_macro": f}
        for c in range(4):
            metrics[f"test_f1_class{c}"] = f_c[c]
            metrics[f"test_precision_class{c}"] = p_c[c]
            metrics[f"test_recall_class{c}"] = r_c[c]

        mlflow.set_tags({"model": name, "owner": owner})
        mlflow.log_params({"seed": SEED, "n_features": X_tr.shape[1], **params})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        cm = confusion_matrix(y_te, pred)
        fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name} - matrice de confusion"); plt.xticks(rotation=30)
        plt.tight_layout()
        fig_path = FIGURES / f"cm_{name}.png"
        plt.savefig(fig_path, dpi=110); plt.show()
        mlflow.log_artifact(str(fig_path))
        report = classification_report(y_te, pred, target_names=CLASS_NAMES, digits=3)
        mlflow.log_text(report, f"report_{name}.txt")
        mlflow.sklearn.log_model(best, name="model", input_example=X_tr.iloc[:2],
                                 serialization_format="cloudpickle")

    out = {"model": name, "owner": owner, "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v)) for k, v in params.items()},
           "metrics": {k: float(v) for k, v in metrics.items()}, "confusion_matrix": cm.tolist()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(report)
    print(f"{name}: CV-F1={gs.best_score_:.4f} | test-acc={acc:.4f} | test-F1={f:.4f}")
    return best, out
