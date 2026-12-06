"""Train, compare and save the tumor classifier.

Run:  python -m src.train
Outputs: models/model.joblib and models/meta.json
"""
import json
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("models")
SEED = 42


def load_data():
    """Wisconsin Diagnostic Breast Cancer data, using the 10 'mean' features.
    Target: 1 = malignant, 0 = benign (sklearn's encoding is the reverse)."""
    data = load_breast_cancer(as_frame=True)
    X = data.data.iloc[:, :10].copy()
    X.columns = [c.replace(" ", "_") for c in X.columns]
    y = (data.target == 0).astype(int)
    return X, y


def main():
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    candidates = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=SEED)),
        "gradient_boosting": make_pipeline(StandardScaler(), GradientBoostingClassifier(random_state=SEED)),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = {}
    for name, model in candidates.items():
        scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc")
        cv_scores[name] = {"mean_auc": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}
        print(f"{name:22s} CV AUC {scores.mean():.4f} +/- {scores.std():.4f}")

    best_name = max(cv_scores, key=lambda n: cv_scores[n]["mean_auc"])
    best = candidates[best_name].fit(X_tr, y_tr)

    proba = best.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test = {
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "precision": round(float(precision_score(y_te, pred)), 4),
        "recall": round(float(recall_score(y_te, pred)), 4),
        "f1": round(float(f1_score(y_te, pred)), 4),
    }
    print(f"\nBest: {best_name}\nTest metrics: {test}")

    imp = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=20, random_state=SEED)
    importance = sorted(
        ({"feature": f, "importance": round(float(m), 4)} for f, m in zip(X.columns, imp.importances_mean)),
        key=lambda d: -d["importance"],
    )

    meta = {
        "model": best_name,
        "features": [
            {"name": c, "min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())}
            for c in X.columns
        ],
        "examples": {
            "typical_benign": X[y == 0].median().round(4).to_dict(),
            "typical_malignant": X[y == 1].median().round(4).to_dict(),
        },
        "cv": cv_scores,
        "test_metrics": test,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "feature_importance": importance,
    }
    OUT.mkdir(exist_ok=True)
    joblib.dump(best, OUT / "model.joblib")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved model and metadata to {OUT}/")


if __name__ == "__main__":
    main()
