"""
TalentBridge - Entrenamiento del modelo de matching candidato-vacante.
Evalúa con F1, AUC, precisión, recall y matriz de confusión, y guarda
el modelo entrenado junto con la importancia de variables.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, roc_auc_score, precision_score,
                              recall_score, confusion_matrix, classification_report)

from features import build_features, load_taxonomy, FEATURE_COLUMNS

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


def main():
    pairs = pd.read_csv(DATA_DIR / "pares_candidato_vacante.csv")
    taxonomy = load_taxonomy(DATA_DIR / "skill_taxonomy.json")

    feats = build_features(pairs, taxonomy)
    X = feats[FEATURE_COLUMNS]
    y = feats["match"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "f1": round(f1_score(y_test, y_pred), 4),
        "auc": round(roc_auc_score(y_test, y_proba), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    print(json.dumps(metrics, indent=2))
    print("\nCriterio técnico de éxito (F1 >= 0.75):",
          "CUMPLIDO" if metrics["f1"] >= 0.75 else "NO CUMPLIDO")
    print("\n", classification_report(y_test, y_pred, target_names=["No match", "Match"]))

    # Importancia de variables (transparencia global del modelo)
    importances = dict(zip(FEATURE_COLUMNS, model.feature_importances_.round(4)))
    importances = dict(sorted(importances.items(), key=lambda x: -x[1]))
    print("\nImportancia de variables:")
    for k, v in importances.items():
        print(f"  {k}: {v}")

    joblib.dump(model, MODELS_DIR / "matching_model.joblib")
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({**metrics, "feature_importances": importances}, f, indent=2, ensure_ascii=False)

    print(f"\nModelo guardado en {MODELS_DIR / 'matching_model.joblib'}")


if __name__ == "__main__":
    main()