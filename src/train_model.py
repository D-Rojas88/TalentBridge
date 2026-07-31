"""
TalentBridge - Entrenamiento del modelo de matching candidato-vacante.

MODELO DE REGRESIÓN (GradientBoostingRegressor), no clasificador.
Cambio de diseño justificado en src/model_comparison.py: un regresor
que predice el puntaje continuo (`true_compat_score`) directamente
correlaciona notablemente mejor con la fórmula glass-box que ve el
usuario (Spearman 0.36 vs. 0.26 del clasificador original), con F1,
AUC y métricas de ranking iguales o mejores en todos los casos. El
criterio técnico de éxito del anteproyecto (F1 >= 0.75) se sigue
evaluando correctamente: se binariza la predicción continua del
regresor con el mismo umbral (0.5) que define la etiqueta "match" en
los datos.

La división train/test se hace por VACANTE (GroupShuffleSplit), no por
par aleatorio: una misma vacante no puede aparecer parcialmente en
entrenamiento y parcialmente en prueba. Esto evita que el modelo "vea"
información de una vacante durante el entrenamiento y luego sea
evaluado con esa misma vacante en el conjunto de prueba, lo cual
haría que el desempeño reportado fuera optimista de forma artificial.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (f1_score, roc_auc_score, precision_score,
                              recall_score, confusion_matrix, classification_report,
                              r2_score, mean_absolute_error)

from features import build_features, load_taxonomy, FEATURE_COLUMNS

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

MATCH_THRESHOLD = 0.5  # mismo umbral usado para generar la etiqueta "match" en generate_data.py


def main():
    pairs = pd.read_csv(DATA_DIR / "pares_candidato_vacante.csv")
    candidatos = pd.read_csv(DATA_DIR / "candidatos.csv")
    vacantes = pd.read_csv(DATA_DIR / "vacantes.csv")
    taxonomy = load_taxonomy(DATA_DIR / "skill_taxonomy.json")

    feats = build_features(pairs, taxonomy, candidatos=candidatos, vacantes=vacantes)
    feats["true_compat_score"] = pairs["true_compat_score"].values
    X = feats[FEATURE_COLUMNS]
    y_reg = feats["true_compat_score"]  # target de regresión: puntaje continuo
    y_clas = feats["match"]             # solo para reportar métricas de clasificación
    groups = feats["vacante_id"]        # división por vacante, no por par individual

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y_reg, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_reg_train, y_reg_test = y_reg.iloc[train_idx], y_reg.iloc[test_idx]
    y_clas_test = y_clas.iloc[test_idx]

    # Verificación explícita de que no hay fuga de datos entre conjuntos
    train_vacantes = set(groups.iloc[train_idx])
    test_vacantes = set(groups.iloc[test_idx])
    overlap = train_vacantes & test_vacantes
    assert len(overlap) == 0, f"Fuga de datos: {len(overlap)} vacantes en ambos conjuntos"

    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42
    )
    model.fit(X_train, y_reg_train)

    y_score = np.clip(model.predict(X_test), 0, 1)
    y_pred_bin = (y_score >= MATCH_THRESHOLD).astype(int)

    metrics = {
        "model_type": "GradientBoostingRegressor",
        "f1": round(f1_score(y_clas_test, y_pred_bin), 4),
        "auc": round(roc_auc_score(y_clas_test, y_score), 4),
        "precision": round(precision_score(y_clas_test, y_pred_bin), 4),
        "recall": round(recall_score(y_clas_test, y_pred_bin), 4),
        "r2": round(r2_score(y_reg_test, y_score), 4),
        "mae": round(mean_absolute_error(y_reg_test, y_score), 4),
        "confusion_matrix": confusion_matrix(y_clas_test, y_pred_bin).tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_vacantes_train": len(train_vacantes),
        "n_vacantes_test": len(test_vacantes),
        "split_method": "GroupShuffleSplit por vacante_id (sin fuga de datos)",
        "umbral_clasificacion_derivado": MATCH_THRESHOLD,
    }

    print(json.dumps(metrics, indent=2))
    print("\nCriterio técnico de éxito (F1 >= 0.75, derivado del regresor con umbral 0.5):",
          "CUMPLIDO" if metrics["f1"] >= 0.75 else "NO CUMPLIDO")
    print("\n", classification_report(y_clas_test, y_pred_bin, target_names=["No match", "Match"]))
    print(f"R² (ajuste al puntaje continuo real): {metrics['r2']}")
    print(f"MAE (error absoluto medio del puntaje, 0-1): {metrics['mae']}")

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
