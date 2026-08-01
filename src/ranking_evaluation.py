"""
TalentBridge - Evaluación de RANKING (no solo clasificación)

Las métricas de train_model.py (F1, AUC, precisión,
recall) evalúan clasificación binaria de pares candidato-vacante —hoy
derivada de binarizar el puntaje continuo del modelo de regresión con
el umbral 0.5, no de un clasificador nativo—, pero TalentBridge
funciona como un sistema de RECOMENDACIÓN Y ORDENAMIENTO (se muestran
los "top 5" candidatos o vacantes). Un modelo puede tener buen F1 y
aun así ordenar mal dentro de cada lista: F1 solo evalúa aciertos par
por par, nunca el orden relativo entre los candidatos de una misma
vacante. Este script mide específicamente esa capacidad de ranking,
agrupando por vacante (cada vacante = una "consulta" de búsqueda, cada
candidato en el grupo = un resultado a ordenar).

Usa exactamente el mismo split (GroupShuffleSplit, random_state=42) que
train_model.py, para evaluar sobre las mismas 30 vacantes de prueba
nunca vistas en entrenamiento — resultados comparables y reproducibles.
"""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from features import build_features, load_taxonomy, FEATURE_COLUMNS

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

K_VALUES = [3, 5]


def dcg_at_k(relevances, k):
    relevances = relevances[:k]
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances))


def ndcg_at_k(relevances, k):
    dcg = dcg_at_k(relevances, k)
    ideal = sorted(relevances, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_group(group_df, k_values):
    """group_df: filas de un mismo vacante_id, ya ordenadas por score
    predicho descendente. Devuelve dict de metricas para ese grupo."""
    relevances = group_df["match"].tolist()
    n_relevant = sum(relevances)
    if n_relevant == 0:
        return None  # sin un "correcto" que recuperar, no aporta a ranking

    metrics = {}
    for k in k_values:
        k_eff = min(k, len(relevances))
        top_k = relevances[:k_eff]
        metrics[f"precision@{k}"] = sum(top_k) / k_eff
        metrics[f"ndcg@{k}"] = ndcg_at_k(relevances, k)

    # Mean Reciprocal Rank: posicion del primer match real
    first_rank = next((i + 1 for i, r in enumerate(relevances) if r == 1), None)
    metrics["mrr"] = 1.0 / first_rank if first_rank else 0.0
    metrics["group_size"] = len(relevances)
    metrics["n_relevant"] = n_relevant
    return metrics


def main():
    pairs = pd.read_csv(DATA_DIR / "pares_candidato_vacante.csv")
    candidatos = pd.read_csv(DATA_DIR / "candidatos.csv")
    vacantes = pd.read_csv(DATA_DIR / "vacantes.csv")
    taxonomy = load_taxonomy(DATA_DIR / "skill_taxonomy.json")
    model = joblib.load(MODELS_DIR / "matching_model.joblib")

    feats = build_features(pairs, taxonomy, candidatos=candidatos, vacantes=vacantes)
    X = feats[FEATURE_COLUMNS]
    y = feats["match"]
    groups = feats["vacante_id"]

    # Mismo split exacto que train_model.py, para evaluar sobre las
    # mismas vacantes de prueba nunca vistas en entrenamiento.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    _, test_idx = next(splitter.split(X, y, groups=groups))

    test_feats = feats.iloc[test_idx].copy()
    X_test = test_feats[FEATURE_COLUMNS]
    test_feats["score_modelo"] = np.clip(model.predict(X_test), 0, 1)

    all_metrics = []
    for vacante_id, group in test_feats.groupby("vacante_id"):
        group_sorted = group.sort_values("score_modelo", ascending=False)
        result = evaluate_group(group_sorted, K_VALUES)
        if result:
            result["vacante_id"] = vacante_id
            all_metrics.append(result)

    df_metrics = pd.DataFrame(all_metrics)
    print(f"Vacantes de prueba con al menos un match real: {len(df_metrics)} de "
          f"{test_feats['vacante_id'].nunique()} vacantes de prueba totales")
    print()

    summary = {
        "n_vacantes_evaluadas": int(len(df_metrics)),
        "n_vacantes_test_total": int(test_feats["vacante_id"].nunique()),
    }
    for k in K_VALUES:
        summary[f"precision@{k}_promedio"] = round(df_metrics[f"precision@{k}"].mean(), 4)
        summary[f"ndcg@{k}_promedio"] = round(df_metrics[f"ndcg@{k}"].mean(), 4)
    summary["mrr_promedio"] = round(df_metrics["mrr"].mean(), 4)

    print("=== Métricas de RANKING (promedio sobre vacantes de prueba) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    with open(MODELS_DIR / "ranking_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado en {MODELS_DIR / 'ranking_metrics.json'}")

    print("\nInterpretación:")
    print(" - Precision@k: de los k candidatos mejor puntuados por el modelo")
    print("   dentro de cada vacante, qué fracción son match real.")
    print(" - NDCG@k: qué tan cerca está el orden del modelo del orden ideal")
    print("   (matches reales primero), penalizando matches mal rankeados.")
    print(" - MRR: en promedio, en qué posición aparece el primer match real")
    print("   (MRR=1.0 -> siempre en el primer lugar; MRR=0.5 -> en promedio 2do lugar).")


if __name__ == "__main__":
    main()
