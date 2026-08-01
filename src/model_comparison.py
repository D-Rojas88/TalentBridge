"""
TalentBridge - Comparación Clasificador vs. Regresor

Motivación: el clasificador (GradientBoostingClassifier, train_model.py)
predice Match/No-match a partir de una etiqueta binaria — por diseño,
su probabilidad tiende a "aplastarse" hacia 0 o 1, lo cual limita qué
tan bien puede correlacionar en ORDEN con un puntaje continuo como el
de la fórmula glass-box (ver score_harmonization.py, correlación
modesta ~0.29).

Este script entrena un GradientBoostingRegressor sobre el mismo
conjunto de features, pero prediciendo directamente `true_compat_score`
(el puntaje continuo con el que se generaron los datos), y compara
ambos modelos en 3 dimensiones:
  1. F1 (criterio técnico de éxito del anteproyecto, >= 0.75)
  2. Métricas de ranking (Precision@k, NDCG@k, MRR)
  3. Correlación con la fórmula glass-box (compatibility_score)

Usa el mismo split por vacante (GroupShuffleSplit, random_state=42)
que el resto del pipeline, para que la comparación sea justa.
"""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score

from features import (build_features, load_taxonomy, compatibility_score,
                       profile_fit, FEATURE_COLUMNS)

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


def ranking_metrics_for_scores(test_feats, score_col, k_values=K_VALUES):
    all_metrics = []
    for _, group in test_feats.groupby("vacante_id"):
        g = group.sort_values(score_col, ascending=False)
        relevances = g["match"].tolist()
        if sum(relevances) == 0:
            continue
        m = {}
        for k in k_values:
            k_eff = min(k, len(relevances))
            top_k = relevances[:k_eff]
            m[f"precision@{k}"] = sum(top_k) / k_eff
            m[f"ndcg@{k}"] = ndcg_at_k(relevances, k)
        first_rank = next((i + 1 for i, r in enumerate(relevances) if r == 1), None)
        m["mrr"] = 1.0 / first_rank if first_rank else 0.0
        all_metrics.append(m)
    df = pd.DataFrame(all_metrics)
    out = {}
    for k in k_values:
        out[f"precision@{k}"] = round(df[f"precision@{k}"].mean(), 4)
        out[f"ndcg@{k}"] = round(df[f"ndcg@{k}"].mean(), 4)
    out["mrr"] = round(df["mrr"].mean(), 4)
    return out


def glassbox_scores_for(pairs, candidatos, vacantes):
    cand_lookup = candidatos.set_index("candidato_id")
    vac_lookup = vacantes.set_index("vacante_id")
    scores = []
    for _, row in pairs.iterrows():
        cand = cand_lookup.loc[row["candidato_id"]]
        vac = vac_lookup.loc[row["vacante_id"]]
        cand_skills = json.loads(cand["habilidades"])
        req_skills = json.loads(vac["habilidades_requeridas"])
        graduacion_ok = profile_fit(cand["anio_graduacion"], vac["anio_graduacion_buscado"])
        final, _, _ = compatibility_score(
            cand_skills, req_skills, graduacion_ok=graduacion_ok,
            semillero_investigacion=bool(cand.get("semillero_investigacion", 0)),
            liderazgo_estudiantil=bool(cand.get("liderazgo_estudiantil", 0)),
            deporte_competitivo=bool(cand.get("deporte_competitivo", 0)),
        )
        scores.append(final)
    return np.array(scores)


def main():
    pairs = pd.read_csv(DATA_DIR / "pares_candidato_vacante.csv")
    candidatos = pd.read_csv(DATA_DIR / "candidatos.csv")
    vacantes = pd.read_csv(DATA_DIR / "vacantes.csv")
    taxonomy = load_taxonomy(DATA_DIR / "skill_taxonomy.json")

    feats = build_features(pairs, taxonomy, candidatos=candidatos, vacantes=vacantes)
    feats["true_compat_score"] = pairs["true_compat_score"].values
    X = feats[FEATURE_COLUMNS]
    y_clas = feats["match"]
    y_reg = feats["true_compat_score"]
    groups = feats["vacante_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y_clas, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_clas_train, y_clas_test = y_clas.iloc[train_idx], y_clas.iloc[test_idx]
    y_reg_train = y_reg.iloc[train_idx]

    test_feats = feats.iloc[test_idx].copy()
    glassbox_test = glassbox_scores_for(
        pairs.iloc[test_idx], candidatos, vacantes
    )

    # --- Modelo 1: Clasificador (el que ya existe en producción) ---
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42)
    clf.fit(X_train, y_clas_train)
    clf_proba = clf.predict_proba(X_test)[:, 1]
    clf_pred = (clf_proba >= 0.5).astype(int)

    # --- Modelo 2: Regresor (predice el puntaje continuo directamente) ---
    reg = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42)
    reg.fit(X_train, y_reg_train)
    reg_score = np.clip(reg.predict(X_test), 0, 1)
    reg_pred = (reg_score >= 0.5).astype(int)  # umbral derivado, para comparar F1 en igualdad de condiciones

    resultados = {}
    for nombre, scores, preds in [("clasificador", clf_proba, clf_pred), ("regresor", reg_score, reg_pred)]:
        f1 = f1_score(y_clas_test, preds)
        auc = roc_auc_score(y_clas_test, scores)
        precision = precision_score(y_clas_test, preds)
        recall = recall_score(y_clas_test, preds)

        test_feats["_score"] = scores
        ranking = ranking_metrics_for_scores(test_feats, "_score")

        rho, p_rho = spearmanr(glassbox_test, scores)
        r, p_r = pearsonr(glassbox_test, scores)

        resultados[nombre] = {
            "f1": round(f1, 4), "auc": round(auc, 4),
            "precision": round(precision, 4), "recall": round(recall, 4),
            **{f"ranking_{k}": v for k, v in ranking.items()},
            "spearman_vs_glassbox": round(rho, 4),
            "pearson_vs_glassbox": round(r, 4),
        }

    print("=" * 78)
    print(f"{'Métrica':<28} {'Clasificador':>20} {'Regresor':>20}")
    print("=" * 78)
    for key in resultados["clasificador"]:
        c = resultados["clasificador"][key]
        r = resultados["regresor"][key]
        flag = "  <-- mejor" if r > c else ("  <-- mejor" if key == "f1" and c > r else "")
        print(f"{key:<28} {c:>20} {r:>20}")

    print("\n" + "=" * 78)
    print("VEREDICTO")
    print("=" * 78)
    cumple_clf = resultados["clasificador"]["f1"] >= 0.75
    cumple_reg = resultados["regresor"]["f1"] >= 0.75
    print(f"Clasificador cumple F1>=0.75: {cumple_clf}")
    print(f"Regresor (umbral 0.5) cumple F1>=0.75: {cumple_reg}")
    print(f"Correlación con glass-box — clasificador: {resultados['clasificador']['spearman_vs_glassbox']}"
          f"  vs. regresor: {resultados['regresor']['spearman_vs_glassbox']}")

    if cumple_reg and resultados["regresor"]["spearman_vs_glassbox"] > resultados["clasificador"]["spearman_vs_glassbox"]:
        print("\n-> El REGRESOR cumple el criterio técnico Y correlaciona mejor con la")
        print("   fórmula glass-box. Es candidato a reemplazar al clasificador como modelo")
        print("   principal, o presentarse junto a él.")
    elif not cumple_reg:
        print("\n-> El regresor NO cumple el criterio técnico (F1>=0.75) al binarizarlo con")
        print("   umbral 0.5. Se recomienda mantener el clasificador como modelo principal")
        print("   y reportar el regresor solo como análisis complementario de armonización.")
    else:
        print("\n-> Ambos cumplen el criterio; la mejora de correlación no es suficiente")
        print("   para justificar el cambio. Se recomienda mantener el clasificador.")

    with open(MODELS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado en {MODELS_DIR / 'model_comparison.json'}")

    joblib.dump(reg, MODELS_DIR / "regression_model.joblib")
    print(f"Modelo de regresión guardado en {MODELS_DIR / 'regression_model.joblib'}")


if __name__ == "__main__":
    main()
