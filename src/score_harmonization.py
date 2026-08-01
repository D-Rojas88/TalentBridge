"""
TalentBridge - Armonización glass-box <-> modelo entrenado

El puntaje que ve el usuario (fórmula glass-box)
no es la predicción del modelo Gradient Boosting. Si son distintos,
"explicar la fórmula" no es lo mismo que "explicar el modelo". Antes de
decidir cómo armonizarlos, medimos qué tan de acuerdo están entre sí:
si tienen alta concordancia (ordenan igual a los candidatos/vacantes),
el modelo puede presentarse honestamente como una "validación
cuantitativa" de la fórmula, no como una pieza desconectada.

Se reporta:
  - Correlación de Spearman (¿ordenan igual, aunque los valores difieran?)
  - Correlación de Pearson (¿se relacionan linealmente los valores?)
  - Tasa de acuerdo en la decisión binaria (score glass-box >= 0.5 vs
    predicción del modelo)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

from features import build_features, load_taxonomy, compatibility_score, profile_fit, FEATURE_COLUMNS

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"


def main():
    pairs = pd.read_csv(DATA_DIR / "pares_candidato_vacante.csv")
    candidatos = pd.read_csv(DATA_DIR / "candidatos.csv")
    vacantes = pd.read_csv(DATA_DIR / "vacantes.csv")
    taxonomy = load_taxonomy(DATA_DIR / "skill_taxonomy.json")
    model = joblib.load(MODELS_DIR / "matching_model.joblib")

    feats = build_features(pairs, taxonomy, candidatos=candidatos, vacantes=vacantes)
    X = feats[FEATURE_COLUMNS]
    model_proba = np.clip(model.predict(X), 0, 1)

    cand_lookup = candidatos.set_index("candidato_id")
    vac_lookup = vacantes.set_index("vacante_id")

    glassbox_scores = []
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
        glassbox_scores.append(final)

    glassbox_scores = np.array(glassbox_scores)

    rho, p_spearman = spearmanr(glassbox_scores, model_proba)
    r, p_pearson = pearsonr(glassbox_scores, model_proba)

    glassbox_binary = (glassbox_scores >= 0.5).astype(int)
    model_binary = (model_proba >= 0.5).astype(int)
    agreement = (glassbox_binary == model_binary).mean()

    summary = {
        "spearman_rho": round(float(rho), 4),
        "spearman_p_value": float(p_spearman),
        "pearson_r": round(float(r), 4),
        "pearson_p_value": float(p_pearson),
        "tasa_acuerdo_binario": round(float(agreement), 4),
        "n_pares_evaluados": len(pairs),
    }

    print("=== Concordancia entre el puntaje glass-box y el modelo entrenado ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\nInterpretación:")
    print(f" - Spearman rho={rho:.3f}: qué tan igual ORDENAN ambos puntajes a los pares")
    print(f"   (1.0 = orden idéntico; 0 = sin relación de orden).")
    print(f" - Tasa de acuerdo binario={agreement:.1%}: en qué % de los pares ambos")
    print(f"   puntajes coinciden en clasificar Match vs No-match (umbral 0.5).")

    with open(MODELS_DIR / "score_harmonization.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado en {MODELS_DIR / 'score_harmonization.json'}")


if __name__ == "__main__":
    main()
