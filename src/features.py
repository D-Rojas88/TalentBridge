"""
TalentBridge - Feature engineering
Convierte cada par candidato-vacante en un vector de variables:
overlap ponderado global, overlap por categoría de habilidad,
número de habilidades faltantes y brecha de experiencia.
"""
import json
import numpy as np
import pandas as pd

CATEGORIES = ["datos", "ml_ia", "programacion", "cloud", "blandas"]


def load_taxonomy(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def skill_category_map(taxonomy):
    return {s: cat for cat, skills in taxonomy.items() for s in skills}


def weighted_overlap_score(cand_skills: dict, req_skills: dict) -> float:
    """Promedio ponderado simple (usado para las barras individuales por
    habilidad). Por sí solo SUBESTIMA el impacto de una ausencia total,
    ya que solo la diluye según su peso nominal — ver compatibility_score
    para el puntaje final que sí penaliza esto de forma explícita."""
    if not req_skills:
        return 0.0
    total_w = sum(req_skills.values()) or 1e-9
    num = sum(imp * cand_skills.get(sk, 0.0) for sk, imp in req_skills.items())
    return num / total_w


CRITICAL_ABSENCE_PENALTY = 0.5  # penalización extra (como fracción del peso de la habilidad) por cada habilidad requerida con ausencia total
PROFILE_MISMATCH_PENALTY = 0.15  # penalización multiplicativa por cada criterio de perfil académico que no coincide


def profile_fit(cand_carrera: str, cand_anio_graduacion: int, req_carrera: str, req_anio_graduacion: int, tolerancia_anios: int = 0):
    """Evalúa si el candidato encaja en el perfil académico buscado:
    (a) la carrera coincide, o la vacante acepta cualquier carrera afín;
    (b) el año de graduación coincide exactamente con el que busca la
    vacante (sin tolerancia, por decisión explícita del anteproyecto).
    Devuelve (carrera_ok, graduacion_ok)."""
    carrera_ok = (req_carrera == "Cualquier carrera afín") or (cand_carrera == req_carrera)
    graduacion_ok = abs(cand_anio_graduacion - req_anio_graduacion) <= tolerancia_anios
    return carrera_ok, graduacion_ok


def compatibility_score(cand_skills: dict, req_skills: dict, profile_ok: tuple = (True, True)):
    """Puntaje de compatibilidad final: promedio ponderado de
    habilidades, menos penalización por ausencia total, modulado además
    por el ajuste de perfil académico (carrera y año de graduación). El
    puntaje de habilidades sigue siendo el factor dominante; el perfil
    académico ajusta el resultado pero no lo anula.

    Devuelve (puntaje_final, puntaje_bruto, penalizacion_habilidades)."""
    if not req_skills:
        return 0.0, 0.0, 0.0
    total_w = sum(req_skills.values()) or 1e-9
    raw = sum(imp * cand_skills.get(sk, 0.0) for sk, imp in req_skills.items()) / total_w
    penalty = sum(
        (imp / total_w) * CRITICAL_ABSENCE_PENALTY
        for sk, imp in req_skills.items()
        if cand_skills.get(sk, 0.0) == 0
    )
    skills_score = max(0.0, raw - penalty)

    carrera_ok, graduacion_ok = profile_ok
    profile_multiplier = 1.0
    if not carrera_ok:
        profile_multiplier -= PROFILE_MISMATCH_PENALTY
    if not graduacion_ok:
        profile_multiplier -= PROFILE_MISMATCH_PENALTY
    final = max(0.0, skills_score * profile_multiplier)
    return final, raw, penalty


def build_features(pairs: pd.DataFrame, taxonomy: dict) -> pd.DataFrame:
    cat_map = skill_category_map(taxonomy)
    feats = []
    for _, row in pairs.iterrows():
        cand = json.loads(row["candidato_habilidades"])
        req = json.loads(row["vacante_habilidades"])

        total_req_weight = sum(req.values()) or 1e-9
        overlap_weighted = sum(w * cand.get(s, 0.0) for s, w in req.items()) / total_req_weight
        n_req = len(req)
        n_covered = sum(1 for s in req if s in cand)
        coverage_ratio = n_covered / n_req if n_req else 0
        n_missing = n_req - n_covered

        # overlap por categoría (promedio del nivel del candidato en
        # habilidades requeridas de esa categoría)
        cat_scores = {}
        for cat in CATEGORIES:
            req_in_cat = {s: w for s, w in req.items() if cat_map.get(s) == cat}
            if not req_in_cat:
                cat_scores[f"overlap_{cat}"] = 0.0
                continue
            w_sum = sum(req_in_cat.values())
            num = sum(w * cand.get(s, 0.0) for s, w in req_in_cat.items())
            cat_scores[f"overlap_{cat}"] = num / w_sum if w_sum else 0.0

        feats.append({
            "candidato_id": row["candidato_id"],
            "vacante_id": row["vacante_id"],
            "overlap_weighted": overlap_weighted,
            "coverage_ratio": coverage_ratio,
            "n_missing": n_missing,
            "exp_gap_meses": row["exp_gap_meses"],
            **cat_scores,
            "match": row["match"],
        })
    return pd.DataFrame(feats)


FEATURE_COLUMNS = [
    "overlap_weighted", "coverage_ratio", "n_missing", "exp_gap_meses",
    *[f"overlap_{c}" for c in CATEGORIES],
]