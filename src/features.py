"""
TalentBridge - Feature engineering
Convierte cada par candidato-vacante en un vector de variables:
overlap ponderado global, overlap por categoría de habilidad,
número de habilidades faltantes y brecha de experiencia.
"""
import json
import numpy as np
import pandas as pd

CATEGORIES = [
    "data_science_analysis", "artificial_intelligence", "software_programming",
    "web_development", "cloud_computing", "productivity_software",
    "working_with_people", "self_management", "innovation_creativity",
]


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
PROFILE_MISMATCH_PENALTY = 0.05  # penalización multiplicativa por cada criterio de perfil académico que no coincide
# (bajada de 0.15 a 0.05 tras medir la armonización con el modelo: una
# penalización más fuerte que la que el modelo puede aprender de forma
# sostenible sin sacrificar F1 hacía que el puntaje visible y la
# predicción del modelo divergieran demasiado en el orden de los pares)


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
    habilidades, menos penalización por ausencia total, modulado
    además por disponibilidad (año de graduación buscado). La carrera
    NO penaliza el puntaje — se muestra en la interfaz como dato de
    contexto, pero no filtra ni castiga el match, por coherencia con el
    enfoque de skills-first hiring que fundamenta el proyecto (exigir
    coincidencia exacta de carrera reproduce el filtro por credenciales
    que este tipo de plataformas busca evitar). El puntaje de
    habilidades sigue siendo el factor dominante.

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

    _carrera_ok, graduacion_ok = profile_ok  # carrera_ok se ignora a propósito (ver docstring)
    profile_multiplier = 1.0
    if not graduacion_ok:
        profile_multiplier -= PROFILE_MISMATCH_PENALTY
    final = max(0.0, skills_score * profile_multiplier)
    return final, raw, penalty


def build_features(pairs: pd.DataFrame, taxonomy: dict, candidatos: pd.DataFrame = None, vacantes: pd.DataFrame = None) -> pd.DataFrame:
    """Si se proveen `candidatos` y `vacantes`, se agregan dos features
    adicionales (carrera_ok, graduacion_ok) que reflejan el ajuste de
    perfil académico — la misma señal que usa la fórmula glass-box
    (compatibility_score). Sin esto, el modelo nunca "veía" el perfil
    académico y por lo tanto no podía coincidir con el puntaje que el
    usuario observa en la interfaz (hallazgo de la revisión con el
    director: baja correlación entre el modelo y la fórmula visible)."""
    cat_map = skill_category_map(taxonomy)
    cand_lookup = candidatos.set_index("candidato_id") if candidatos is not None else None
    vac_lookup = vacantes.set_index("vacante_id") if vacantes is not None else None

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

        profile_feats = {}
        if "carrera_ok" in row.index and pd.notna(row.get("carrera_ok")):
            profile_feats = {"carrera_ok": int(row["carrera_ok"]), "graduacion_ok": int(row["graduacion_ok"])}
        elif cand_lookup is not None and vac_lookup is not None:
            c_row = cand_lookup.loc[row["candidato_id"]]
            v_row = vac_lookup.loc[row["vacante_id"]]
            carrera_ok, graduacion_ok = profile_fit(
                c_row["carrera"], c_row["anio_graduacion"],
                v_row["carrera_requerida"], v_row["anio_graduacion_buscado"],
            )
            profile_feats = {"carrera_ok": int(carrera_ok), "graduacion_ok": int(graduacion_ok)}

        feats.append({
            "candidato_id": row["candidato_id"],
            "vacante_id": row["vacante_id"],
            "overlap_weighted": overlap_weighted,
            "coverage_ratio": coverage_ratio,
            "n_missing": n_missing,
            "exp_gap_meses": row["exp_gap_meses"],
            **cat_scores,
            **profile_feats,
            "match": row["match"],
        })
    return pd.DataFrame(feats)


FEATURE_COLUMNS = [
    "overlap_weighted", "coverage_ratio", "n_missing", "exp_gap_meses",
    *[f"overlap_{c}" for c in CATEGORIES],
    "graduacion_ok",
]
# Nota de diseño: carrera_ok NO se incluye como variable del modelo.
# No es una omisión por descuido: es una decisión metodológica explícita,
# consistente con el enfoque de skills-first hiring del proyecto. 