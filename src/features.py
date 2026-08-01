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


def profile_fit(cand_anio_graduacion: int, req_anio_graduacion: int, tolerancia_anios: int = 0) -> bool:
    """Evalúa disponibilidad: si el año de graduación del candidato
    coincide exactamente con el que busca la vacante (sin tolerancia,
    por decisión explícita del anteproyecto). La carrera NO forma parte
    de esta función — es dato de contexto informativo (`disciplina` en
    candidatos.csv, `disciplina_afin` en vacantes.csv), no un criterio
    de ajuste de perfil, por coherencia con el enfoque de skills-first
    hiring del proyecto. Devuelve graduacion_ok (bool)."""
    return abs(cand_anio_graduacion - req_anio_graduacion) <= tolerancia_anios


ACTIVIDAD_BONUS = 0.03  # bono por semillero de investigación / liderazgo estudiantil (cada uno)


def compatibility_score(cand_skills: dict, req_skills: dict, graduacion_ok: bool = True,
                         semillero_investigacion: bool = False, liderazgo_estudiantil: bool = False,
                         deporte_competitivo: bool = False):
    """Puntaje de compatibilidad final: promedio ponderado de
    habilidades, menos penalización por ausencia total, modulado
    además por disponibilidad (año de graduación buscado) y un bono
    moderado por señales apropiadas a un candidato de primer
    empleo/prácticas (semillero de investigación, liderazgo
    estudiantil) — evidencia indirecta de habilidades que no depende
    de experiencia laboral formal, que este público objetivo por
    definición no suele tener. La carrera NO penaliza el puntaje — se
    muestra en la interfaz como dato de contexto, pero no filtra ni
    castiga el match, por coherencia con el enfoque de skills-first
    hiring que fundamenta el proyecto. El puntaje de habilidades sigue
    siendo el factor dominante (el bono está deliberadamente acotado a
    0.03 por señal, para que sea un complemento, no un sustituto).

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

    profile_multiplier = 1.0
    if not graduacion_ok:
        profile_multiplier -= PROFILE_MISMATCH_PENALTY

    actividad_bonus = 0.0
    if semillero_investigacion:
        actividad_bonus += ACTIVIDAD_BONUS
    if liderazgo_estudiantil:
        actividad_bonus += ACTIVIDAD_BONUS
    if deporte_competitivo:
        actividad_bonus += ACTIVIDAD_BONUS

    final = max(0.0, min(1.0, skills_score * profile_multiplier + actividad_bonus))
    return final, raw, penalty


def build_features(pairs: pd.DataFrame, taxonomy: dict, candidatos: pd.DataFrame = None, vacantes: pd.DataFrame = None) -> pd.DataFrame:
    """Si se proveen `candidatos` y `vacantes`, se agrega la feature
    `graduacion_ok` (disponibilidad) — la misma señal que usa la
    fórmula glass-box (compatibility_score). La carrera NO se calcula
    aquí ni es feature del modelo: es dato informativo de contexto
    (columnas `disciplina`/`disciplina_afin`), no criterio de match,
    por coherencia con el enfoque de skills-first hiring del proyecto."""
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
        if "graduacion_ok" in row.index and pd.notna(row.get("graduacion_ok")):
            profile_feats = {"graduacion_ok": int(row["graduacion_ok"])}
        elif cand_lookup is not None and vac_lookup is not None:
            c_row = cand_lookup.loc[row["candidato_id"]]
            v_row = vac_lookup.loc[row["vacante_id"]]
            graduacion_ok = profile_fit(c_row["anio_graduacion"], v_row["anio_graduacion_buscado"])
            profile_feats = {"graduacion_ok": int(graduacion_ok)}

        # Señales apropiadas para candidatos de primer empleo/prácticas
        # (no dependen de experiencia laboral formal, que este público
        # objetivo por definición no suele tener): participación en
        # semillero de investigación y liderazgo estudiantil.
        actividad_feats = {}
        if "semillero_investigacion" in row.index and pd.notna(row.get("semillero_investigacion")):
            actividad_feats = {
                "semillero_investigacion": int(row["semillero_investigacion"]),
                "liderazgo_estudiantil": int(row["liderazgo_estudiantil"]),
                "deporte_competitivo": int(row.get("deporte_competitivo", 0)),
            }
        elif cand_lookup is not None:
            c_row = cand_lookup.loc[row["candidato_id"]]
            actividad_feats = {
                "semillero_investigacion": int(c_row.get("semillero_investigacion", 0)),
                "liderazgo_estudiantil": int(c_row.get("liderazgo_estudiantil", 0)),
                "deporte_competitivo": int(c_row.get("deporte_competitivo", 0)),
            }

        feats.append({
            "candidato_id": row["candidato_id"],
            "vacante_id": row["vacante_id"],
            "overlap_weighted": overlap_weighted,
            "coverage_ratio": coverage_ratio,
            "n_missing": n_missing,
            "exp_gap_meses": row["exp_gap_meses"],
            **cat_scores,
            **profile_feats,
            **actividad_feats,
            "match": row["match"],
        })
    return pd.DataFrame(feats)


FEATURE_COLUMNS = [
    "overlap_weighted", "coverage_ratio", "n_missing", "exp_gap_meses",
    *[f"overlap_{c}" for c in CATEGORIES],
    "graduacion_ok", "semillero_investigacion", "liderazgo_estudiantil", "deporte_competitivo",
]

