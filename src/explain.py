"""
TalentBridge - Módulo de explicabilidad (XAI)

Enfoque: modelo interpretable por diseño ("glass box") en lugar de
explicaciones post-hoc sobre una caja negra. El puntaje de
compatibilidad se descompone de forma auditable en la contribución de
cada habilidad requerida, lo cual es más trazable para el usuario final
(estudiante/empresa) que una atribución tipo SHAP, y evita la
dependencia externa de esa librería.

Salidas:
  - Puntaje global de compatibilidad (predicción del modelo)
  - Contribución de cada habilidad requerida al puntaje
  - Brechas de habilidades (requeridas y no cubiertas / cubiertas parcialmente)
  - Recomendaciones de mejora priorizadas por impacto potencial
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import build_features, load_taxonomy, skill_category_map, compatibility_score, profile_fit, FEATURE_COLUMNS

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

GAP_THRESHOLD = 0.8  # nivel mínimo para considerar la habilidad "cubierta" (verde)

RECOMMENDATION_TEMPLATES = {
    "data_science_analysis": "Refuerza {skill} con el curso de Analítica de Datos de la Universidad EAN, o 'Google Data Analytics' en Coursera.",
    "artificial_intelligence": "Profundiza en {skill} con la línea de Inteligencia Artificial de la Universidad EAN, o el curso de Machine Learning de Andrew Ng en Coursera.",
    "software_programming": "Practica {skill} en el laboratorio de programación de la Universidad EAN, o con ejercicios guiados en freeCodeCamp.",
    "web_development": "Desarrolla {skill} con proyectos guiados en OpenClassrooms o freeCodeCamp, o el laboratorio web de la Universidad EAN.",
    "cloud_computing": "Obtén una certificación de fundamentos en {skill} mediante AWS Skill Builder / Microsoft Learn (gratuitos), o el curso de Cloud Computing de la Universidad EAN.",
    "productivity_software": "Refuerza {skill} con los cursos de ofimática avanzada de la Universidad EAN, o rutas guiadas en LinkedIn Learning.",
    "working_with_people": "Desarrolla {skill} en los talleres del Centro de Desarrollo Profesional de la Universidad EAN, o proyectos colaborativos estudiantiles.",
    "self_management": "Fortalece {skill} con los talleres de desarrollo personal de la Universidad EAN, o recursos de autogestión en Coursera.",
    "innovation_creativity": "Practica {skill} en retos de innovación de la Universidad EAN, o cursos de pensamiento analítico en Coursera.",
}


def explain_pair(candidate_skills: dict, required_skills: dict, model, taxonomy: dict,
                  cand_anio_graduacion: int = None, req_anio_graduacion: int = None,
                  semillero_investigacion: bool = False, liderazgo_estudiantil: bool = False,
                  deporte_competitivo: bool = False):
    """cand_anio_graduacion / req_anio_graduacion: año de graduación del
    candidato y el que busca la vacante. semillero_investigacion /
    liderazgo_estudiantil: señales del candidato apropiadas para
    primer empleo/prácticas (ver compatibility_score). Si no se dan,
    se asume que la disponibilidad encaja y no hay bono — útil para
    pruebas rápidas. La carrera NO participa en este cálculo: es dato
    de contexto informativo que se muestra aparte en la interfaz, no
    un criterio de ajuste de perfil (ver features.py, profile_fit)."""
    cat_map = skill_category_map(taxonomy)
    total_w = sum(required_skills.values()) or 1e-9

    breakdown = []
    gaps = []
    for skill, importance in sorted(required_skills.items(), key=lambda x: -x[1]):
        level = candidate_skills.get(skill, 0.0)
        contribution = (importance * level) / total_w
        covered = level >= GAP_THRESHOLD
        breakdown.append({
            "habilidad": skill,
            "importancia_requerida": round(importance, 2),
            "nivel_candidato": round(level, 2),
            "contribucion_al_puntaje": round(contribution, 4),
            "cubierta": covered,
        })
        if not covered:
            gaps.append({
                "habilidad": skill,
                "categoria": cat_map.get(skill, "otra"),
                "importancia": importance,
                "nivel_actual": level,
            })

    # Ordenar brechas por severidad: primero las de ausencia total
    # (nivel 0, más graves), luego las parciales — dentro de cada grupo,
    # por importancia descendente. Antes se ordenaban solo por
    # importancia, lo que podía mostrar una brecha parcial como
    # "principal" aunque hubiera otra con ausencia total pero menor peso.
    gaps.sort(key=lambda g: (g["nivel_actual"] > 0, -g["importancia"]))

    # Recomendaciones: priorizadas por severidad (igual criterio que arriba)
    gaps_sorted = gaps[:3]
    recommendations = []
    for g in gaps_sorted:
        template = RECOMMENDATION_TEMPLATES.get(g["categoria"], "Refuerza {skill}.")
        recommendations.append(template.format(skill=g["habilidad"]))
    if not recommendations:
        recommendations.append("El perfil cubre todas las habilidades requeridas; mantener actualización continua.")

    # Ajuste de disponibilidad (año de graduación)
    if cand_anio_graduacion is not None and req_anio_graduacion is not None:
        graduacion_ok = profile_fit(cand_anio_graduacion, req_anio_graduacion)
    else:
        graduacion_ok = True

    # Puntaje de habilidades: promedio ponderado menos penalización
    # explícita por ausencia total, modulado por disponibilidad (ver
    # compatibility_score). Es el mismo cálculo usado para ordenar la
    # lista de vacantes sugeridas, así que nunca se contradice entre
    # pantallas.
    puntaje_habilidades, puntaje_bruto, penalizacion = compatibility_score(
        candidate_skills, required_skills, graduacion_ok=graduacion_ok,
        semillero_investigacion=semillero_investigacion, liderazgo_estudiantil=liderazgo_estudiantil,
        deporte_competitivo=deporte_competitivo,
    )

    # Predicción del modelo entrenado (regresor), como validación
    # adicional (usada para el criterio técnico F1 >= 0.75), pero no
    # como el número principal que ve el usuario.
    pair_df = pd.DataFrame([{
        "candidato_id": "tmp", "vacante_id": "tmp",
        "candidato_habilidades": json.dumps(candidate_skills, ensure_ascii=False),
        "vacante_habilidades": json.dumps(required_skills, ensure_ascii=False),
        "exp_gap_meses": 0, "match": 0,
        "graduacion_ok": int(graduacion_ok),
        "semillero_investigacion": int(semillero_investigacion),
        "liderazgo_estudiantil": int(liderazgo_estudiantil),
        "deporte_competitivo": int(deporte_competitivo),
    }])
    feat_df = build_features(pair_df, taxonomy)
    X = feat_df[FEATURE_COLUMNS]
    # Modelo de REGRESIÓN: predict() da directamente el puntaje continuo
    # estimado (0-1), no una probabilidad de clase. Se deriva la
    # clasificación Match/No-match con el mismo umbral (0.5) usado para
    # generar la etiqueta en generate_data.py.
    puntaje_modelo = float(np.clip(model.predict(X)[0], 0, 1))
    prediccion = "Match" if puntaje_modelo >= 0.5 else "No match"

    # Brecha crítica: habilidad requerida donde el candidato tiene nivel
    # 0 (ausencia total, no solo "desarrollo insuficiente"). Aunque el
    # puntaje ponderado global sea alto por otras habilidades de mayor
    # peso, esto se marca aparte porque una ausencia total de una
    # habilidad pedida es una señal de riesgo distinta a un nivel bajo.
    brechas_criticas = [g["habilidad"] for g in gaps if g["nivel_actual"] == 0]

    return {
        "puntaje_compatibilidad": round(float(puntaje_habilidades), 4),
        "puntaje_bruto": round(float(puntaje_bruto), 4),
        "penalizacion_aplicada": round(float(penalizacion), 4),
        "graduacion_ok": graduacion_ok,
        "semillero_investigacion": semillero_investigacion,
        "liderazgo_estudiantil": liderazgo_estudiantil,
        "deporte_competitivo": deporte_competitivo,
        "prediccion_modelo": prediccion,
        "puntaje_modelo": round(puntaje_modelo, 4),
        "confianza_modelo": round(puntaje_modelo if prediccion == "Match" else 1 - puntaje_modelo, 4),
        "brechas_criticas": brechas_criticas,
        "desglose_por_habilidad": breakdown,
        "brechas": gaps,
        "recomendaciones": recommendations,
    }


def demo():
    model = joblib.load(MODELS_DIR / "matching_model.joblib")
    taxonomy = load_taxonomy(DATA_DIR / "skill_taxonomy.json")

    candidate_skills = {"Python": 0.9, "SQL": 0.7, "Comunicación": 0.8, "Excel avanzado": 0.6}
    required_skills = {"Python": 1.0, "Machine Learning": 0.9, "SQL": 0.7, "Comunicación": 0.5}

    result = explain_pair(candidate_skills, required_skills, model, taxonomy)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    demo()
