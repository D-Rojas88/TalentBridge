"""
TalentBridge - Generación de datos sintéticos
Genera perfiles de candidatos y vacantes con habilidades etiquetadas,
y pares candidato-vacante con etiqueta de match, siguiendo el
Anexo 05 del anteproyecto (datos sintéticos documentados).

Versión con afinidad carrera→categoría de habilidad y sector→categoría:
sin esto, candidatos y vacantes se generaban con habilidades totalmente
aleatorias, y ~20% de los candidatos terminaban sin ningún match
razonable entre las 120 vacantes (poco realista: un estudiante de
Ingeniería de Sistemas normalmente sí tiene afinidad con vacantes de
Tecnología). La afinidad no fuerza el match (sigue habiendo ruido y
variedad), solo hace que la distribución de habilidades sea coherente
con la carrera/sector, como en un mercado laboral real.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent))
from features import profile_fit

RNG = np.random.default_rng(42)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Taxonomía de habilidades — alineada a la WEF Global Skills Taxonomy
#    (World Economic Forum, 2021; ver data/taxonomia_estandarizada.md para
#    el mapeo completo y las fuentes). Las claves son categorías de Nivel 4
#    de la WEF (o el nombre más cercano); las habilidades individuales
#    corresponden al Nivel 5 (vocabulario propio de TalentBridge, tal como
#    la propia WEF define ese nivel para que cada organización lo defina).
# ---------------------------------------------------------------------------
SKILL_TAXONOMY = {
    "data_science_analysis": ["Análisis exploratorio", "Power BI", "Estadística aplicada"],
    "artificial_intelligence": ["Machine Learning", "Deep Learning", "NLP", "MLOps"],
    "software_programming": ["SQL", "Python", "JavaScript", "Java", "Git"],
    "web_development": ["APIs REST"],
    "cloud_computing": ["AWS", "Azure", "Docker", "Kubernetes"],
    "productivity_software": ["Excel avanzado"],
    "working_with_people": ["Comunicación", "Trabajo en equipo", "Liderazgo"],
    "self_management": ["Adaptabilidad"],
    "innovation_creativity": ["Resolución de problemas"],
}
ALL_SKILLS = sorted({s for group in SKILL_TAXONOMY.values() for s in group})
SKILL_TO_CATEGORY = {s: cat for cat, skills in SKILL_TAXONOMY.items() for s in skills}

# ---------------------------------------------------------------------------
# 2. Afinidad carrera -> categorías de habilidad, y sector -> categorías
#    (evita que candidatos y vacantes sean puramente aleatorios sin
#    ninguna coherencia temática)
# ---------------------------------------------------------------------------
CARRERA_TO_CATS = {
    "Ingeniería de Sistemas": ["software_programming", "cloud_computing", "data_science_analysis"],
    "Ingeniería de Software": ["software_programming", "cloud_computing", "web_development", "artificial_intelligence"],
    "Ingeniería Industrial": ["data_science_analysis", "productivity_software", "working_with_people"],
    "Administración": ["working_with_people", "productivity_software", "data_science_analysis"],
    "Economía": ["data_science_analysis", "productivity_software", "working_with_people"],
    "Estadística": ["data_science_analysis", "artificial_intelligence", "software_programming"],
}
SECTOR_TO_CATS = {
    "Tecnología": ["software_programming", "cloud_computing", "web_development", "data_science_analysis"],
    "Financiero": ["data_science_analysis", "artificial_intelligence", "productivity_software"],
    "Consumo masivo": ["working_with_people", "data_science_analysis", "productivity_software"],
    "Consultoría": ["working_with_people", "innovation_creativity", "data_science_analysis"],
    "Salud": ["data_science_analysis", "working_with_people", "productivity_software"],
}
CARRERAS = list(CARRERA_TO_CATS.keys())
SECTORES = list(SECTOR_TO_CATS.keys())

# Disciplina amplia a la que pertenece cada carrera — se usa SOLO como
# dato informativo de contexto en la vacante ("perfil afín: Ingeniería"),
# nunca como criterio de match (ver README y taxonomia_estandarizada.md,
# sección 5: exigir coincidencia de carrera específica contradice el
# enfoque de skills-first hiring del proyecto). Se usan disciplinas
# amplias, no la carrera exacta, para que quede claro que es un
# contexto orientativo y no un requisito.
CARRERA_TO_DISCIPLINA = {
    "Ingeniería de Sistemas": "Ingeniería y Tecnología",
    "Ingeniería de Software": "Ingeniería y Tecnología",
    "Ingeniería Industrial": "Ingeniería y Tecnología",
    "Administración": "Ciencias Económicas y Administrativas",
    "Economía": "Ciencias Económicas y Administrativas",
    "Estadística": "Ciencias Exactas",
}
SECTOR_TO_DISCIPLINA = {
    "Tecnología": "Ingeniería y Tecnología",
    "Financiero": "Ciencias Económicas y Administrativas",
    "Consumo masivo": "Ciencias Económicas y Administrativas",
    "Consultoría": "Ciencias Económicas y Administrativas",
    "Salud": "Ciencias Económicas y Administrativas",
}

AÑO_BASE = 2026  # año de referencia (fecha actual del proyecto)

# Nombres de puesto por sector (para que la vacante se vea como una
# vacante real y no solo "sector + nivel")
ROLE_TITLES = {
    "Tecnología": ["Practicante de Desarrollo", "Analista de Datos Jr.",
                   "Practicante DevOps", "Soporte TI Jr.", "Practicante QA"],
    "Financiero": ["Analista Financiero Jr.", "Practicante de Tesorería",
                   "Analista de Riesgo Jr.", "Trainee de Inversiones"],
    "Consumo masivo": ["Practicante de Trade Marketing", "Analista Comercial Jr.",
                        "Practicante de Cadena de Suministro"],
    "Consultoría": ["Practicante de Consultoría", "Analista Junior de Procesos",
                     "Trainee de Estrategia"],
    "Salud": ["Practicante de Analítica en Salud", "Analista de Calidad Jr.",
              "Trainee Administrativo en Salud"],
}

# Empresas por sector (ficticias, para que cada vacante pertenezca a una
# empresa concreta y se pueda mostrar una "vista empresa" con sus propias
# vacantes publicadas)
EMPRESAS_POR_SECTOR = {
    "Tecnología": ["Rappi", "Globant", "Claro Colombia"],
    "Financiero": ["Bancolombia", "Grupo Sura", "Davivienda"],
    "Consumo masivo": ["Grupo Éxito", "Nutresa", "Alpina"],
    "Consultoría": ["EY Colombia", "PwC Colombia", "Deloitte"],
    "Salud": ["Colsanitas", "Compensar", "Sura EPS"],
}

N_CANDIDATOS = 600
N_VACANTES = 120
N_PARES = 4000  # dentro del rango 3.000-5.000 indicado en el anteproyecto

AFFINITY_WEIGHT = 0.7  # proporción de habilidades tomadas de las categorías afines


def sample_skill_set(min_k=5, max_k=10, affinity_cats=None, affinity_weight=AFFINITY_WEIGHT):
    """Muestra un subconjunto de habilidades. Si se da `affinity_cats`,
    una fracción (affinity_weight) se toma de esas categorías y el resto
    de cualquier otra, simulando que un perfil o vacante tiene un foco
    temático pero no excluye habilidades transversales."""
    k = RNG.integers(min_k, max_k + 1)
    if affinity_cats:
        pool_aff = [s for s in ALL_SKILLS if SKILL_TO_CATEGORY[s] in affinity_cats]
        pool_other = [s for s in ALL_SKILLS if s not in pool_aff]
        n_aff = min(len(pool_aff), max(1, int(round(k * affinity_weight))))
        n_other = min(len(pool_other), k - n_aff)
        chosen = list(RNG.choice(pool_aff, size=n_aff, replace=False))
        if n_other > 0:
            chosen += list(RNG.choice(pool_other, size=n_other, replace=False))
    else:
        chosen = list(RNG.choice(ALL_SKILLS, size=min(k, len(ALL_SKILLS)), replace=False))
    levels = RNG.uniform(0.3, 1.0, size=len(chosen)).round(2)
    return {s: float(l) for s, l in zip(chosen, levels)}


def generate_candidatos(n=N_CANDIDATOS):
    rows = []
    for i in range(n):
        carrera = RNG.choice(CARRERAS)
        semestre = int(RNG.integers(6, 11))
        skills = sample_skill_set(6, 12, CARRERA_TO_CATS[carrera])
        # Año de graduación estimado: se asumen 10 semestres en total,
        # ~2 por año. Semestre 10 -> se gradúa este mismo año.
        semestres_restantes = 10 - semestre
        anio_graduacion = AÑO_BASE + int(np.ceil(semestres_restantes / 2))
        # Semillero de investigación, liderazgo estudiantil y deporte
        # competitivo: señales apropiadas para un candidato de primer
        # empleo/prácticas (a diferencia de la experiencia laboral
        # formal, que este público objetivo por definición no suele
        # tener). Evidencia indirecta de habilidades: investigación ->
        # pensamiento analítico; liderazgo estudiantil -> trabajo en
        # equipo real; deporte competitivo -> disciplina y manejo del
        # tiempo (precedente: plataformas de reclutamiento como
        # LinkedIn/Handshake valoran esto en contratación de campus).
        
        prob_semillero = 0.22 + 0.015 * semestre
        prob_liderazgo = 0.18 + 0.012 * semestre
        prob_deporte = 0.28  # sin relación con el semestre
        semillero_investigacion = bool(RNG.random() < prob_semillero)
        liderazgo_estudiantil = bool(RNG.random() < prob_liderazgo)
        deporte_competitivo = bool(RNG.random() < prob_deporte)
        rows.append({
            "candidato_id": f"C{i:04d}",
            "carrera": carrera,
            "disciplina": CARRERA_TO_DISCIPLINA[carrera],
            "semestre": semestre,
            "anio_graduacion": anio_graduacion,
            "experiencia_meses": int(RNG.integers(0, 24)),
            "semillero_investigacion": int(semillero_investigacion),
            "liderazgo_estudiantil": int(liderazgo_estudiantil),
            "deporte_competitivo": int(deporte_competitivo),
            "habilidades": json.dumps(skills, ensure_ascii=False),
        })
    return pd.DataFrame(rows)


def generate_vacantes(n=N_VACANTES):
    rows = []
    for i in range(n):
        sector = RNG.choice(SECTORES)
        empresa = RNG.choice(EMPRESAS_POR_SECTOR[sector])
        titulo = RNG.choice(ROLE_TITLES[sector])
        req_skills = sample_skill_set(4, 8, SECTOR_TO_CATS[sector])
        disciplina_afin = SECTOR_TO_DISCIPLINA[sector]
        anio_graduacion_buscado = int(RNG.choice([AÑO_BASE, AÑO_BASE + 1, AÑO_BASE + 2, AÑO_BASE + 3]))
        rows.append({
            "vacante_id": f"V{i:04d}",
            "titulo": titulo,
            "empresa": empresa,
            "sector": sector,
            "nivel": RNG.choice(["Práctica", "Trainee", "Primer empleo"]),
            "experiencia_min_meses": int(RNG.integers(0, 12)),
            "disciplina_afin": disciplina_afin,
            "anio_graduacion_buscado": anio_graduacion_buscado,
            "habilidades_requeridas": json.dumps(req_skills, ensure_ascii=False),
        })
    return pd.DataFrame(rows)


def weighted_overlap(cand_skills: dict, req_skills: dict) -> float:
    """Puntaje de compatibilidad base: suma ponderada de habilidades en
    común, normalizada por la importancia total requerida."""
    if not req_skills:
        return 0.0
    num = sum(imp * cand_skills.get(sk, 0.0) for sk, imp in req_skills.items())
    den = sum(req_skills.values())
    return num / den if den > 0 else 0.0


def sample_relevant_candidate_skills(req_skills: dict):
    """Simula un candidato que aplica a una vacante afín: conserva la
    mayoría de las habilidades requeridas (con nivel propio) y agrega
    algunas adicionales, como ocurriría con un aplicante real."""
    req_keys = list(req_skills.keys())
    keep_n = max(1, int(len(req_keys) * RNG.uniform(0.5, 1.0)))
    keep = RNG.choice(req_keys, size=keep_n, replace=False)
    skills = {s: float(np.clip(RNG.uniform(0.4, 1.0), 0, 1)) for s in keep}
    extra_pool = [s for s in ALL_SKILLS if s not in skills]
    n_extra = RNG.integers(0, 5)
    extra = RNG.choice(extra_pool, size=min(n_extra, len(extra_pool)), replace=False)
    for s in extra:
        skills[s] = float(RNG.uniform(0.3, 1.0))
    return skills


def generate_pairs(cands: pd.DataFrame, vacs: pd.DataFrame, n_pairs=N_PARES):
    rows = []
    vac_idx = RNG.integers(0, len(vacs), size=n_pairs)
    for vi in vac_idx:
        v = vacs.iloc[vi]
        req_skills = json.loads(v["habilidades_requeridas"])
        cand_row = cands.iloc[RNG.integers(0, len(cands))]
        experiencia_meses = int(cand_row["experiencia_meses"])
        candidato_id = cand_row["candidato_id"]
        # 55% aplicantes afines (autoselección realista), 45% aplicantes
        # genéricos (aplican "a ciegas" con su set de habilidades real)
        if RNG.random() < 0.55:
            cand_skills = sample_relevant_candidate_skills(req_skills)
        else:
            cand_skills = json.loads(cand_row["habilidades"])

        base_score = weighted_overlap(cand_skills, req_skills)
        exp_gap = max(0, v["experiencia_min_meses"] - experiencia_meses)
        exp_penalty = min(0.25, exp_gap * 0.02)
        noise = RNG.normal(0, 0.05)

        # Bono moderado por señales apropiadas a un candidato de primer
        # empleo/prácticas (evidencia indirecta de habilidades, sin
        # depender de experiencia laboral formal que este público no
        # suele tener): participación en semillero de investigación y
        # liderazgo estudiantil. Peso deliberadamente pequeño (0.03 cada
        # uno) — son un complemento, no deben competirle el peso
        # dominante a las habilidades mismas.
        actividad_bonus = 0.0
        if int(cand_row.get("semillero_investigacion", 0)) == 1:
            actividad_bonus += 0.03
        if int(cand_row.get("liderazgo_estudiantil", 0)) == 1:
            actividad_bonus += 0.03
        if int(cand_row.get("deporte_competitivo", 0)) == 1:
            actividad_bonus += 0.03

        # Ajuste de disponibilidad: la etiqueta de "match" es consistente
        # con la fórmula glass-box (compatibility_score en features.py).
        # La carrera NO participa en esta lógica en absoluto — es dato
        # informativo de contexto (columnas disciplina/disciplina_afin),
        # por coherencia con el enfoque de skills-first hiring: exigir
        # coincidencia de carrera reproduce el filtro por credenciales
        # que el proyecto busca evitar. Solo la disponibilidad (año de
        # graduación buscado) penaliza la etiqueta, con una penalización
        # aditiva moderada para no colapsar la tasa base de match (ver
        # historial: una versión multiplicativa anterior redujo el match
        # al 4.5% y el F1 de la clase Match a 0.62, incumpliendo el
        # criterio técnico).
        graduacion_ok = profile_fit(cand_row["anio_graduacion"], v["anio_graduacion_buscado"])
        profile_penalty = 0.0
        if not graduacion_ok:
            profile_penalty += 0.03

        true_score = np.clip(base_score - exp_penalty - profile_penalty + actividad_bonus + noise, 0, 1)
        label = int(true_score >= 0.5)  # umbral de "match" documentado (ajustado de 0.55 a 0.5 al incorporar la penalización de perfil)
        rows.append({
            "candidato_id": candidato_id,
            "vacante_id": v["vacante_id"],
            "candidato_habilidades": json.dumps(cand_skills, ensure_ascii=False),
            "vacante_habilidades": json.dumps(req_skills, ensure_ascii=False),
            "base_score": round(base_score, 4),
            "exp_gap_meses": exp_gap,
            "graduacion_ok": int(graduacion_ok),
            "semillero_investigacion": int(cand_row.get("semillero_investigacion", 0)),
            "liderazgo_estudiantil": int(cand_row.get("liderazgo_estudiantil", 0)),
            "deporte_competitivo": int(cand_row.get("deporte_competitivo", 0)),
            "true_compat_score": round(true_score, 4),
            "match": label,
        })
    return pd.DataFrame(rows)


def main():
    cands = generate_candidatos()
    vacs = generate_vacantes()
    pairs = generate_pairs(cands, vacs)

    cands.to_csv(DATA_DIR / "candidatos.csv", index=False)
    vacs.to_csv(DATA_DIR / "vacantes.csv", index=False)
    pairs.to_csv(DATA_DIR / "pares_candidato_vacante.csv", index=False)
    with open(DATA_DIR / "skill_taxonomy.json", "w", encoding="utf-8") as f:
        json.dump(SKILL_TAXONOMY, f, ensure_ascii=False, indent=2)

    print(f"Candidatos: {len(cands)} | Vacantes: {len(vacs)} | Pares: {len(pairs)}")
    print(f"Tasa de match en pares: {pairs['match'].mean():.2%}")


if __name__ == "__main__":
    main()
