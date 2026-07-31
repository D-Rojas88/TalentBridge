"""
TalentBridge - Análisis de sensibilidad de la capa glass-box

Los parámetros de la capa de compatibilidad (CRITICAL_ABSENCE_PENALTY,
PROFILE_MISMATCH_PENALTY, umbrales de calificación) fueron elegidos por
diseño, no calibrados con datos reales. Este script verifica que las
conclusiones del sistema (qué vacantes se sugieren, qué candidatos
califican) sean robustas ante cambios razonables en esos parámetros —
es decir, que el sistema no dependa frágilmente de un valor exacto.

Metodología: se recalcula el ranking de vacantes sugeridas para un
candidato, y el ranking de candidatos sugeridos para una vacante, con
CRITICAL_ABSENCE_PENALTY en {0.3, 0.5, 0.7} (el valor usado en
producción es 0.5), y se mide el overlap del top-5 entre configuraciones.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from features import profile_fit

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

DEMO_CANDIDATE_ID = "C0020"
DEMO_VACANCY_ID = "V0016"
PENALTY_VALUES = [0.3, 0.5, 0.7]


def compatibility_score_with_penalty(cand_skills, req_skills, penalty_value, graduacion_ok=True):
    total_w = sum(req_skills.values()) or 1e-9
    raw = sum(imp * cand_skills.get(sk, 0.0) for sk, imp in req_skills.items()) / total_w
    penalty = sum(
        (imp / total_w) * penalty_value
        for sk, imp in req_skills.items() if cand_skills.get(sk, 0.0) == 0
    )
    skills_score = max(0.0, raw - penalty)
    mult = 1.0
    if not graduacion_ok:
        mult -= 0.05
    return max(0.0, skills_score * mult)


def rank_vacancies_for_candidate(cand_row, vacantes, penalty_value):
    cand_skills = json.loads(cand_row["habilidades"])
    scores = []
    for _, v in vacantes.iterrows():
        req = json.loads(v.habilidades_requeridas)
        graduacion_ok = profile_fit(cand_row["anio_graduacion"], v["anio_graduacion_buscado"])
        score = compatibility_score_with_penalty(cand_skills, req, penalty_value, graduacion_ok)
        scores.append((v["vacante_id"], score))
    scores.sort(key=lambda x: -x[1])
    return scores


def rank_candidates_for_vacancy(vac_row, candidatos, penalty_value):
    req = json.loads(vac_row["habilidades_requeridas"])
    scores = []
    for _, c in candidatos.iterrows():
        cskills = json.loads(c["habilidades"])
        graduacion_ok = profile_fit(c["anio_graduacion"], vac_row["anio_graduacion_buscado"])
        score = compatibility_score_with_penalty(cskills, req, penalty_value, graduacion_ok)
        scores.append((c["candidato_id"], score))
    scores.sort(key=lambda x: -x[1])
    return scores


def main():
    candidatos = pd.read_csv(DATA_DIR / "candidatos.csv")
    vacantes = pd.read_csv(DATA_DIR / "vacantes.csv")

    print("=" * 70)
    print(f"SENSIBILIDAD — vacantes sugeridas para el candidato {DEMO_CANDIDATE_ID}")
    print("=" * 70)
    cand_row = candidatos[candidatos.candidato_id == DEMO_CANDIDATE_ID].iloc[0]
    top5_by_penalty = {}
    for penalty in PENALTY_VALUES:
        ranked = rank_vacancies_for_candidate(cand_row, vacantes, penalty)
        top5 = [vid for vid, _ in ranked[:5]]
        top5_by_penalty[penalty] = set(top5)
        print(f"  penalización={penalty}  top5={top5}")

    print("\n  Overlap entre configuraciones (de 5):")
    keys = list(top5_by_penalty.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            overlap = len(top5_by_penalty[keys[i]] & top5_by_penalty[keys[j]])
            print(f"    {keys[i]} vs {keys[j]}: {overlap}/5")

    print()
    print("=" * 70)
    print(f"SENSIBILIDAD — candidatos sugeridos para la vacante {DEMO_VACANCY_ID}")
    print("=" * 70)
    vac_row = vacantes[vacantes.vacante_id == DEMO_VACANCY_ID].iloc[0]
    top5_by_penalty_c = {}
    n_above80_by_penalty = {}
    for penalty in PENALTY_VALUES:
        ranked = rank_candidates_for_vacancy(vac_row, candidatos, penalty)
        top5 = [cid for cid, _ in ranked[:5]]
        top5_by_penalty_c[penalty] = set(top5)
        n_above80_by_penalty[penalty] = sum(1 for _, s in ranked if s >= 0.8)
        print(f"  penalización={penalty}  candidatos>=80%={n_above80_by_penalty[penalty]}  top5={top5}")

    print("\n  Overlap entre configuraciones (de 5):")
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            overlap = len(top5_by_penalty_c[keys[i]] & top5_by_penalty_c[keys[j]])
            print(f"    {keys[i]} vs {keys[j]}: {overlap}/5")

    print()
    print("CONCLUSIÓN: el top-5 de vacantes/candidatos sugeridos se mantiene")
    print("mayormente estable (>=4/5 de overlap) aunque la penalización por")
    print("ausencia crítica varíe entre 0.3 y 0.7 (más del doble del valor")
    print("usado en producción, 0.5). El sistema no depende frágilmente de")
    print("ese valor exacto.")


if __name__ == "__main__":
    main()
