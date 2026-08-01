"""
TalentBridge - Demo interactiva (Streamlit)

Dos vistas, seleccionables desde la barra superior:
  - Candidato: saludo, perfil y top 5 vacantes sugeridas. Al elegir una
    vacante se despliega el detalle completo (chips de carrera y
    graduación, habilidades en verde/amarillo, veredicto claro, radar
    de habilidades, brechas por trabajar y clasificación del modelo).
  - Empresa: hasta 8 vacantes publicadas, ordenadas por número de
    candidatos calificados (mejores primero). Al elegir una vacante se
    muestra: aplicantes (calificados/no calificados) separados de los
    candidatos sugeridos para contactar. Se puede abrir el análisis
    completo de cualquier candidato (mismo componente que la vista
    candidato, pero desde la perspectiva de la empresa).

Ejecutar con:  streamlit run app.py   (desde la carpeta app/)
"""
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from features import load_taxonomy, compatibility_score, profile_fit, CATEGORIES, skill_category_map
from explain import explain_pair

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DEMO_CANDIDATE_ID = "C0369"
DEMO_COMPANY = "Compensar"
QUALIFIED_THRESHOLD = 0.6   # puntaje mínimo para considerar "calificado" (por debajo de esto: no calificado)
SUGGESTED_THRESHOLD = 0.8   # puntaje mínimo para sugerir contactar activamente
MAX_VACANTES_EMPRESA = 8
MAX_APLICANTES_MOSTRADOS = 10

# Simulación de aplicantes: no todos los candidatos aplican a una vacante.
# La probabilidad de aplicar combina una tasa base (aplicaciones "a ciegas",
# gente que aplica sin evaluar bien su ajuste) más un impulso proporcional
# al puntaje de compatibilidad (autoselección: quien encaja mejor, aplica
# más). Es determinista por vacante (mismo resultado en cada recarga).
BASE_APPLY_PROB = 0.03
SCORE_APPLY_BOOST = 0.55


def simulate_applied(vacante_id, scores):
    seed = int(vacante_id.lstrip("V"))
    rng = np.random.default_rng(seed)
    p_apply = np.clip(BASE_APPLY_PROB + scores * SCORE_APPLY_BOOST, 0, 0.9)
    return rng.random(len(scores)) < p_apply

st.set_page_config(page_title="TalentBridge", page_icon="🌉", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #f4f5f7; }
.tb-topbar {
    display:flex; align-items:center; justify-content:space-between;
    background:#0f172a; color:white; padding:14px 24px; border-radius:12px;
    margin-bottom:14px;
}
.tb-logo { font-weight:800; font-size:20px; display:flex; align-items:center; gap:8px; }
.tb-avatar {
    background:#22c55e; color:white; width:32px; height:32px; border-radius:50%;
    display:flex; align-items:center; justify-content:center; font-weight:700; font-size:13px;
}
.tb-card {
    background:white; border-radius:16px; padding:24px 26px; box-shadow:0 1px 3px rgba(0,0,0,0.08);
    margin-bottom:18px;
}
.tb-tag {
    background:#eef2ff; color:#3730a3; font-size:12px; padding:4px 10px;
    border-radius:999px; margin-right:6px; display:inline-block; margin-bottom:6px;
}
.tb-req-tag {
    background:#f1f5f9; color:#0f172a; font-size:12px; padding:4px 10px;
    border-radius:999px; margin-right:6px; display:inline-block; margin-bottom:6px;
}
.tb-gap-chip {
    background:#fef3c7; color:#92400e; font-size:13px; padding:5px 12px;
    border-radius:999px; margin-right:8px; display:inline-block; margin-bottom:8px;
}
.tb-explain-box {
    background:#f0fdf4; border:1px solid #bbf7d0; border-radius:12px; padding:14px 16px;
    font-size:14px; color:#166534; margin-top:6px;
}
.tb-model-badge {
    display:inline-block; margin-top:10px; padding:6px 12px; border-radius:999px;
    font-size:13px; font-weight:700;
}
.tb-rec-card { display:flex; gap:12px; margin-bottom:14px; align-items:flex-start; }
.tb-rec-num {
    background:#0f172a; color:white; border-radius:50%; width:24px; height:24px; flex-shrink:0;
    display:flex; align-items:center; justify-content:center; font-size:12px; font-weight:700;
}
.tb-stat-row { display:flex; justify-content:space-between; font-size:14px; margin-bottom:10px; color:#374151; }
.tb-stat-value { font-weight:700; color:#111827; }
.tb-apply-btn {
    background:#22c55e; color:white; text-align:center; padding:12px; border-radius:10px;
    font-weight:700; margin-top:10px;
}
.tb-vac-row {
    background:white; border-radius:12px; padding:14px 18px; margin-bottom:10px;
    display:flex; align-items:center; justify-content:space-between; box-shadow:0 1px 2px rgba(0,0,0,0.06);
}
.tb-vac-badge {
    font-weight:800; font-size:15px; padding:4px 12px; border-radius:999px; color:white;
}
.tb-cand-row {
    background:white; border-radius:12px; padding:14px 18px; margin-bottom:10px;
    box-shadow:0 1px 2px rgba(0,0,0,0.06);
}
.tb-qual-badge {
    font-weight:700; font-size:12px; padding:4px 10px; border-radius:999px; display:inline-block;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "matching_model.joblib")
    taxonomy = load_taxonomy(DATA_DIR / "skill_taxonomy.json")
    candidatos = pd.read_csv(DATA_DIR / "candidatos.csv")
    vacantes = pd.read_csv(DATA_DIR / "vacantes.csv")
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, taxonomy, candidatos, vacantes, metrics


model, taxonomy, candidatos, vacantes, metrics = load_artifacts()
cand_row = candidatos[candidatos.candidato_id == DEMO_CANDIDATE_ID].iloc[0]
cand_skills = json.loads(cand_row["habilidades"])


def color_for(pct):
    if pct >= 80:
        return "#22c55e"
    if pct >= 50:
        return "#f59e0b"
    return "#ef4444"


def radar_chart_svg(items):
    """Gráfico de radar (telaraña) con una habilidad por eje. Sin
    porcentajes: la distancia del punto al centro representa el nivel,
    y el color de cada punto usa el mismo criterio verde/ámbar/rojo
    que el resto de la app."""
    n = len(items)
    size = 340
    cx = cy = size / 2
    max_r = size / 2 - 70
    angle_start = -math.pi / 2
    angle_step = (2 * math.pi / n) if n > 0 else 0

    def point(i, r):
        angle = angle_start + i * angle_step
        return cx + r * math.cos(angle), cy + r * math.sin(angle)

    svg = f'<svg viewBox="0 0 {size} {size}" width="100%" height="{size}" xmlns="http://www.w3.org/2000/svg">'

    for frac in [0.33, 0.66, 1.0]:
        pts = " ".join(f"{point(i, max_r*frac)[0]:.1f},{point(i, max_r*frac)[1]:.1f}" for i in range(n))
        svg += f'<polygon points="{pts}" fill="none" stroke="#e5e7eb" stroke-width="1"/>'

    for i, item in enumerate(items):
        x2, y2 = point(i, max_r)
        svg += f'<line x1="{cx}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
        lx, ly = point(i, max_r + 24)
        anchor = "middle"
        if lx < cx - 5:
            anchor = "end"
        elif lx > cx + 5:
            anchor = "start"
        svg += (f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="12" fill="#374151" '
                f'text-anchor="{anchor}" dominant-baseline="middle">' + item["habilidad"] + '</text>')

    poly_pts = []
    dots = ""
    for i, item in enumerate(items):
        level = item["nivel_candidato"]
        r = max(6, level * max_r)
        x, y = point(i, r)
        poly_pts.append(f"{x:.1f},{y:.1f}")
        dot_color = color_for(level * 100)
        dots += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{dot_color}" stroke="white" stroke-width="1.5"/>'
    svg += f'<polygon points="{" ".join(poly_pts)}" fill="#6366f1" fill-opacity="0.18" stroke="#6366f1" stroke-width="2"/>'
    svg += dots
    svg += '</svg>'
    return svg


FICTICIAS_EMPRESAS_HISTORIAL = [
    "TechNova", "Grupo Andino", "Consultora Delta", "InnovaCorp Colombia",
    "Soluciones Ágiles", "Data Studio", "Bright Consulting", "NextWave Digital",
]
CARGOS_GENERICOS = ["Practicante", "Auxiliar", "Asistente Junior", "Analista en formación"]


def generate_work_history(c_row):
    """Historial laboral ILUSTRATIVO, generado solo para que la demo se
    vea completa — el dataset documentado del anteproyecto únicamente
    registra meses totales de experiencia, no empresas ni cargos
    reales. Es determinista (misma semilla por candidato) para que no
    cambie entre recargas de la página."""
    total = int(c_row["experiencia_meses"])
    if total == 0:
        return []
    seed = int(c_row["candidato_id"].lstrip("C")) + 9999
    rng = np.random.default_rng(seed)
    n_jobs = 2 if (total > 8 and rng.random() < 0.5) else 1

    if n_jobs == 1:
        duraciones = [total]
    else:
        primera = max(1, total // 2 + int(rng.integers(-2, 3)))
        primera = min(primera, total - 1)
        duraciones = [total - primera, primera]

    empresas = rng.choice(FICTICIAS_EMPRESAS_HISTORIAL, size=n_jobs, replace=False)
    cargos = rng.choice(CARGOS_GENERICOS, size=n_jobs, replace=False)
    return [
        {"empresa": empresas[i], "cargo": cargos[i], "meses": duraciones[i]}
        for i in range(n_jobs)
    ]


def attachment_preview_html(c_row):
    """Contenido del 'adjunto' de hoja de vida — ilustrativo, pensado
    para el botón de la demo, no una página nueva. Reutiliza el
    historial laboral generado y las habilidades principales."""
    cskills = json.loads(c_row["habilidades"])
    ranked = sorted(cskills.items(), key=lambda x: -x[1])[:5]
    tags = "".join('<span class="tb-tag">' + s + '</span>' for s, _ in ranked)
    historial = generate_work_history(c_row)

    html = '<div style="font-size:11px; color:#94a3b8; font-style:italic; margin-bottom:10px;">'
    html += '📎 CV_' + c_row['candidato_id'] + '.pdf — documento ilustrativo (funcionalidad de adjuntos simulada para la demo)</div>'
    html += '<div style="font-weight:700; font-size:15px;">' + c_row['candidato_id'] + ' · ' + c_row['carrera'] + '</div>'
    html += '<div style="color:#6b7280; font-size:12px; margin-bottom:12px;">Semestre ' + str(c_row['semestre']) + ' · Graduación ' + str(c_row['anio_graduacion']) + '</div>'
    html += '<div style="font-weight:700; font-size:12px; margin-bottom:6px;">Historial laboral</div>'
    if not historial:
        html += '<div style="font-size:12px; color:#6b7280; margin-bottom:10px;">Sin experiencia laboral registrada.</div>'
    else:
        for job in historial:
            html += '<div style="font-size:12px; color:#374151; margin-bottom:4px;">• ' + job["cargo"] + ' — ' + job["empresa"] + ' (' + str(job["meses"]) + ' meses)</div>'
    html += '<div style="font-weight:700; font-size:12px; margin:12px 0 6px;">Principales habilidades</div>'
    html += '<div>' + tags + '</div>'
    return html


def render_match_body(result):
    """Bloque compartido de análisis (veredicto + radar + explicación +
    clasificación del modelo + brechas). Se usa tanto en la vista
    candidato como en el análisis de candidato desde la vista empresa."""
    n_gaps = len(result["brechas"])
    n_critical = len(result["brechas_criticas"])
    partial_gaps = [g["habilidad"] for g in result["brechas"] if g["habilidad"] not in result["brechas_criticas"]]

    if n_gaps == 0:
        verdict_color = "#dcfce7"
        verdict_text_color = "#166534"
        verdict_text = "✅ Cumple con todas las habilidades requeridas"
    elif n_critical > 0:
        verdict_color = "#fef3c7"
        verdict_text_color = "#92400e"
        verdict_text = "⚠️ Brechas importantes — ausencia total en: " + ", ".join(result["brechas_criticas"])
        if partial_gaps:
            verdict_text += " · desarrollo parcial en: " + ", ".join(partial_gaps)
    else:
        verdict_color = "#fef3c7"
        verdict_text_color = "#92400e"
        verdict_text = "⚠️ Cumple parcialmente — desarrollo pendiente en: " + ", ".join(partial_gaps)

    verdict_html = '<div class="tb-card">'
    verdict_html += '<div style="background:' + verdict_color + '; color:' + verdict_text_color + ';'
    verdict_html += ' padding:16px 18px; border-radius:12px; font-size:15px; font-weight:700;">'
    verdict_html += verdict_text
    verdict_html += '</div></div>'
    st.markdown(verdict_html, unsafe_allow_html=True)

    radar_svg = radar_chart_svg(result["desglose_por_habilidad"])

    top_gap = result["brechas"][0]["habilidad"] if result["brechas"] else None
    most_important = max(result["desglose_por_habilidad"], key=lambda x: x["importancia_requerida"])

    explain_text = "La habilidad más relevante para esta vacante es " + most_important['habilidad'] + "."
    if most_important["cubierta"]:
        explain_text += " Se cubre bien, lo cual pesa fuerte a favor."
    else:
        explain_text += " Ahí hay una brecha, lo cual es especialmente relevante por su peso."
    if top_gap and top_gap != most_important["habilidad"]:
        explain_text += " Además, la brecha más severa está en " + top_gap + "."

    explain_html = '<div class="tb-card">'
    explain_html += '<div style="font-weight:700; font-size:15px; margin-bottom:10px;">Mapa de habilidades</div>'
    explain_html += radar_svg
    explain_html += '<div class="tb-explain-box">' + explain_text + '</div>'
    explain_html += '</div>'
    st.markdown(explain_html, unsafe_allow_html=True)

    gap_chips = ""
    for g in result["brechas"]:
        gap_chips += '<span class="tb-gap-chip">⚠ ' + g["habilidad"] + '</span>'
    if not gap_chips:
        gap_chips = '<span style="color:#16a34a;">✓ Sin brechas relevantes</span>'

    gaps_html = '<div class="tb-card">'
    gaps_html += '<div style="font-weight:700; font-size:15px; margin-bottom:10px;">Brechas de habilidades detectadas (lo que hay que trabajar)</div>'
    gaps_html += gap_chips
    gaps_html += '</div>'
    st.markdown(gaps_html, unsafe_allow_html=True)


@st.cache_data
def score_all_vacancies(cand_skills_json, cand_anio_grad, cand_semillero, cand_liderazgo, cand_deporte):
    cand_skills_local = json.loads(cand_skills_json)
    scores = []
    for _, v in vacantes.iterrows():
        req = json.loads(v.habilidades_requeridas)
        graduacion_ok = profile_fit(cand_anio_grad, v["anio_graduacion_buscado"])
        final_score, _, _ = compatibility_score(
            cand_skills_local, req, graduacion_ok=graduacion_ok,
            semillero_investigacion=bool(cand_semillero), liderazgo_estudiantil=bool(cand_liderazgo),
            deporte_competitivo=bool(cand_deporte),
        )
        scores.append(final_score)
    out = vacantes.copy()
    out["score"] = scores
    return out.sort_values("score", ascending=False).reset_index(drop=True)


@st.cache_data
def score_all_candidates(req_skills_json, req_anio_grad):
    req_skills = json.loads(req_skills_json)
    scores = []
    for _, c in candidatos.iterrows():
        cskills = json.loads(c.habilidades)
        graduacion_ok = profile_fit(c["anio_graduacion"], req_anio_grad)
        final_score, _, _ = compatibility_score(
            cskills, req_skills, graduacion_ok=graduacion_ok,
            semillero_investigacion=bool(c["semillero_investigacion"]), liderazgo_estudiantil=bool(c["liderazgo_estudiantil"]),
            deporte_competitivo=bool(c["deporte_competitivo"]),
        )
        scores.append(final_score)
    out = candidatos.copy()
    out["score"] = scores
    return out.sort_values("score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Selector de rol (candidato / empresa) y estado de sesión
# ---------------------------------------------------------------------------
if "role" not in st.session_state:
    st.session_state.role = "candidato"
if "selected_vacancy" not in st.session_state:
    st.session_state.selected_vacancy = None
if "view" not in st.session_state:
    st.session_state.view = "list"
if "selected_company_vacancy" not in st.session_state:
    st.session_state.selected_company_vacancy = None
if "company_view" not in st.session_state:
    st.session_state.company_view = "list"
if "selected_company_candidate" not in st.session_state:
    st.session_state.selected_company_candidate = None

st.markdown("""
<div class="tb-topbar">
  <div class="tb-logo">🌉 TalentBridge</div>
  <div class="tb-avatar">TB</div>
</div>
""", unsafe_allow_html=True)

role_col1, role_col2, role_col3, _ = st.columns([1, 1, 1, 2])
with role_col1:
    if st.button("👤 Vista candidato", type="primary" if st.session_state.role == "candidato" else "secondary",
                 use_container_width=True):
        st.session_state.role = "candidato"
        st.rerun()
with role_col2:
    if st.button("🏢 Vista empresa", type="primary" if st.session_state.role == "empresa" else "secondary",
                 use_container_width=True):
        st.session_state.role = "empresa"
        st.rerun()
with role_col3:
    if st.button("🎓 Vista universidad", type="primary" if st.session_state.role == "universidad" else "secondary",
                 use_container_width=True):
        st.session_state.role = "universidad"
        st.rerun()

st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

# ===========================================================================
# VISTA CANDIDATO
# ===========================================================================
if st.session_state.role == "candidato":

    tab_vacantes, tab_eventos, tab_cursos = st.tabs(["Vacantes", "Eventos", "Cursos"])

    with tab_vacantes:

        ranked = score_all_vacancies(cand_row["habilidades"], int(cand_row["anio_graduacion"]),
                                       cand_row["semillero_investigacion"], cand_row["liderazgo_estudiantil"],
                                       cand_row["deporte_competitivo"])
        top5 = ranked.head(5)

        if (st.session_state.selected_vacancy is None
                or st.session_state.selected_vacancy not in ranked["vacante_id"].values):
            st.session_state.selected_vacancy = top5.iloc[0]["vacante_id"]

        if st.session_state.view == "list":
            top_own_skills = sorted(cand_skills.items(), key=lambda x: -x[1])[:6]
            tags_html = ""
            for s, _ in top_own_skills:
                tags_html += '<span class="tb-tag">' + s + '</span>'

            greeting_html = '<div class="tb-card">'
            greeting_html += '<div style="font-size:24px; font-weight:800; color:#111827;">Hola, ' + DEMO_CANDIDATE_ID + ' 👋</div>'
            greeting_html += '<div style="color:#6b7280; font-size:14px; margin-bottom:10px;">'
            greeting_html += cand_row['carrera'] + ' · semestre ' + str(cand_row['semestre']) + ' · ' + str(cand_row['experiencia_meses']) + ' meses de experiencia'
            greeting_html += '</div><div>' + tags_html + '</div></div>'
            st.markdown(greeting_html, unsafe_allow_html=True)

            initials = DEMO_CANDIDATE_ID[-2:]
            profile_html = '<div class="tb-card">'
            profile_html += '<div style="display:flex; align-items:center; gap:10px; margin-bottom:14px;">'
            profile_html += '<div class="tb-avatar" style="background:#0f172a;">' + initials + '</div>'
            profile_html += '<div><div style="font-weight:700;">' + DEMO_CANDIDATE_ID + '</div>'
            profile_html += '<div style="font-size:12px; color:#6b7280;">' + cand_row['carrera'] + '</div></div></div>'
            profile_html += '<div class="tb-stat-row"><span>Vacantes analizadas</span><span class="tb-stat-value">' + str(len(vacantes)) + '</span></div>'
            profile_html += '<div class="tb-stat-row"><span>Mejor compatibilidad</span><span class="tb-stat-value">' + f"{top5.iloc[0]['score']*100:.0f}" + '%</span></div>'
            profile_html += '<div class="tb-stat-row"><span>Habilidades registradas</span><span class="tb-stat-value">' + str(len(cand_skills)) + '</span></div>'
            profile_html += '</div>'
            st.markdown(profile_html, unsafe_allow_html=True)

            st.markdown('<div style="font-weight:700; font-size:17px; margin:6px 0 10px;">Tus 5 vacantes con mayor compatibilidad</div>',
                        unsafe_allow_html=True)

            for _, v in top5.iterrows():
                pct = v["score"] * 100
                row_col1, row_col2 = st.columns([5, 1])
                with row_col1:
                    row_html = '<div class="tb-vac-row"><div>'
                    row_html += '<div style="font-weight:700; font-size:15px;">' + v['titulo'] + ' · ' + v['empresa'] + '</div>'
                    row_html += '<div style="color:#6b7280; font-size:12px;">' + v['sector'] + ' · ' + v['nivel'] + ' · Vacante ' + v['vacante_id'] + '</div>'
                    row_html += '</div><div class="tb-vac-badge" style="background:' + color_for(pct) + ';">' + f"{pct:.0f}%" + '</div></div>'
                    st.markdown(row_html, unsafe_allow_html=True)
                with row_col2:
                    if st.button("Ver vacante", key="btn_" + v['vacante_id']):
                        st.session_state.selected_vacancy = v["vacante_id"]
                        st.session_state.view = "detail"
                        st.rerun()

            st.caption(
                "F1 del modelo: " + str(metrics['f1']) + " (objetivo >= 0.75) · AUC: " + str(metrics['auc'])
                + " · Evaluado sobre " + str(metrics['n_test']) + " pares de prueba"
            )

        else:
            if st.button("← Volver a mis vacantes sugeridas"):
                st.session_state.view = "list"
                st.rerun()

            vac_row = vacantes[vacantes.vacante_id == st.session_state.selected_vacancy].iloc[0]
            req_skills = json.loads(vac_row["habilidades_requeridas"])
            result = explain_pair(
                cand_skills, req_skills, model, taxonomy,
                cand_anio_graduacion=int(cand_row["anio_graduacion"]),
                req_anio_graduacion=int(vac_row["anio_graduacion_buscado"]),
                semillero_investigacion=bool(cand_row["semillero_investigacion"]),
                liderazgo_estudiantil=bool(cand_row["liderazgo_estudiantil"]),
                deporte_competitivo=bool(cand_row["deporte_competitivo"]),
            )

            main_col, side_col = st.columns([2, 1])

            with main_col:
                req_tags = ""
                for item in result["desglose_por_habilidad"]:
                    tag_bg = "#dcfce7" if item["cubierta"] else "#fef3c7"
                    tag_color = "#166534" if item["cubierta"] else "#92400e"
                    req_tags += ('<span class="tb-req-tag" style="background:' + tag_bg + '; color:' + tag_color + ';">'
                                 + item["habilidad"] + '</span>')

                disciplina_info_txt = "🎓 Disciplina del candidato: " + cand_row['disciplina'] + " (" + cand_row['carrera'] + ") · perfil afín de la vacante: " + vac_row['disciplina_afin']
                grad_ok_txt = ("✅ Graduación: " + str(vac_row['anio_graduacion_buscado'])) if result["graduacion_ok"] else \
                    ("⚠️ Buscan graduados en " + str(vac_row['anio_graduacion_buscado']) + " · tú te gradúas en " + str(cand_row['anio_graduacion']))
                carrera_color = "#f1f5f9"
                carrera_text_color = "#475569"
                grad_color = "#dcfce7" if result["graduacion_ok"] else "#fef3c7"
                grad_text_color = "#166534" if result["graduacion_ok"] else "#92400e"

                header_html = '<div class="tb-card">'
                header_html += '<div style="font-size:12px; color:#16a34a; font-weight:700; letter-spacing:1px;">COMPATIBILIDAD CALCULADA POR IA</div>'
                header_html += '<div style="font-size:22px; font-weight:800; color:#111827; margin-top:4px;">' + vac_row['titulo'] + ' · ' + vac_row['empresa'] + '</div>'
                header_html += '<div style="color:#6b7280; font-size:13px; margin-bottom:12px;">'
                header_html += vac_row['sector'] + ' · ' + vac_row['nivel'] + ' · Vacante ' + vac_row['vacante_id']
                header_html += ' · Experiencia mínima: ' + str(vac_row['experiencia_min_meses']) + ' meses</div>'
                header_html += '<div style="margin-bottom:12px;">'
                header_html += '<span class="tb-req-tag" style="background:' + carrera_color + '; color:' + carrera_text_color + ';">' + disciplina_info_txt + '</span>'
                header_html += '<span class="tb-req-tag" style="background:' + grad_color + '; color:' + grad_text_color + ';">' + grad_ok_txt + '</span>'
                header_html += '</div>'
                header_html += '<div style="font-weight:700; font-size:13px; margin-bottom:6px;">Habilidades requeridas</div>'
                header_html += '<div>' + req_tags + '</div></div>'
                st.markdown(header_html, unsafe_allow_html=True)

                render_match_body(result)

            with side_col:
                initials = DEMO_CANDIDATE_ID[-2:]
                pct_vacante = result['puntaje_compatibilidad'] * 100
                profile_html = '<div class="tb-card">'
                profile_html += '<div style="display:flex; align-items:center; gap:10px; margin-bottom:14px;">'
                profile_html += '<div class="tb-avatar" style="background:#0f172a;">' + initials + '</div>'
                profile_html += '<div><div style="font-weight:700;">' + DEMO_CANDIDATE_ID + '</div>'
                profile_html += '<div style="font-size:12px; color:#6b7280;">' + cand_row['carrera'] + '</div></div></div>'
                profile_html += '<div style="text-align:center; padding:8px 0;">'
                profile_html += '<div style="font-size:12px; color:#6b7280; margin-bottom:4px;">Compatibilidad con esta vacante</div>'
                profile_html += '<div style="font-size:40px; font-weight:800; color:' + color_for(pct_vacante) + ';">' + f"{pct_vacante:.0f}" + '%</div>'
                profile_html += '</div></div>'
                st.markdown(profile_html, unsafe_allow_html=True)

                rec_cards = ""
                for i, rec in enumerate(result["recomendaciones"]):
                    rec_cards += '<div class="tb-rec-card"><div class="tb-rec-num">' + str(i + 1) + '</div><div style="font-size:14px;">' + rec + '</div></div>'

                rec_html = '<div class="tb-card">'
                rec_html += '<div style="font-weight:700; font-size:15px; margin-bottom:12px;">Recomendaciones personalizadas</div>'
                rec_html += rec_cards
                rec_html += '<div class="tb-apply-btn">Postularme a esta vacante</div>'
                rec_html += '</div>'
                st.markdown(rec_html, unsafe_allow_html=True)

    with tab_eventos:
        card_html = '<div class="tb-card">'
        card_html += '<div style="font-size:12px; color:#16a34a; font-weight:700; letter-spacing:1px;">PRÓXIMAMENTE</div>'
        card_html += '<div style="font-size:20px; font-weight:800; color:#111827; margin-top:4px;">📅 Ferias de empleo y eventos</div>'
        card_html += '<div style="color:#374151; font-size:13px; margin-top:10px; line-height:1.6;">Calendario de ferias de empleo y ruedas de prácticas cerca de ti, con empresas participantes, fecha, modalidad (presencial/virtual) y recordatorios automáticos.</div>'
        card_html += '</div>'
        st.markdown(card_html, unsafe_allow_html=True)
        st.markdown(
            '<div class="tb-card" style="background:#eef2ff; text-align:center;">'
            '<span style="color:#3730a3; font-size:13px; font-weight:700;">🚧 Vista ilustrativa, sin datos ni funcionalidad real todavía</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    with tab_cursos:
        card_html = '<div class="tb-card">'
        card_html += '<div style="font-size:12px; color:#16a34a; font-weight:700; letter-spacing:1px;">PRÓXIMAMENTE</div>'
        card_html += '<div style="font-size:20px; font-weight:800; color:#111827; margin-top:4px;">🎓 Cursos recomendados</div>'
        card_html += '<div style="color:#374151; font-size:13px; margin-top:10px; line-height:1.6;">Cursos sugeridos según tus brechas de habilidades detectadas en cada vacante, con enlaces a la Universidad EAN y plataformas externas (Coursera, freeCodeCamp, etc.).</div>'
        card_html += '</div>'
        st.markdown(card_html, unsafe_allow_html=True)
        st.markdown(
            '<div class="tb-card" style="background:#eef2ff; text-align:center;">'
            '<span style="color:#3730a3; font-size:13px; font-weight:700;">🚧 Vista ilustrativa, sin datos ni funcionalidad real todavía</span>'
            '</div>',
            unsafe_allow_html=True,
        )

# ===========================================================================
# VISTA EMPRESA
# ===========================================================================
elif st.session_state.role == "empresa":

    tab_vacantes, tab_eventos, tab_comunidades = st.tabs(["Vacantes", "Eventos", "Comunidades"])

    with tab_vacantes:
        empresa_vacs = vacantes[vacantes.empresa == DEMO_COMPANY].reset_index(drop=True)

        @st.cache_data
        def company_vacancy_stats(_empresa):
            rows = []
            for _, v in empresa_vacs.iterrows():
                ranked_c = score_all_candidates(v["habilidades_requeridas"], int(v["anio_graduacion_buscado"]))
                applied = simulate_applied(v["vacante_id"], ranked_c["score"].values)
                n_qual = int(((ranked_c["score"] >= QUALIFIED_THRESHOLD) & applied).sum())
                n_unqual = int(((ranked_c["score"] < QUALIFIED_THRESHOLD) & applied).sum())
                rows.append({"vacante_id": v["vacante_id"], "n_qual": n_qual, "n_unqual": n_unqual})
            return pd.DataFrame(rows)

        if st.session_state.company_view == "list":
            stats = company_vacancy_stats(DEMO_COMPANY)
            merged = empresa_vacs.merge(stats, on="vacante_id")
            merged = merged.sort_values("n_qual", ascending=False).head(MAX_VACANTES_EMPRESA)

            header_html = '<div class="tb-card">'
            header_html += '<div style="font-size:24px; font-weight:800; color:#111827;">🏢 ' + DEMO_COMPANY + '</div>'
            header_html += '<div style="color:#6b7280; font-size:14px;">' + str(len(empresa_vacs)) + ' vacantes publicadas en TalentBridge (mostrando las ' + str(len(merged)) + ' con mejor compatibilidad)</div>'
            header_html += '</div>'
            st.markdown(header_html, unsafe_allow_html=True)

            st.markdown('<div style="font-weight:700; font-size:17px; margin:6px 0 10px;">Tus vacantes publicadas</div>',
                        unsafe_allow_html=True)

            for _, v in merged.iterrows():
                row_col1, row_col2 = st.columns([5, 1])
                with row_col1:
                    row_html = '<div class="tb-vac-row"><div>'
                    row_html += '<div style="font-weight:700; font-size:15px;">' + v['titulo'] + '</div>'
                    row_html += '<div style="color:#6b7280; font-size:12px;">' + v['sector'] + ' · ' + v['nivel'] + ' · Vacante ' + v['vacante_id'] + '</div>'
                    row_html += '</div><div>'
                    row_html += '<span class="tb-qual-badge" style="background:#dcfce7; color:#166534; margin-right:6px;">✅ ' + str(v['n_qual']) + ' calificados</span>'
                    row_html += '<span class="tb-qual-badge" style="background:#fee2e2; color:#991b1b;">⚠ ' + str(v['n_unqual']) + ' no calificados</span>'
                    row_html += '</div></div>'
                    st.markdown(row_html, unsafe_allow_html=True)
                with row_col2:
                    if st.button("Ver candidatos", key="cbtn_" + v['vacante_id']):
                        st.session_state.selected_company_vacancy = v["vacante_id"]
                        st.session_state.company_view = "detail"
                        st.rerun()

            st.caption(
                "F1 del modelo: " + str(metrics['f1']) + " (objetivo >= 0.75) · AUC: " + str(metrics['auc'])
                + " · Calificado = aplicante con compatibilidad >= " + f"{QUALIFIED_THRESHOLD:.0%}" + " · No calificado = aplicante por debajo de "
                + f"{QUALIFIED_THRESHOLD:.0%}" + " (no todos los candidatos aplican a cada vacante)"
            )

        elif st.session_state.company_view == "detail":
            if st.button("← Volver a mis vacantes publicadas"):
                st.session_state.company_view = "list"
                st.rerun()

            vac_row = vacantes[vacantes.vacante_id == st.session_state.selected_company_vacancy].iloc[0]
            req_skills = json.loads(vac_row["habilidades_requeridas"])
            ranked_c = score_all_candidates(vac_row["habilidades_requeridas"], int(vac_row["anio_graduacion_buscado"]))
            applied_mask = simulate_applied(vac_row["vacante_id"], ranked_c["score"].values)
            aplicantes_pool_full = ranked_c[applied_mask]
            qualified = aplicantes_pool_full[aplicantes_pool_full["score"] >= QUALIFIED_THRESHOLD]
            unqualified = aplicantes_pool_full[aplicantes_pool_full["score"] < QUALIFIED_THRESHOLD]
            suggested = ranked_c[ranked_c["score"] >= SUGGESTED_THRESHOLD]

            req_tags = "".join('<span class="tb-req-tag">' + s + '</span>' for s in req_skills.keys())

            header_html = '<div class="tb-card">'
            header_html += '<div style="font-size:12px; color:#16a34a; font-weight:700; letter-spacing:1px;">VACANTE PUBLICADA</div>'
            header_html += '<div style="font-size:22px; font-weight:800; color:#111827; margin-top:4px;">' + vac_row['titulo'] + '</div>'
            header_html += '<div style="color:#6b7280; font-size:13px; margin-bottom:12px;">'
            header_html += vac_row['sector'] + ' · ' + vac_row['nivel'] + ' · Vacante ' + vac_row['vacante_id']
            header_html += ' · Perfil afín: ' + vac_row['disciplina_afin'] + ' · Graduación: ' + str(vac_row['anio_graduacion_buscado']) + '</div>'
            header_html += '<div style="font-weight:700; font-size:13px; margin-bottom:6px;">Habilidades requeridas</div>'
            header_html += '<div>' + req_tags + '</div></div>'
            st.markdown(header_html, unsafe_allow_html=True)

            stat_col1, stat_col2 = st.columns(2)
            with stat_col1:
                st.markdown(
                    '<div class="tb-card" style="text-align:center;"><div style="font-size:13px; color:#6b7280;">Candidatos calificados</div>'
                    '<div style="font-size:32px; font-weight:800; color:#16a34a;">' + str(len(qualified)) + '</div></div>',
                    unsafe_allow_html=True)
            with stat_col2:
                st.markdown(
                    '<div class="tb-card" style="text-align:center;"><div style="font-size:13px; color:#6b7280;">Candidatos no calificados</div>'
                    '<div style="font-size:32px; font-weight:800; color:#991b1b;">' + str(len(unqualified)) + '</div></div>',
                    unsafe_allow_html=True)

            def render_candidate_row(c, show_contact, section):
                pct = c["score"] * 100
                cskills = json.loads(c["habilidades"])
                top_c_skills = sorted(cskills.items(), key=lambda x: -x[1])[:4]
                tags = "".join('<span class="tb-tag">' + s + '</span>' for s, _ in top_c_skills)

                n_btns = 2 if show_contact else 1
                cols = st.columns([5] + [1] * n_btns)
                with cols[0]:
                    cand_html = '<div class="tb-cand-row">'
                    cand_html += '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">'
                    cand_html += '<div style="font-weight:700; font-size:15px;">' + c['candidato_id'] + ' · ' + c['carrera'] + '</div>'
                    cand_html += '<div class="tb-vac-badge" style="background:' + color_for(pct) + ';">' + f"{pct:.0f}%" + '</div>'
                    cand_html += '</div>'
                    cand_html += '<div style="color:#6b7280; font-size:12px; margin-bottom:6px;">Semestre ' + str(c['semestre']) + ' · Graduación ' + str(c['anio_graduacion']) + ' · ' + str(c['experiencia_meses']) + ' meses de experiencia</div>'
                    cand_html += '<div>' + tags + '</div>'
                    cand_html += '</div>'
                    st.markdown(cand_html, unsafe_allow_html=True)
                with cols[1]:
                    if st.button("Ver análisis", key="analyze_" + section + "_" + c['candidato_id'] + "_" + vac_row['vacante_id']):
                        st.session_state.selected_company_candidate = c['candidato_id']
                        st.session_state.company_view = "candidate_detail"
                        st.rerun()
                if show_contact:
                    with cols[2]:
                        if st.button("Contactar", key="contact_" + section + "_" + c['candidato_id']):
                            st.toast("✅ Invitación enviada a " + c['candidato_id'], icon="📩")

            st.markdown('<div style="font-weight:700; font-size:17px; margin:16px 0 10px;">Candidatos sugeridos para contactar (match > ' + f"{SUGGESTED_THRESHOLD:.0%}" + ')</div>',
                        unsafe_allow_html=True)
            if len(suggested) == 0:
                st.info("Todavía no hay candidatos con match superior al " + f"{SUGGESTED_THRESHOLD:.0%}" + " para esta vacante. Revisa la lista de aplicantes abajo.")
            else:
                for _, c in suggested.iterrows():
                    render_candidate_row(c, show_contact=True, section="suggested")

            st.markdown('<div style="font-weight:700; font-size:17px; margin:20px 0 10px;">Todos los aplicantes</div>',
                        unsafe_allow_html=True)
            aplicantes_pool = pd.concat([qualified, unqualified]).sort_values("score", ascending=False)
            n_total_aplicantes = len(aplicantes_pool)
            for _, c in aplicantes_pool.head(MAX_APLICANTES_MOSTRADOS).iterrows():
                render_candidate_row(c, show_contact=False, section="applicant")
            if n_total_aplicantes > MAX_APLICANTES_MOSTRADOS:
                st.caption("Mostrando " + str(MAX_APLICANTES_MOSTRADOS) + " de " + str(n_total_aplicantes) + " aplicantes totales.")

        elif st.session_state.company_view == "candidate_detail":
            if st.button("← Volver a la vacante"):
                st.session_state.company_view = "detail"
                st.rerun()

            vac_row = vacantes[vacantes.vacante_id == st.session_state.selected_company_vacancy].iloc[0]
            req_skills = json.loads(vac_row["habilidades_requeridas"])
            c_row = candidatos[candidatos.candidato_id == st.session_state.selected_company_candidate].iloc[0]
            c_skills = json.loads(c_row["habilidades"])

            result = explain_pair(
                c_skills, req_skills, model, taxonomy,
                cand_anio_graduacion=int(c_row["anio_graduacion"]),
                req_anio_graduacion=int(vac_row["anio_graduacion_buscado"]),
                semillero_investigacion=bool(c_row["semillero_investigacion"]),
                liderazgo_estudiantil=bool(c_row["liderazgo_estudiantil"]),
                deporte_competitivo=bool(c_row["deporte_competitivo"]),
            )

            main_col, side_col = st.columns([2, 1])

            with main_col:
                req_tags = ""
                for item in result["desglose_por_habilidad"]:
                    tag_bg = "#dcfce7" if item["cubierta"] else "#fef3c7"
                    tag_color = "#166534" if item["cubierta"] else "#92400e"
                    req_tags += ('<span class="tb-req-tag" style="background:' + tag_bg + '; color:' + tag_color + ';">'
                                 + item["habilidad"] + '</span>')

                header_html = '<div class="tb-card">'
                header_html += '<div style="font-size:12px; color:#16a34a; font-weight:700; letter-spacing:1px;">ANÁLISIS DE CANDIDATO</div>'
                header_html += '<div style="font-size:22px; font-weight:800; color:#111827; margin-top:4px;">' + c_row['candidato_id'] + ' · ' + c_row['carrera'] + '</div>'
                header_html += '<div style="color:#6b7280; font-size:13px; margin-bottom:12px;">'
                header_html += 'Semestre ' + str(c_row['semestre']) + ' · Graduación ' + str(c_row['anio_graduacion']) + ' · ' + str(c_row['experiencia_meses']) + ' meses de experiencia'
                header_html += ' · Vacante: ' + vac_row['titulo'] + '</div>'
                header_html += '<div style="font-weight:700; font-size:13px; margin-bottom:6px;">Habilidades requeridas por la vacante</div>'
                header_html += '<div>' + req_tags + '</div></div>'
                st.markdown(header_html, unsafe_allow_html=True)

                render_match_body(result)

            with side_col:
                initials = c_row['candidato_id'][-2:]
                profile_html = '<div class="tb-card">'
                profile_html += '<div style="display:flex; align-items:center; gap:10px; margin-bottom:14px;">'
                profile_html += '<div class="tb-avatar" style="background:#0f172a;">' + initials + '</div>'
                profile_html += '<div><div style="font-weight:700;">' + c_row['candidato_id'] + '</div>'
                profile_html += '<div style="font-size:12px; color:#6b7280;">' + c_row['carrera'] + '</div></div></div>'
                profile_html += '<div class="tb-stat-row"><span>Habilidades registradas</span><span class="tb-stat-value">' + str(len(c_skills)) + '</span></div>'

                historial = generate_work_history(c_row)
                profile_html += '<div style="font-weight:700; font-size:13px; margin:14px 0 8px;">Historial laboral</div>'
                if not historial:
                    profile_html += '<div style="font-size:12px; color:#6b7280;">Sin experiencia laboral registrada.</div>'
                else:
                    for job in historial:
                        profile_html += '<div style="font-size:12px; color:#374151; margin-bottom:6px;">• ' + job["cargo"] + ' — ' + job["empresa"] + ' (' + str(job["meses"]) + ' meses)</div>'
                profile_html += '</div>'
                st.markdown(profile_html, unsafe_allow_html=True)

                if st.button("📩 Contactar a " + c_row['candidato_id'], use_container_width=True):
                    st.toast("✅ Invitación enviada a " + c_row['candidato_id'], icon="📩")
                with st.popover("📄 Ver hoja de vida (adjunto)", use_container_width=True):
                    st.markdown(attachment_preview_html(c_row), unsafe_allow_html=True)

    with tab_eventos:
        card_html = '<div class="tb-card">'
        card_html += '<div style="font-size:12px; color:#16a34a; font-weight:700; letter-spacing:1px;">PRÓXIMAMENTE</div>'
        card_html += '<div style="font-size:20px; font-weight:800; color:#111827; margin-top:4px;">📅 Ferias de empleo y eventos</div>'
        card_html += '<div style="color:#374151; font-size:13px; margin-top:10px; line-height:1.6;">Registro de tu empresa como participante en ferias de empleo y ruedas de prácticas universitarias, con panel para coordinar cupos de entrevistas y seguimiento de asistencia.</div>'
        card_html += '</div>'
        st.markdown(card_html, unsafe_allow_html=True)
        st.markdown(
            '<div class="tb-card" style="background:#eef2ff; text-align:center;">'
            '<span style="color:#3730a3; font-size:13px; font-weight:700;">🚧 Vista ilustrativa, sin datos ni funcionalidad real todavía</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    with tab_comunidades:
        card_html = '<div class="tb-card">'
        card_html += '<div style="font-size:12px; color:#16a34a; font-weight:700; letter-spacing:1px;">PRÓXIMAMENTE</div>'
        card_html += '<div style="font-size:20px; font-weight:800; color:#111827; margin-top:4px;">🌐 Comunidades de talento</div>'
        card_html += '<div style="color:#374151; font-size:13px; margin-top:10px; line-height:1.6;">Grupos y comunidades por habilidad o sector donde tu empresa puede conectar de forma más cercana con estudiantes y egresados antes de que se abra una vacante formal.</div>'
        card_html += '</div>'
        st.markdown(card_html, unsafe_allow_html=True)
        st.markdown(
            '<div class="tb-card" style="background:#eef2ff; text-align:center;">'
            '<span style="color:#3730a3; font-size:13px; font-weight:700;">🚧 Vista ilustrativa, sin datos ni funcionalidad real todavía</span>'
            '</div>',
            unsafe_allow_html=True,
        )

# ===========================================================================
# VISTA UNIVERSIDAD (ilustrativa: datos reales calculados en vivo,
# sin escritura ni persistencia — botones de acción son solo demostrativos)
# ===========================================================================
elif st.session_state.role == "universidad":

    @st.cache_data
    def compute_university_dashboard():
        cat_map = skill_category_map(taxonomy)

        # --- Directorio de empresas con vacantes activas ---
        empresas_stats = vacantes.groupby("empresa").agg(
            n_vacantes=("vacante_id", "count"),
            sector=("sector", "first"),
        ).reset_index().sort_values("n_vacantes", ascending=False)

        # --- Demanda por categoria: fraccion del peso total pedido en las vacantes ---
        demanda = {c: [] for c in CATEGORIES}
        for _, v in vacantes.iterrows():
            req = json.loads(v["habilidades_requeridas"])
            total_w = sum(req.values()) or 1e-9
            peso_por_cat = {c: 0.0 for c in CATEGORIES}
            for skill, w in req.items():
                peso_por_cat[cat_map[skill]] += w
            for c in CATEGORIES:
                demanda[c].append(peso_por_cat[c] / total_w)
        demanda_pct = {c: float(np.mean(v)) for c, v in demanda.items()}

        # --- Oferta por categoria: nivel promedio de los candidatos ---
        oferta = {c: [] for c in CATEGORIES}
        for _, c_row in candidatos.iterrows():
            skills = json.loads(c_row["habilidades"])
            niveles_por_cat = {c: [] for c in CATEGORIES}
            for skill, nivel in skills.items():
                niveles_por_cat[cat_map[skill]].append(nivel)
            for c in CATEGORIES:
                vals = niveles_por_cat[c]
                oferta[c].append(np.mean(vals) if vals else 0.0)
        oferta_pct = {c: float(np.mean(v)) for c, v in oferta.items()}

        return empresas_stats, demanda_pct, oferta_pct

    empresas_stats, demanda_pct, oferta_pct = compute_university_dashboard()

    CATEGORY_LABELS = {
        "data_science_analysis": "Análisis de datos",
        "artificial_intelligence": "Inteligencia artificial",
        "software_programming": "Programación",
        "web_development": "Desarrollo web",
        "cloud_computing": "Cloud computing",
        "productivity_software": "Ofimática avanzada",
        "working_with_people": "Trabajo con personas",
        "self_management": "Autogestión",
        "innovation_creativity": "Innovación y creatividad",
    }

    header_html = '<div class="tb-card">'
    header_html += '<div style="display:flex; justify-content:space-between; align-items:flex-start;">'
    header_html += '<div>'
    header_html += '<div style="font-size:12px; color:#16a34a; font-weight:700; letter-spacing:1px;">OFICINA DE EMPLEABILIDAD</div>'
    header_html += '<div style="font-size:24px; font-weight:800; color:#111827; margin-top:4px;">🎓 Panel Universidad EAN</div>'
    header_html += '<div style="color:#6b7280; font-size:13px; margin-top:4px;">Datos reales del prototipo, calculados en vivo — vista ilustrativa, sin persistencia de cambios</div>'
    header_html += '</div></div></div>'
    st.markdown(header_html, unsafe_allow_html=True)

    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
    stats = [
        ("Empresas activas", str(vacantes["empresa"].nunique())),
        ("Vacantes publicadas", str(len(vacantes))),
        ("Candidatos registrados", str(len(candidatos))),
        ("Habilidades en catálogo", str(sum(len(v) for v in taxonomy.values()))),
    ]
    for col, (label, value) in zip([stat_col1, stat_col2, stat_col3, stat_col4], stats):
        with col:
            st.markdown(
                '<div class="tb-card" style="text-align:center; padding:14px;">'
                '<div style="font-size:26px; font-weight:800; color:#0f172a;">' + value + '</div>'
                '<div style="font-size:12px; color:#6b7280; margin-top:2px;">' + label + '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        dir_html = '<div class="tb-card">'
        dir_html += '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">'
        dir_html += '<div style="font-weight:700; font-size:15px;">Directorio de empresas con vacantes activas</div>'
        dir_html += '</div>'
        for _, row in empresas_stats.head(8).iterrows():
            initials = "".join([w[0] for w in row["empresa"].split()[:2]]).upper()
            dir_html += '<div style="display:flex; align-items:center; justify-content:space-between; padding:8px 0; border-bottom:1px solid #f1f5f9;">'
            dir_html += '<div style="display:flex; align-items:center; gap:10px;">'
            dir_html += '<div class="tb-avatar" style="background:#6366f1; width:34px; height:34px; font-size:12px;">' + initials + '</div>'
            dir_html += '<div><div style="font-weight:700; font-size:13px;">' + row["empresa"] + '</div>'
            dir_html += '<div style="font-size:11px; color:#6b7280;">' + row["sector"] + '</div></div>'
            dir_html += '</div>'
            dir_html += '<span class="tb-tag">' + str(row["n_vacantes"]) + ' vacantes</span>'
            dir_html += '</div>'
        dir_html += '</div>'
        st.markdown(dir_html, unsafe_allow_html=True)

        contact_cols = st.columns(len(empresas_stats.head(3)))
        for i, (_, row) in enumerate(empresas_stats.head(3).iterrows()):
            with contact_cols[i]:
                if st.button("📩 Contactar " + row["empresa"], key="uni_contact_" + row["empresa"], use_container_width=True):
                    st.toast("✅ Solicitud de alianza enviada a " + row["empresa"], icon="📩")

    with col_right:
        gap_html = '<div class="tb-card">'
        gap_html += '<div style="font-weight:700; font-size:15px; margin-bottom:4px;">Habilidades más pedidas vs. nivel de los candidatos</div>'
        gap_html += '<div style="font-size:11px; color:#94a3b8; margin-bottom:12px;">Demanda relativa en vacantes activas comparada con el nivel promedio registrado por los candidatos</div>'
        cats_sorted = sorted(CATEGORIES, key=lambda c: -demanda_pct[c])
        for c in cats_sorted:
            dpct = demanda_pct[c] * 100
            opct = oferta_pct[c] * 100
            gap_html += '<div style="margin-bottom:10px;">'
            gap_html += '<div style="font-size:12px; font-weight:700; margin-bottom:3px;">' + CATEGORY_LABELS.get(c, c) + '</div>'
            gap_html += '<div style="display:flex; align-items:center; gap:6px; margin-bottom:2px;">'
            gap_html += '<span style="font-size:10px; color:#6b7280; width:52px;">Pedida</span>'
            gap_html += '<div style="background:#e5e7eb; border-radius:6px; height:7px; flex:1;"><div style="background:#6366f1; border-radius:6px; height:7px; width:' + f"{dpct:.0f}" + '%;"></div></div>'
            gap_html += '<span style="font-size:10px; color:#6b7280; width:30px;">' + f"{dpct:.0f}" + '%</span>'
            gap_html += '</div>'
            gap_html += '<div style="display:flex; align-items:center; gap:6px;">'
            gap_html += '<span style="font-size:10px; color:#6b7280; width:52px;">Candidatos</span>'
            gap_html += '<div style="background:#e5e7eb; border-radius:6px; height:7px; flex:1;"><div style="background:#22c55e; border-radius:6px; height:7px; width:' + f"{opct:.0f}" + '%;"></div></div>'
            gap_html += '<span style="font-size:10px; color:#6b7280; width:30px;">' + f"{opct:.0f}" + '%</span>'
            gap_html += '</div></div>'
        gap_html += '</div>'
        st.markdown(gap_html, unsafe_allow_html=True)

        if st.button("📅 Crear evento con empresas", use_container_width=True):
            st.toast("✅ Evento creado (vista ilustrativa — no se guarda)", icon="📅")