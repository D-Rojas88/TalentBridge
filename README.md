# TalentBridge — Prototipo funcional

Prototipo híbrido de matching de talento universitario basado en habilidades y explicaciones auditables.

## Cómo correrlo

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Correr todo el pipeline de una vez (datos, modelo, evaluaciones)
cd src
python run_all.py

# 3. Lanzar la demo interactiva
cd ../app
streamlit run app.py
```

`run_all.py` corre en orden: generación de datos → entrenamiento del
modelo → análisis de sensibilidad → métricas de ranking → armonización
glass-box/modelo, y se detiene si algún paso falla.

La app abre en `http://localhost:8501` con dos vistas seleccionables desde
la barra superior: **Vista candidato** y **Vista empresa**.

Para abrir los notebooks (`notebooks/eda.ipynb`, `notebooks/clustering.ipynb`),
basta con tener `jupyter` y `ipykernel` instalados (ya están en
`requirements.txt`) y abrirlos desde VS Code o `jupyter notebook`.

## Estructura

```
talentbridge/
├── requirements.txt
├── README.md
├── data/
│   ├── candidatos.csv               # 600 candidatos: carrera, disciplina, semestre, graduación, habilidades
│   ├── vacantes.csv                 # 120 vacantes: empresa, sector, disciplina afín, graduación buscada, habilidades
│   ├── candidatos_segmentados.csv   # candidatos + segmento de clustering (generado por clustering.ipynb)
│   ├── pares_candidato_vacante.csv  # 4000 pares etiquetados (match/no match) para entrenar el modelo
│   ├── skill_taxonomy.json          # taxonomía de habilidades (9 categorías, alineadas a la WEF Global Skills Taxonomy)
│   └── taxonomia_estandarizada.md   # mapeo documentado contra la WEF Global Skills Taxonomy (ESCO + O*NET)
├── models/
│   ├── matching_model.joblib        # modelo entrenado (GradientBoostingRegressor)
│   ├── metrics.json                 # F1, AUC, R², MAE, matriz de confusión, importancia de variables
│   ├── ranking_metrics.json         # Precision@k, NDCG@k, MRR (evaluación de ranking, no solo clasificación)
│   ├── score_harmonization.json     # concordancia entre el puntaje glass-box y la predicción del modelo
│   └── model_comparison.json        # comparación clasificador vs. regresor (evidencia de por qué se eligió el regresor)
├── src/
│   ├── generate_data.py         # generación de datos sintéticos (taxonomía WEF, disciplina solo informativa)
│   ├── features.py              # feature engineering + compatibility_score (puntaje final) + profile_fit
│   ├── train_model.py           # entrenamiento del modelo de regresión (split agrupado por vacante)
│   ├── explain.py               # módulo de explicabilidad (glass box)
│   ├── sensitivity_analysis.py  # verifica que el sistema no dependa frágilmente de los umbrales elegidos
│   ├── ranking_evaluation.py    # métricas de ranking: Precision@k, NDCG@k, MRR
│   ├── score_harmonization.py   # concordancia entre el puntaje glass-box y el modelo entrenado
│   ├── model_comparison.py      # comparación clasificador vs. regresor (por qué se eligió el regresor)
│   └── run_all.py               # corre todo el pipeline de arriba en orden, en un solo comando
├── notebooks/
│   ├── eda.ipynb                # análisis exploratorio de datos
│   └── clustering.ipynb         # segmentación no supervisada (K-Means sobre categorías WEF + PCA)
└── app/
    └── app.py                   # demo interactiva Streamlit (vista candidato + vista empresa)
```

## Resultado ya verificado

- **F1 = 0.888** sobre el conjunto de prueba (criterio de éxito del anteproyecto: ≥ 0.75 ✅)
- **AUC = 0.977**
- **R² = 0.916**, **MAE = 0.043** (el modelo es de regresión: predice el
  puntaje continuo directamente, no una clase binaria — ver sección
  siguiente)
- **División train/test agrupada por vacante** (`GroupShuffleSplit`, no por
  par aleatorio): 90 vacantes en entrenamiento, 30 en prueba, con
  **cero solapamiento** verificado explícitamente en el código.
- Variable más determinante: overlap ponderado de habilidades (~90-93%
  de la importancia del modelo, el número exacto varía un poco cada
  vez que se regeneran los datos — ver nota abajo), seguida de la
  brecha de experiencia (~5-6%). Las tres señales nuevas (semillero de
  investigación, liderazgo estudiantil, deporte competitivo — ver
  sección "Señales de actividad extracurricular") tienen cada una
  peso pequeño pero genuino (~0.4-0.6%), similar al de disponibilidad.
- Corre `python train_model.py` para ver el número exacto de tu última
  ejecución (queda también guardado en `models/metrics.json`).

**Nota sobre por qué los números varían entre ejecuciones:**
`generate_data.py` usa un único generador aleatorio con semilla fija —
determinístico, pero cualquier cambio en el código que agregue o quite
una llamada a ese generador desplaza toda la secuencia aleatoria que viene después,
produciendo candidatos y habilidades distintos a los de antes. Por eso
el % exacto de `overlap_weighted` se mueve un poco (89%, 91%, 93%)
cada vez que se toca `generate_data.py` — no es inestabilidad del
modelo, es una consecuencia esperada de cómo funciona el generador.

### ¿Por qué un modelo de regresión y no un clasificador?

La primera versión usaba `GradientBoostingClassifier`. Se cambió a
`GradientBoostingRegressor` (que predice `true_compat_score`
directamente) tras comparar ambos formalmente en
`src/model_comparison.py`: el regresor iguala o mejora al clasificador
en F1, AUC y métricas de ranking, y **mejora notablemente la
correlación con la fórmula glass-box** (ver más abajo) — sin ningún
trade-off. La razón técnica: un clasificador entrenado sobre una
etiqueta binaria tiende a comprimir sus probabilidades hacia 0 o 1,
lo cual limita cuánto puede parecerse en orden a un puntaje continuo
como el de la fórmula.

### Señales de actividad extracurricular

Además de habilidades y disponibilidad, el candidato tiene tres
señales booleanas apropiadas para un perfil de **primer empleo o
prácticas** (a diferencia de la experiencia laboral formal, que este
público objetivo por definición no suele tener):

- `semillero_investigacion` — participación en semillero de investigación
- `liderazgo_estudiantil` — rol de liderazgo en una organización estudiantil
- `deporte_competitivo` — participación deportiva competitiva (precedente:
  plataformas de reclutamiento de campus como LinkedIn/Handshake sí
  valoran esto como señal de disciplina y manejo del tiempo)

Cada una aporta un bono moderado (`ACTIVIDAD_BONUS = 0.03`) tanto en la
etiqueta de entrenamiento como en la fórmula glass-box — nunca
dominan el puntaje, son un complemento.

### Métricas de ranking (no solo clasificación)

TalentBridge funciona como un sistema de **recomendación y
ordenamiento** (se muestran "top 5"), no solo un clasificador binario.
`src/ranking_evaluation.py` mide específicamente esa capacidad,
agrupando por vacante:

| Métrica | Valor aproximado |
|---|---|
| Precision@3 | ~0.99 |
| NDCG@3 | ~0.99 |
| Precision@5 | ~0.99 |
| NDCG@5 | ~0.99 |
| MRR | ~1.0 |

**Interpretación honesta:** estos valores son muy altos, lo cual es
consistente tanto con que el modelo ordena bien, como con la
limitación de circularidad: el patrón es fácil de aprender porque la
etiqueta se generó con una fórmula similar a la que domina las
features del modelo.

### Armonización entre el puntaje visible y el modelo

El número que ve el usuario (fórmula glass-box) y la predicción del
modelo entrenado no son la misma cosa — ver la sección siguiente.
`src/score_harmonization.py` mide qué tan de acuerdo están:

| Métrica | Valor aproximado |
|---|---|
| Correlación de Spearman (¿ordenan igual?) | ~0.40 |
| Correlación de Pearson | ~0.41 |
| Tasa de acuerdo en decisión binaria (umbral 0.5) | ~73-78% |

La correlación de orden es moderada, no perfecta. Es un hallazgo real,
documentado: la fórmula glass-box y el modelo entrenado
capturan la misma señal dominante (habilidades), pero no son
intercambiables número por número — por eso la app siempre presenta el
número del modelo como *"estimación del modelo (regresión)"*
secundaria, nunca como si fuera el mismo número que el puntaje
principal.

### Análisis de sensibilidad de la capa glass-box

Los parámetros de la capa de compatibilidad (`CRITICAL_ABSENCE_PENALTY`,
`PROFILE_MISMATCH_PENALTY`) se eligieron por diseño, no se calibraron
con datos reales. `src/sensitivity_analysis.py` verifica que las
recomendaciones del sistema no dependan frágilmente de esos valores:
al variar `CRITICAL_ABSENCE_PENALTY` entre 0.3 y 0.7 (más del doble del
valor en producción, 0.5), el top-5 de vacantes/candidatos sugeridos se
mantiene igual en 4 a 5 de 5 casos.

## Cómo se calcula el "match" que ve el usuario

Es importante para la sustentación distinguir dos cosas distintas que
conviven en la app:

1. **El modelo de Machine Learning** (`GradientBoostingRegressor`,
   entrenado en `train_model.py`) — predice directamente un **puntaje
   continuo** (`predict()`, ej. 0.73), del cual se deriva la etiqueta
   `Match`/`No-match` con el mismo umbral (0.5) usado para generar los
   datos. En la interfaz aparece como *"Estimación del modelo de IA
   (regresión): Candidato viable — puntaje 73.0%"* — es un dato
   secundario, y el F1/AUC de arriba se calculan binarizando esa
   estimación continua.

2. **El puntaje de compatibilidad principal** (el que ve primero el
   usuario) — es una fórmula transparente ("glass box") construida en
   `features.py` / `explain.py`, no la salida cruda del modelo:
   - Promedio ponderado por importancia de cada habilidad requerida.
   - **Penalización adicional** si el candidato tiene ausencia TOTAL
     (0%) en alguna habilidad pedida.
   - **Ajuste por disponibilidad**: coincidencia exacta con el año de
     graduación buscado por la vacante.
   - **Bono moderado** por semillero de investigación, liderazgo
     estudiantil o deporte competitivo (ver sección "Señales de
     actividad extracurricular").

   **La carrera no participa en el puntaje en absoluto** — ni en la
   fórmula, ni como feature del modelo, ni en la etiqueta de
   entrenamiento. Se muestra en la interfaz únicamente como dato de
   contexto (disciplina del candidato vs. disciplina afín de la
   vacante), sin filtrar ni castigar el match. Es una decisión de
   diseño explícita: exigir coincidencia de carrera reproduce el
   filtro por credenciales que el enfoque de *skills-first hiring* del
   proyecto busca evitar (ver `data/taxonomia_estandarizada.md`,
   sección 5). Por el mismo motivo se descartó incluir la carrera como
   feature "solo para demostrar que el modelo la ignora" — sería un
   argumento circular, dado que la etiqueta de entrenamiento nunca
   dependió de ella.

   Esta capa es intencionalmente auditable, para poder explicar en la
   sustentación exactamente por qué salió cada número, sin depender de
   una caja negra ni de librerías externas tipo SHAP.

## Taxonomía de habilidades

Las 9 categorías de habilidades (`data_science_analysis`,
`artificial_intelligence`, `software_programming`, `web_development`,
`cloud_computing`, `productivity_software`, `working_with_people`,
`self_management`, `innovation_creativity`) están alineadas contra la
**WEF Global Skills Taxonomy** (World Economic Forum, 2021 y 2025),
que a su vez sintetiza ESCO y O*NET. El mapeo completo, con fuentes
citables y limitaciones honestas, está en
`data/taxonomia_estandarizada.md`. No son categorías ad-hoc inventadas
para el proyecto — cada una corresponde a un concepto de Nivel 4 de un
marco reconocido internacionalmente.

## Disciplina (dato informativo, no criterio de match)

Cada candidato tiene una `disciplina` y cada vacante una
`disciplina_afin` (3 disciplinas amplias: *Ingeniería y Tecnología*,
*Ciencias Económicas y Administrativas*, *Ciencias Exactas* —
agrupando las 6 carreras del dataset). Es **puramente informativo**:
se muestra en la interfaz para dar contexto, pero no afecta el
puntaje, no es feature del modelo, y no filtra candidatos. Se usan
disciplinas amplias (no la carrera exacta) para que quede claro que es
contexto orientativo, no un requisito — coherente con el enfoque de
skills-first hiring del proyecto.

## Vista candidato

Candidato fijo de demo: `C0369` (Administración, con semillero de
investigación y deporte competitivo, buenos matches ~95%, 90%, 84%). Muestra sus 5 vacantes con mayor
compatibilidad; al abrir una, se ve: habilidades requeridas (verde =
cubierta, amarillo = brecha), chip informativo de disciplina + chip de
disponibilidad (graduación), veredicto claro, radar de habilidades,
brechas a trabajar (con recomendaciones de cursos de la Universidad
EAN y plataformas externas), y la estimación del modelo. También tiene
pestañas de **Eventos** y **Cursos** (vistas ilustrativas, marcadas
explícitamente como "próximamente").

## Vista empresa

Empresa fija de demo: `Compensar` (sus vacantes con mejor match,
ordenadas por candidatos calificados). No todos los 600 candidatos
"aplican" a cada vacante: se simula de forma determinista quién aplicó,
combinando una tasa base de aplicaciones "a ciegas" con un impulso
proporcional a la compatibilidad (autoselección) — ver
`simulate_applied()` en `app.py`. Cada vacante muestra cuántos de esos
aplicantes son **calificados** (≥60%) y **no calificados** (<60%). Al
entrar a una vacante: **candidatos sugeridos para contactar** (match
>80% sobre todo el universo de candidatos, no solo aplicantes) separados
de **todos los aplicantes**. Cualquier candidato se puede abrir para ver
su análisis completo, su historial laboral (ilustrativo) y un adjunto
de hoja de vida simulado. También tiene pestañas de **Eventos** y
**Comunidades** (ilustrativas — esta última es candidata natural para
poblarse con los segmentos de `clustering.ipynb` en una siguiente
iteración).

Vacante recomendada para la demo en vivo: **V0105** (6 candidatos por
encima del 80%, el mejor llega a ~87%).

**Nota:** los IDs de vacante/candidato de demo pueden cambiar cada vez
que se regenera el dataset (`generate_data.py` usa semilla fija, pero
la asignación exacta de IDs depende del orden de generación). Si algo
no cuadra, corre el pequeño script de búsqueda que identifica el mejor
candidato/vacante de demo con los datos actuales (documentado en el
historial de la conversación de desarrollo) antes de la sustentación.

## Umbrales usados (documentados en el código)

| Umbral | Valor | Uso |
|---|---|---|
| `GAP_THRESHOLD` | 80% | nivel mínimo para considerar una habilidad "cubierta" (verde) |
| `QUALIFIED_THRESHOLD` | 60% | puntaje mínimo para considerar "calificado" entre los aplicantes |
| `SUGGESTED_THRESHOLD` | 80% | puntaje mínimo para sugerir contactar activamente |
| `CRITICAL_ABSENCE_PENALTY` | 0.5 | penalización extra por habilidad requerida totalmente ausente |
| `PROFILE_MISMATCH_PENALTY` | 0.05 | penalización por disponibilidad (año de graduación no coincide exacto). No aplica a carrera/disciplina. |
| `BASE_APPLY_PROB` | 3% | probabilidad base de que cualquier candidato aplique (aplicaciones "a ciegas") |
| `SCORE_APPLY_BOOST` | 0.55 | cuánto aumenta esa probabilidad según la compatibilidad (autoselección) |


- Ensayar la demo en vivo con el candidato/vacante ya validados arriba.
- Llevar impresas las métricas (`models/metrics.json`,
  `models/ranking_metrics.json`, `models/score_harmonization.json`,
  `models/model_comparison.json`) para preguntas técnicas.
