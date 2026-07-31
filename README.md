# TalentBridge — Prototipo funcional

Plataforma inteligente de matching de talento universitario basada en
aprendizaje automático explicable. Corresponde al Anexo A del
anteproyecto (Universidad EAN, 2026).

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
glass-box/modelo, y se detiene si algún paso falla. Si prefieres
correr los pasos uno por uno (por ejemplo para revisar la salida de
cada uno con calma), están documentados en la sección de Estructura
más abajo.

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
│   ├── candidatos.csv               # 600 candidatos: carrera, semestre, año de graduación, habilidades
│   ├── vacantes.csv                 # 120 vacantes: empresa, sector, carrera/graduación buscada, habilidades requeridas
│   ├── candidatos_segmentados.csv   # candidatos + segmento de clustering (generado por clustering.ipynb)
│   ├── pares_candidato_vacante.csv  # 4000 pares etiquetados (match/no match) para entrenar el modelo
│   ├── skill_taxonomy.json          # taxonomía de habilidades (9 categorías, alineadas a la WEF Global Skills Taxonomy)
│   └── taxonomia_estandarizada.md   # mapeo documentado contra la WEF Global Skills Taxonomy (ESCO + O*NET)
├── models/
│   ├── matching_model.joblib        # modelo entrenado (GradientBoostingClassifier)
│   ├── metrics.json                 # F1, AUC, precisión, recall, matriz de confusión, importancia de variables
│   ├── ranking_metrics.json         # Precision@k, NDCG@k, MRR (evaluación de ranking, no solo clasificación)
│   └── score_harmonization.json     # concordancia entre el puntaje glass-box y la predicción del modelo
├── src/
│   ├── generate_data.py         # generación de datos sintéticos (taxonomía WEF, afinidad carrera/sector)
│   ├── features.py              # feature engineering + compatibility_score (puntaje final) + profile_fit
│   ├── train_model.py           # entrenamiento y evaluación del modelo (split agrupado por vacante)
│   ├── explain.py               # módulo de explicabilidad (glass box)
│   ├── sensitivity_analysis.py  # verifica que el sistema no dependa frágilmente de los umbrales elegidos
│   ├── ranking_evaluation.py    # métricas de ranking: Precision@k, NDCG@k, MRR
│   ├── score_harmonization.py   # concordancia entre el puntaje glass-box y el modelo entrenado
│   └── run_all.py               # corre todo el pipeline de arriba en orden, en un solo comando
├── notebooks/
│   ├── eda.ipynb                # análisis exploratorio de datos
│   └── clustering.ipynb         # segmentación no supervisada (K-Means sobre categorías WEF + PCA)
└── app/
    └── app.py                   # demo interactiva Streamlit (vista candidato + vista empresa)
```

## Resultado ya verificado

- **F1 = 0.85** sobre el conjunto de prueba (criterio de éxito del anteproyecto: ≥ 0.75 ✅)
- **AUC = 0.97**
- **División train/test agrupada por vacante** (`GroupShuffleSplit`, no por
  par aleatorio): 90 vacantes en entrenamiento, 30 en prueba, con
  **cero solapamiento** verificado explícitamente en el código — evita
  que el modelo sea evaluado con información de una vacante que ya
  "vio" parcialmente durante el entrenamiento.
- Variable más determinante: overlap ponderado de habilidades (~85% de la
  importancia del modelo), seguida de la brecha de experiencia.
- Corre `python train_model.py` para ver el número exacto de tu última
  ejecución (queda también guardado en `models/metrics.json`).

### Métricas de ranking (no solo clasificación)

TalentBridge funciona como un sistema de **recomendación y
ordenamiento** (se muestran "top 5"), no solo un clasificador binario.
`src/ranking_evaluation.py` mide específicamente esa capacidad,
agrupando por vacante y evaluando sobre las mismas 30 vacantes de
prueba que usa `train_model.py`:

| Métrica | Valor |
|---|---|
| Precision@3 | 0.956 |
| NDCG@3 | 0.965 |
| Precision@5 | 0.873 |
| NDCG@5 | 0.924 |
| MRR | 1.000 |

**Interpretación honesta:** estos valores son muy altos, lo cual es
consistente tanto con que el modelo ordena bien, como con la
limitación de circularidad descrita abajo — el patrón es fácil de
aprender porque la etiqueta se generó con una fórmula similar a la que
domina las features del modelo.

### Armonización entre el puntaje visible y el modelo

El número que ve el usuario (fórmula glass-box) y la predicción del
modelo entrenado no son la misma cosa — ver la sección siguiente.
`src/score_harmonization.py` mide qué tan de acuerdo están:

| Métrica | Valor |
|---|---|
| Correlación de Spearman (¿ordenan igual?) | 0.29 |
| Correlación de Pearson | 0.24 |
| Tasa de acuerdo en decisión binaria (umbral 0.5) | 78.7% |

La correlación de orden es modesta. Es un hallazgo real, no oculto:
la fórmula glass-box y el modelo entrenado capturan la misma señal
dominante (habilidades), pero no son intercambiables número por
número — por eso la app siempre presenta el número del modelo como
*"clasificación técnica"* secundaria, nunca como si fuera el mismo
número que el puntaje principal.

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

1. **El modelo de Machine Learning** (`GradientBoostingClassifier`,
   entrenado en `train_model.py`) — internamente predice una
   **probabilidad continua** (`predict_proba()`, ej. 0.942), que se usa
   de dos formas: (a) se convierte en la etiqueta `Match`/`No-match`
   (umbral 0.5), y (b) esa misma probabilidad se muestra como
   "confianza". En la interfaz aparece como *"Clasificación técnica del
   modelo de IA: Candidato viable (confianza 94.2%)"* — es un dato
   secundario, y el F1/AUC de arriba se calculan sobre la etiqueta
   binaria derivada de esa probabilidad.

2. **El puntaje de compatibilidad principal** (el que ve primero el
   usuario) — es una fórmula transparente ("glass box") construida en
   `features.py` / `explain.py`, no la salida cruda del modelo:
   - Promedio ponderado por importancia de cada habilidad requerida.
   - **Penalización adicional** si el candidato tiene ausencia TOTAL
     (0%) en alguna habilidad pedida.
   - **Ajuste por disponibilidad**: coincidencia exacta con el año de
     graduación buscado por la vacante.

   La **carrera NO penaliza el puntaje** — se muestra en la interfaz
   como dato de contexto (chip informativo), pero no filtra ni castiga
   el match. Es una decisión de diseño explícita, no un descuido:
   exigir coincidencia exacta de carrera reproduce el filtro por
   credenciales que el enfoque de *skills-first hiring* del proyecto
   busca evitar (ver `data/taxonomia_estandarizada.md`, sección 5).
   Por el mismo motivo, `carrera_ok` tampoco es una variable del
   modelo (`FEATURE_COLUMNS` en `features.py`) — incluirla solo para
   demostrar que el modelo la ignora sería un argumento circular,
   dado que la etiqueta de entrenamiento ya no depende de la carrera.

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

## Vista candidato

Candidato fijo de demo: `C0020` (Economía, buenos matches: 90%, 86%, 78%...).
Muestra sus 5 vacantes con mayor compatibilidad; al abrir una, se ve:
habilidades requeridas (verde = cubierta, amarillo = brecha), chip
informativo de carrera + chip de disponibilidad (graduación), veredicto
claro, radar de habilidades, brechas a trabajar (con recomendaciones de
cursos de la Universidad EAN y plataformas externas), y la clasificación
técnica del modelo. También tiene pestañas de **Eventos** y **Cursos**
(vistas ilustrativas, marcadas explícitamente como "próximamente").

## Vista empresa

Empresa fija de demo: `Compensar` (8 de sus vacantes con mejor match,
ordenadas por candidatos calificados). No todos los 600 candidatos
"aplican" a cada vacante: se simula de forma determinista quién aplicó,
combinando una tasa base de aplicaciones "a ciegas" con un impulso
proporcional a la compatibilidad (autoselección) — ver
`simulate_applied()` en `app.py`. Cada vacante muestra cuántos de esos
aplicantes son **calificados** (≥60%) y **no calificados** (<60%). Al
entrar a una vacante: **candidatos sugeridos para contactar** (match
>80% sobre todo el universo de candidatos, no solo aplicantes — como
búsqueda proactiva de un reclutador) separados de **todos los
aplicantes**. Cualquier candidato se puede abrir para ver su análisis
completo, su historial laboral (ilustrativo) y un adjunto de hoja de
vida simulado. También tiene pestañas de **Eventos** y **Comunidades**
(ilustrativas — esta última es candidata natural para poblarse con los
segmentos de `clustering.ipynb` en una siguiente iteración).

Vacante recomendada para la demo en vivo: **V0016** (4 candidatos por
encima del 80%, el mejor llega a 89%).

## Umbrales usados (documentados en el código)

| Umbral | Valor | Uso |
|---|---|---|
| `GAP_THRESHOLD` | 80% | nivel mínimo para considerar una habilidad "cubierta" (verde) |
| `QUALIFIED_THRESHOLD` | 60% | puntaje mínimo para considerar "calificado" entre los aplicantes |
| `SUGGESTED_THRESHOLD` | 80% | puntaje mínimo para sugerir contactar activamente |
| `CRITICAL_ABSENCE_PENALTY` | 0.5 | penalización extra por habilidad requerida totalmente ausente |
| `PROFILE_MISMATCH_PENALTY` | 0.05 | penalización por disponibilidad (año de graduación no coincide exacto). Ya no aplica a carrera. |
| `BASE_APPLY_PROB` | 3% | probabilidad base de que cualquier candidato aplique (aplicaciones "a ciegas") |
| `SCORE_APPLY_BOOST` | 0.55 | cuánto aumenta esa probabilidad según la compatibilidad (autoselección) |

## Pendiente antes de la sustentación

- Documento escrito formal (si aún no está armado).
- ✅ Cuaderno con EDA documentado (`notebooks/eda.ipynb`).
- ✅ Notebook con segmentación no supervisada (`notebooks/clustering.ipynb`).
- ✅ Métricas de ranking (`src/ranking_evaluation.py`).
- ✅ Armonización glass-box/modelo (`src/score_harmonization.py`).
- ✅ Taxonomía estandarizada (`data/taxonomia_estandarizada.md`).
- Matriz de amenazas de ciberseguridad en el documento (texto, no
  código): cifrado en reposo, control de acceso, anonimización
  conforme a la Ley 1581 de 2012.
- Narrativa ejecutiva de resultados para la sustentación.
- Ensayar la demo en vivo con el candidato/vacante ya validados arriba.
- Llevar impresas las métricas (`models/metrics.json`,
  `models/ranking_metrics.json`, `models/score_harmonization.json`)
  para preguntas técnicas.
