# TalentBridge — Prototipo funcional

Plataforma inteligente de matching de talento universitario basada en
aprendizaje automático explicable. 

## Cómo correrlo

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Generar el dataset sintético (600 candidatos, 120 vacantes, 4000 pares)
cd src
python generate_data.py

# 3. Entrenar el modelo y ver métricas (F1, AUC, precisión, recall)
python train_model.py

# 4. Lanzar la demo interactiva
cd ../app
streamlit run app.py
```

La app abre en `http://localhost:8501` con dos vistas seleccionables desde
la barra superior: **Vista candidato** y **Vista empresa**.

Para abrir el notebook de análisis exploratorio (`notebooks/eda.ipynb`),
basta con tener `jupyter` y `ipykernel` instalados (ya están en
`requirements.txt`) y abrirlo desde VS Code o `jupyter notebook`.

## Estructura

```
talentbridge/
├── requirements.txt
├── README.md
├── data/                        # datasets generados (csv) + taxonomía de habilidades
│   ├── candidatos.csv           # 600 candidatos: carrera, semestre, año de graduación, habilidades
│   ├── vacantes.csv             # 120 vacantes: empresa, sector, carrera/graduación buscada, habilidades requeridas
│   ├── pares_candidato_vacante.csv  # 4000 pares etiquetados (match/no match) para entrenar el modelo
│   └── skill_taxonomy.json      # taxonomía de habilidades por categoría
├── models/
│   ├── matching_model.joblib    # modelo entrenado (GradientBoostingClassifier)
│   └── metrics.json             # F1, AUC, precisión, recall, matriz de confusión, importancia de variables
├── src/
│   ├── generate_data.py         # generación de datos sintéticos (con afinidad carrera/sector realista)
│   ├── features.py              # feature engineering + compatibility_score (puntaje final) + profile_fit
│   ├── train_model.py           # entrenamiento y evaluación del modelo (split agrupado por vacante)
│   ├── explain.py               # módulo de explicabilidad (glass box)
│   └── sensitivity_analysis.py  # verifica que el sistema no dependa frágilmente de los umbrales elegidos
├── notebooks/
│   ├── eda.ipynb                # análisis exploratorio de datos
│   └── clustering.ipynb         # segmentación no supervisada de perfiles (K-Means + PCA)
└── app/
    └── app.py                   # demo interactiva Streamlit (vista candidato + vista empresa)
```

## Resultado ya verificado

- **F1 = 0.77** sobre el conjunto de prueba (criterio de éxito del anteproyecto: ≥ 0.75 ✅)
- **AUC = 0.945**
- **División train/test agrupada por vacante** (`GroupShuffleSplit`, no por
  par aleatorio): 90 vacantes en entrenamiento, 30 en prueba, con
  **cero solapamiento** verificado explícitamente en el código. Esto
  evita que el modelo sea evaluado con información de una vacante que
  ya "vio" parcialmente durante el entrenamiento, lo cual habría
  inflado el desempeño reportado de forma artificial.
- Variable más determinante: overlap ponderado de habilidades (~82% de la
  importancia del modelo), seguida de la brecha de experiencia.
- Corre `python train_model.py` para ver el número exacto de tu última
  ejecución (queda también guardado en `models/metrics.json`).

### Análisis de sensibilidad de la capa glass-box

Los parámetros de la capa de compatibilidad (`CRITICAL_ABSENCE_PENALTY`,
`PROFILE_MISMATCH_PENALTY`) se eligieron por diseño, no se calibraron
con datos reales. `src/sensitivity_analysis.py` verifica que las
recomendaciones del sistema no dependan frágilmente de esos valores:
al variar `CRITICAL_ABSENCE_PENALTY` entre 0.3 y 0.7 (más del doble del
valor en producción, 0.5), el top-5 de vacantes/candidatos sugeridos se
mantiene igual en 4 a 5 de 5 casos. Corre `python sensitivity_analysis.py`
para reproducirlo.

## Cómo se calcula el "match" que ve el usuario

Es importante dos cosas distintas que conviven en la app:

1. **El modelo de Machine Learning** (`GradientBoostingClassifier`,
   entrenado en `train_model.py`) — predice Match/No-match y tiene el
   F1/AUC de arriba. Se muestra en la interfaz como *"Clasificación
   técnica del modelo de IA"* (dato secundario, con su nivel de confianza).

2. **El puntaje de compatibilidad principal** (el que ve primero el
   usuario) — es una fórmula transparente ("glass box") construida en
   `features.py` / `explain.py`, no la salida cruda del modelo:
   - Promedio ponderado por importancia de cada habilidad requerida.
   - **Penalización adicional** si el candidato tiene ausencia TOTAL
     (0%) en alguna habilidad pedida — un promedio simple subestima
     ese riesgo, por eso se penaliza aparte.
   - **Ajuste por perfil académico**: coincidencia de carrera y año de
     graduación buscado. El año de graduación debe coincidir
     **exactamente** (sin tolerancia), por decisión explícita del
     proyecto.

   
## Vista candidato

Candidato fijo de demo: `C0424` (buenos matches: 89%, 88%, 74%...).
Muestra sus 5 vacantes con mayor compatibilidad; al abrir una, se ve:
habilidades requeridas (verde = cubierta, amarillo = brecha), chips de
carrera/graduación, veredicto claro, radar de habilidades, brechas a
trabajar (con recomendaciones de cursos de la Universidad EAN y
plataformas externas), y la clasificación técnica del modelo.

## Vista empresa

Empresa fija de demo: `Grupo Éxito` (8 de sus vacantes con mejor match,
ordenadas por candidatos calificados). No todos los 600 candidatos
"aplican" a cada vacante: se simula de forma determinista quién aplicó,
combinando una tasa base de aplicaciones "a ciegas" con un impulso
proporcional a la compatibilidad (autoselección) — ver
`simulate_applied()` en `app.py`. Cada vacante muestra cuántos de esos
aplicantes son **calificados** (≥60%) y **no calificados** (<60%). Al
entrar a una vacante: **candidatos sugeridos para contactar** (match
>80% sobre todo el universo de candidatos, no solo aplicantes — como
búsqueda proactiva de un reclutador) separados de **todos los
aplicantes** (los que sí aplicaron, calificados y no calificados).
Cualquier candidato se puede abrir para ver su análisis completo (mismo
componente que la vista candidato).


## Umbrales usados 

| Umbral | Valor | Uso |
|---|---|---|
| `GAP_THRESHOLD` | 80% | nivel mínimo para considerar una habilidad "cubierta" (verde) |
| `QUALIFIED_THRESHOLD` | 60% | puntaje mínimo para considerar "calificado" entre los aplicantes |
| `SUGGESTED_THRESHOLD` | 80% | puntaje mínimo para sugerir contactar activamente (sobre todo el universo de candidatos) |
| `CRITICAL_ABSENCE_PENALTY` | 0.5 | penalización extra por habilidad requerida totalmente ausente |
| `PROFILE_MISMATCH_PENALTY` | 0.15 | penalización por no coincidir en carrera o año de graduación (exacto, sin tolerancia) |
| `BASE_APPLY_PROB` | 3% | probabilidad base de que cualquier candidato aplique (aplicaciones "a ciegas") |
| `SCORE_APPLY_BOOST` | 0.55 | cuánto aumenta esa probabilidad según la compatibilidad (autoselección) |


