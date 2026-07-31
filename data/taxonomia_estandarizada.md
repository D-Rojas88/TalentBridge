# Alineación de la taxonomía de habilidades con la WEF Global Skills Taxonomy

## 1. Propósito

TalentBridge estructura las habilidades de candidatos y vacantes en 9
categorías. Este documento describe la fuente externa con la que se
alinean esas categorías, la metodología del mapeo, y el alcance de esa
alineación. Las 9 categorías están implementadas directamente en el
código (`src/generate_data.py`, `src/features.py`, `src/explain.py`)
como las claves de la taxonomía de habilidades del proyecto — no son
una capa adicional ni un mapeo aparte del dato que efectivamente usa el
modelo.

## 2. Fuente utilizada

Se usó la **WEF Global Skills Taxonomy** del World Economic Forum,
documentada en dos publicaciones complementarias:

> World Economic Forum. (2021). *Building a common language for skills
> at work: A global taxonomy*. https://widgets.weforum.org/reskillingrevolution/wp-content/uploads/2021/01/Skills-Taxonomy_Final-1.pdf

> World Economic Forum. (2025). *Global skills taxonomy adoption
> toolkit: Defining a common skills language for a future-ready
> workforce*. https://reports.weforum.org/docs/WEF_Global_Skills_Taxonomy_Adoption_Toolkit_2025.pdf

El documento de 2025 no reemplaza al de 2021: es una guía de
implementación construida sobre la misma estructura de categorías, y
la reafirma citándola como fuente en sus notas al pie. Ambos se citan
en conjunto porque, entre los dos, confirman que la taxonomía sigue
vigente y en uso activo por el WEF cuatro años después de su
publicación original.

Esta fuente se prefirió sobre un mapeo directo contra ESCO u O*NET
(cada una con más de 13.900 conceptos) porque el propio documento de
2021 declara construirse sintetizando ambas: *"builds on the
recognized work taken forward by ESCO... and O*NET... by integrating
additional emerging skills"* (p. 2). Cada concepto de Nivel 3-4 de la
WEF cita además su fuente original (ESCO, O*NET, o ambas) en notas al
pie, lo que permite trazar cada categoría hasta la taxonomía europea o
estadounidense subyacente sin necesidad de procesar sus bases
completas.

La taxonomía WEF organiza las habilidades en 5 niveles de granularidad
creciente (Nivel 1 a Nivel 5), y su documentación establece
explícitamente que el Nivel 5 queda abierto para que cada organización
lo defina con su propio vocabulario (p. 8: *"Users can essentially
'plug in' their own taxonomy at level 5"*). Las 23 habilidades
específicas de TalentBridge (Python, SQL, Comunicación, etc.)
corresponden a ese Nivel 5; las 9 categorías del código corresponden
al Nivel 4.

## 3. Tabla de mapeo

| WEF Nivel 1 | WEF Nivel 2 | WEF Nivel 3 | WEF Nivel 4 (categoría en el código) | TalentBridge Nivel 5 (habilidad) |
|---|---|---|---|---|
| Skills and Knowledge | Digital and Technology | Technology Design and Programming | `data_science_analysis` | Análisis exploratorio, Power BI, Estadística aplicada |
| Skills and Knowledge | Digital and Technology | Technology Design and Programming | `artificial_intelligence` | Machine Learning, Deep Learning, NLP, MLOps |
| Skills and Knowledge | Digital and Technology | Technology Use, Monitoring and Control | `software_programming` | SQL, Python, JavaScript, Java, Git |
| Skills and Knowledge | Digital and Technology | Technology Design and Programming | `web_development` | APIs REST |
| Skills and Knowledge | Digital and Technology | Technology Use, Monitoring and Control | `cloud_computing` | AWS, Azure, Docker, Kubernetes |
| Skills and Knowledge | Digital and Technology | Technology Use, Monitoring and Control | `productivity_software` | Excel avanzado |
| Attitudes | Working with People | Leadership and Social Influence / Communication | `working_with_people` | Comunicación, Trabajo en equipo, Liderazgo |
| Attitudes | Self-Management | Resilience, Flexibility and Agility | `self_management` | Adaptabilidad |
| Skills and Knowledge | *(rama no digital)* | Innovation and Creativity | `innovation_creativity` | Resolución de problemas |

## 4. Evidencia corroborante: Education 4.0 Taxonomy

El WEF también publicó una taxonomía complementaria orientada a la
educación infantil y secundaria:

> World Economic Forum. (2023). *Defining Education 4.0: A taxonomy
> for the future of learning*. https://www3.weforum.org/docs/WEF_Defining_Education_4.0_2023.pdf

No se usó como fuente principal de TalentBridge porque su público
objetivo (*"young learners"*) no corresponde a la transición
universidad→primer empleo que aborda el proyecto. Sin embargo, cada
concepto de Education 4.0 trae su propio mapeo oficial hacia la Global
Skills Taxonomy, y coincide con las categorías usadas en la tabla
anterior — por ejemplo, *Adaptability* mapea a *"Attitudes/
Self-efficacy/Resilience, flexibility and agility/Adaptation to
change"*, y *Collaboration* mapea a *"Attitudes/Working with others/
Leadership and Social Influence"*. Que dos publicaciones distintas de
la WEF (2021 y 2023) coincidan en la misma categorización para las
habilidades blandas respalda la consistencia del mapeo.

## 5. Criterio de selección de las 23 habilidades

Es necesario distinguir dos decisiones metodológicas separadas:

- **Categorización** (a qué grupo pertenece cada habilidad): verificada
  contra la WEF Global Skills Taxonomy, según la tabla de la sección 3.
- **Selección** (por qué esas 23 habilidades y no otras): se
  eligieron por criterio propio, buscando representatividad para
  las 6 carreras y 5 sectores del prototipo, sin partir de un análisis
  cuantitativo de una fuente de demanda laboral externa.

Como referencia para una futura iteración que sí calibre la selección
contra datos reales, el *Future of Jobs Report 2025* del WEF reporta
las habilidades específicas con mayor crecimiento proyectado a nivel
global: *"AI and big data, Networks and cybersecurity, Technological
literacy, Creative thinking, Resilience, flexibility and agility"*
(citado en el Global Skills Taxonomy Adoption Toolkit, 2025, p. 15) —
que coinciden temáticamente con varias de las categorías ya usadas
(`artificial_intelligence`, `cloud_computing`, `software_programming`,
`innovation_creativity`, `self_management`).

## 6. Alcance y limitaciones

Este es un mapeo de correspondencia conceptual construido manualmente
contra la documentación pública de la WEF, no un cruce automatizado
verbo a verbo contra la base completa de ESCO u O*NET (que juntas
superan los 13.900 conceptos, y cuyo procesamiento excede el alcance
de tiempo de este prototipo). Su función es demostrar que el
vocabulario de habilidades de TalentBridge no es arbitrario — cada una
de las 9 categorías tiene un equivalente reconocido internacionalmente
— y dejar trazabilidad para que una siguiente iteración pueda
profundizar el cruce directo contra ESCO u O*NET adaptado y validado
para el contexto colombiano.
