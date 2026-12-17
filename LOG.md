PLAYGROUND S6E12 — JORNADA 1: SETUP + DESCARGA + PRIMER CHEQUEO DE DATOS

Fecha: 02/12/2026

# Setup del proyecto:

- Proyecto nuevo playground-s6e12 con uv: uv init → dependencias heredadas del pyproject.toml de Clientes (mismas versiones de pandas/scikit-learn) → uv sync.
- Kernel registrado: "Python (playground-s6e12)" vía ipykernel.
- Estructura: Datos/Raw/ (intocable), Datos/Processed, Modelos/, LOG.md, README.md.
- Contraste con Clientes: se crea ambiente propio (no compartido) para poder añadir librerías nuevas (lightgbm/xgboost pendientes) sin tocar el proyecto cerrado.
- Descarga de datos (API de Kaggle)
- Descarga por API con credenciales ~/.kaggle/kaggle.json, patrón idempotente: si train.csv existe, no re-descarga (regenerable en caso de catástrofe ✓).
- Descargados a Datos/Raw/: train.csv, test.csv, sample_submission.csv + dataset original de Employee Attrition (enlazado en la competición).
- Regla: Datos/Raw/ excluido de git; regeneración documentada vía notebook.

## Competición S6E12:

- Clasificación binaria: predecir probabilidad de attrition (desgaste laboral). Dataset sintético generado desde el dataset real IBM Employee Attrition.
- * Métrica: ROC AUC* sobre probabilidades (confirmado en Overview).
- Consecuencias metodológicas frente al "churn": 
    - (a) el umbral desaparece del concurso (AUC evalúa ranking completo, submission = probabilidades crudas); 
    - (b) class_weight pierde protagonismo (AUC invariante a transformaciones monotónicas);
    - (c) las curvas ROC pasan a ser el actor principal.

## Chequeo de train:

- 699.689 filas × 29 columnas. 0 nulos, 0 duplicados, 0 id repetidos.
- Tipado: 21 numéricas, 7 categóricas (str de pandas), 1 booleana (uses_ai_tools_at_work). Sin missing → no habrá fase de imputación.
- Clasificador de tipos con pd.api.types reutilizado.
- Convención: comentarios bilingües ES/EN para publicación futura del notebook en Kaggle (título principal primero, traducción debajo; prints en un solo idioma).
## Chequeo de test:

- 299.867 filas × 28 columnas: idéntico a train salvo attrition. 0 nulos, 0 duplicados.
- Verificación de esquema con loop "Coincide / Solo en df1" → solo difiere el target ✓.
- Proporción train/test ≈ 70/30.

## Chequeo del dataset original:

- 5.000 filas × 29 columnas. Todas las columnas coinciden con train salvo el identificador: employee_id ↔ id (misma posición 0).
- Target attrition en texto ("Yes"/"No") — causó un KeyError: 0 al indexar value_counts() por etiqueta (lección: posición ≠ etiqueta; usar iloc o la etiqueta real).
- Prevalencias: original 17.9% Yes (895/5000) vs sintético 17.79% — generación fiel al fenómeno.

## Chequeo de los datasets de train y original conjunto:

- 699.689 + 5.000 = 704.689 filas, sin deduplicación; El dataset original no contiene copias del dataset de train.
- El original aporta información genuinamente nueva (datos reales no vistos por el sintético) — modesta en volumen, pero auténtica. Refuerza la decisión de incorporarlo.

## DECISIONES:

- El original se incorpora al entrenamiento: mapear Yes/No → 1/0, eliminar employee_id (identificador no entrena, criterio customer_id en churn). Verificación empírica pendiente por ablación en fase de modelos (entrenar con/sin original, comparar AUC CV).
- Test ni tocar (regla dura adaptada): test de Kaggle intocable; el original solo aporta filas a train.
- Pendiente de decidir en fase de modelos: ponderación de filas originales vs sintéticas (mezcla simple a partes iguales para el primer ablation).

## Incidentes:

KeyError: 0 al indexar value_counts()[0]: el índice del value_counts son etiquetas (texto), no posiciones. Resuelto con iloc. Documentado como lección de indexado.
## Próxima jornada:

### Notebook de EDA:
0. Fusión de datasets
1. Distribuciones.
2. Correlaciones/ranking |r|.
3. Cruces con target.
4. Hipótesis falsables. 
5. Comparación visual sintético vs original (rangos y niveles de categóricas) para completar la verificación de compatibilidad.

-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


PLAYGROUND S6E12 — JORNADA 2: PREPROCESAMIENTO — FUSIÓN TRAIN + ORIGINAL

Fecha: 03/12/2026

# Plan ejecutado:

- Carga de train, test y original (desde Datos/Raw/).
- Drop de id (train) y employee_id (original) — identificadores no entrenan (criterio customer_id en churn).
- Drop de id en test con guardado previo permanente: ids_test.parquet en ../Datos/Processed/ (los ids de test vinculan las predicciones con la submission futura).
- Mapeo Yes/No → 1/0 del target en train Y original (descubrimiento: ambos traían el target en texto; la jornada 1 lo supimos solo del original). Loop sobre (train, original) para transformación idéntica centralizada. Asserts: valores ∈ {0,1} y prevalencia > 0.15 en ambos (anti-inversión).
- Concat → train_ampliado: 704.689 filas (699.689 + 5.000, sin deduplicación: el chequeo de solapamiento del notebook de descarga dio 0 filas compartidas).
- Persistencia en ../Datos/Processed/: train.parquet (completo, con target — el notebook de modelos separará X/y), test.parquet, ids_test.parquet. index=False al guardar.
- Sanity checks:
    - Shape: (704689, 28) ✓. 
    - y test (299867, 28) ✓.
    - Prevalencia del ampliado: 17.79% ✓ (intermedia entre sintético 17.79% y original 17.9%, coherente con el peso del original ~0.7%).
    - Target int64, 0 nulos tras fusión ✓.

## Decisiones:

- El original entra al train completo (5.000 filas genuinas, 0 solapamiento); verificación de su valor real por ablation en fase de modelos.
- Sin columna de procedencia sintético/original por ahora (mezcla simple); ponderación queda como decisión pendiente de fase de modelos.

## Próxima jornada:

Notebook de EDA.

PLAYGROUND S6E12 — JORNADA 3: EDA I — TARGET + UNIVARIANTE + CORRELACIONES

Fecha: 05/12/2026

# Plan del Bloque 1:
- EDA dirigido por hipótesis falsables (tabla previa de 27 variables con
  criterio de contraste fijado antes de mirar): univariante → ecos →
  bivariante de supervivientes contra target → confusoras puntuales.
- No split train/test propio (competición); TODO el análisis sobre
  train_ampliado (704.689 filas); test de Kaggle sellado (regla dura J1).
- Coherencia con J1-J2: 0 nulos, 0 duplicados, 0 solapamiento → el
  univariante se centra en distribuciones; no habrá fase de imputación.

# Transformaciones previas:

- Partiendo de train_ampliado (parquet procesado, target ya 0/1 según J2).
- Constantes como LISTAS de nombres de columnas (no posiciones):
  TARGET = ['attrition'], NUM_COLS (21), CAT_COLS (6).
- Recuento verificado: 21 + 6 = 27 características + target ✔
- uses_ai_tools_at_work: binarizada en J2 (True→1/False→0); DECISIÓN: se
  trata como numérica (Bernoulli 0/1) por comodidad del astype — para
  binarias el análisis numérico y el categórico convergen; cálculo reducido
  a métricas relevantes (p, varianza) y warnings en el resto. Diseño
  funcionando: solo esa fila lleva p/q/ratio, resto NaN.
- perceived_ai_job_risk: se mantiene float64; rango 9 y curtosis ≈ 0 →
  comportamiento de score continuo, decisión correcta.

# Estudio del target (analiza_target):

- Prevalencia: 17.9% (0.821 / 0.179). Ratio de desbalanceo: 4.59:1.
- Clasificación: moderado-alto (ref. churn 2.77:1 = moderado). Sin técnicas
  de remuestreo (postura mantenida: no artificializar datos); stratify=y
  cuando toque particionar/CV.
- Métrica del concurso: ROC AUC (J1) → class_weight='balanced' NO es
  decisión de diseño aquí (invariante AUC); queda como hiperparámetro a
  evaluar en fase de modelos.
- 0 nulos, 2 clases, int64 ✓ (función estrena dataset fuera de churn sin
  warnings).
- Prevalencia base para lifts: 0.179 → lift de un nivel = tasa_nivel / 0.179.

# Univariante numéricas (analizar_numericas):

- Distribuciones sanas. Outliers: máximo 3.28% (overtime_hours_per_week),
  mayoría ≤1% → sin indicios de suciedad; no se transforman ni recortan.
  Límites IQR negativos (ej. commute −34) = artefacto del IQR en
  distribuciones asimétricas, no datos reales; no se toca nada por eso.
- Asimetrías reales solo en overtime (1.31, curtosis 2.52),
  years_since_promotion (2.51/1.35) y monthly_income (0.83): naturales para
  su fenómeno (poca gente hace muchas horas; pocas promociones recientes);
  no requieren tramos de momento (el bivariante de overtime lo decidirá).
- age: media 37.12 vs mediana 37.0 → simétrica (corrige la impresión inicial
  de "diferencia significativa": 0.12 años no lo es, y con n=704k menos).
- job_level (rango 4), stock_option_level (rango 3), performance_rating
  (rango 3, CV 0.18): ordinales discretas confirmadas.
- Binaria uses_ai_tools_at_work: p=0.573, ratio 0.75 → desbalanceo LEVE
  (57/43), sin impacto en interpretabilidad de lifts.
- Corrección de metodología (lección de lectura): "diferencia media-mediana
  significativa" en age era un error de lectura; el dato decía lo contrario.
  Revisar SIEMPRE la magnitud antes de etiquetar de "significativa".

# Univariante categóricas (analizar_categoricas):

- job_role: 25 niveles, cuota mayoritaria 0.069 — SIN dominancia degenerada.
  Con n=704k, lifts por nivel estadísticamente sólidos; el riesgo real es
  MULTIPLICIDAD (alguno superará lift 1.5 por azar) → el criterio de la
  hipótesis exige ≥2 roles con lift ≥1.5. Mantener firme.
- Resto: cardinalidades 3-8, cuotas mayoritarias razonables, 0 niveles
  raros, 0 nulos → aptas para One-Hot/V sin colapsos.
- Ajuste de hipótesis ANTES de bivariante: gender tiene 4 niveles (Male/
  Female/Non-binary/...). La hipótesis original hablaba de "relación 3:1
  entre sexos" → reescrita como irrelevancia (V < 0.05 → confirmada;
  lift > 2 en algún nivel → refutada). Fijado antes de mirar.

# Correlaciones entre características (matriz completa de numéricas):

- Único eco con ρ > 0.8: years_at_company ↔ total_working_years (0.80).
  DECISIÓN: queda years_at_company (interpretable, hipótesis de forma sobre
  ella); CAE total_working_years. → 26 supervivientes.
- Ecos sospechados que NO lo eran: burnout↔engagement 0.55 (parientes, no
  gemelas: ambas al bivariante con criterios propios);
  performance_rating↔last_review_score 0.28; uses_ai_tools↔ai_job_risk 0.10.
- Bloques de collinearity MODERADA (sin acción en EDA; anotado para
  modelos): edad-nivel-salario-años (0.54-0.77); overtime↔wlb −0.63,
  overtime↔burnout +0.56, manager_support↔burnout −0.31, engagement↔wlb
  −0.59. Primera evidencia del mecanismo dual de overtime (J4 lo contrasta).
- Corrección de proceso: la primera matriz se generó con la fila/columna del
  target incluida (mirada no planificada de relaciones con target); rehecha
  solo con características. Sin contaminación de decisiones (criterios ya
  firmados), pero queda documentado como despiste.
- Categóricas: sin chequeo de eco entre ellas (V de Cramér par a par
  omitido por baja sospecha con niveles balanceados); van directas al
  bivariante.

# Estado del Bloque 1:

1. ✅ Target: prevalencia 17.9%, ratio 4.59:1 (moderado-alto).
2. ✅ Univariante: numéricas sanas, categóricas limpias; criterios intactos
   (solo reescrito el de gender).
3. ✅ Correlaciones/ecos: 1 eco eliminado, 26 supervivientes.
4. ⏭️ PENDIENTE J4: bivariante dirigido — relacion_numericas_target /
   relacion_categoricas_target sobre los 26, una hipótesis a la vez con su
   criterio firmado. Empezar por una estrella (burnout) para calibrar
   lectura de salidas con n=704k, luego resto de la tabla.
5. ⏭️ Chequeo de confusoras puntual (tras bivariante).

# Próxima jornada (J4):

- Bivariante dirigido completo → rellenar columna de resultado (número +
  veredicto ✓/✗/🤔) de la tabla de hipótesis.
- Confusoras si surge algún resultado raro.
- Cierre del Bloque 1: tabla final de hipótesis confirmadas/refutadas/
  matizadas como base para la decisión del tipo de modelo.

  Notebook de EDA.

PLAYGROUND S6E12 — JORNADA 4: EDA I — TARGET + UNIVARIANTE + CORRELACIONES

Fecha: 06/12/2026

## CORRECCIÓN J3 (aclaración de datasets — importante):

- TODO lo ejecutado en la "J3" (analiza_target, univariante numéricas y
  categóricas, matriz de correlaciones y decisión de eco) corrió sobre el
  DATASET ORIGINAL (5.000 filas), NO sobre train_ampliado. Evidencia:
  prevalencia 17.9% y ratio 4.59 = original (895/5000);
- Re-asignación de propósito: esas salidas quedan como VERIFICACIÓN DE
  COMPATIBILIDAD original↔sintético (ítem 5 de J1), más profunda de lo
  previsto:
  (a) burnout diff 0.81 / engagement 0.79 existen en las filas REALES →
      la señal no es artefacto del generador sintético;
  (b) quedan como referencia de sanidad para las homónimas del ampliado
      (si una cifra baila mucho entre ambos → mirar con lupa).
- ADVERTENCIA: la decisión de eco (years_at_company ↔ total_working_years,
  ρ 0.80) está tomada sobre el original → RE-VERIFICAR sobre train_ampliado
  antes de darla por firme.
- Los veredictos de hipótesis NO se firman con las cifras del original:
  se firman con las del ampliado.

# Estado del Bloque 1 (actualizado):

1. 🔄 Univariante de train_ampliado: PENDIENTE (rehacer: target, num, cat).
2. 🔄 Correlaciones/ecos sobre train_ampliado: PENDIENTE (validar el eco).
3. ⏭️ Bivariante dirigido de los supervivientes sobre train_ampliado,
   una hipótesis a la vez con criterio firmado.
4. ⏭️ Tras veredictos: decisiones derivadas (eliminación de variables,
   feature engineering) con la tabla completa.
5. ✅ Chequeo estructural de test: hecho en J1. Test SELLADO hasta la
   submission — no hay más análisis previsto sobre test.

PLAYGROUND S6E12 — JORNADA 4: EDA II — BIVARIANTE DIRIGIDO (VEREDICTOS)

Fecha: 06/12/2026

# Contexto y correcciones:

- Chequeo de compatibilidad del ORIGINAL (5.000 filas, ítem 5 de J1):
  univariante + bivariante de numéricas ejecutados sobre el original
  (inicialmente por despiste de carga, re-aprovechado con provecho como
  la comparativa de compatibilidad sintético-original):
    (a) burnout diff 0.81 y engagement 0.79 existen también en las filas
        REALES → la señal no es artefacto del generador sintético;
    (b) sirve de control de sanidad del bivariante del ampliado.
- CORRECCIÓN DE PROCESO (lección): un despiste de carga hizo correr el
  análisis sobre el dataset equivocado; lo cazó la cifra de prevalencia
  (17.9% = original vs 17.79% = ampliado). LECCIÓN: sanity check de
  arranque con shape + prevalencia junto a cada análisis (hecho: celda
  "carnet de identidad" del dataset con shape + prevalencia + columnas).
- Bug de librería detectado y corregido: relacion_categoricas_target
  llamaba a scipy association(method="corrected") — método inexistente.
  Sustituido por method="cramer" (V estándar; el sesgo que corrige
  Bergsma es despreciable con n=704k). Comentario del código sincronizado.
- Decisión de métrica para categóricas: V de Cramér + lift (tamaños del
  efecto); los p-valores del χ² están muertos como criterio con n=704k
  (demostración empírica: TODAS las categóricas salieron con p<0.001,
  incluidas las de V≈0.005 → sin valor informativo).

# Setup (sobre train_ampliado = train.parquet):

- Sanity checks: shape (704689, 28) ✓; prevalencia 0.1779 ✓.
- Cambios obligados: mapeo True/False y Yes/No → 1/0 sobre
  uses_ai_tools_at_work y attrition (NOTA: train.parquet persiste target
  y booleana en texto; binarización en carga — considerar re-persistir
  binarizado para jornadas futuras).
- Constantes como listas: TARGET_COL='attrition'; X_train creado por si
  acaso (no usado en Bloque 1); NUM_COLS (21→20 tras baja) + CAT_COLS (6);
  solapamiento set() ✓. BOOL_COLS vacía tras mapeo (la red de seguridad
  CAT_COLS += BOOL_COLS se mantiene).

# Re-do del Bloque 1 sobre train_ampliado (cierra el malentendido J3):

1. Target: prevalencia 17.79% (0.8221/0.1779), ratio 4.62 — confirma
   dataset correcto. Fiel al original (17.9/4.59): generación fiable.
2. Univariante numéricas (21) y categóricas (6): comparativa de
   compatibilidad CERRADA (ítem 5 de J1):
   - Formas clónicas (asimetrías, curtosis, outliers bajos, ordinales
     con mismos rangos, 0 nulos, mismos niveles).
   - DERIVA LEVE Y SISTEMÁTICA del sintético: plantilla más joven
     (age 35.45 vs 37.12), más junior (job_level 2.83 vs 2.93), menos
     sueldo (income 6800 vs 6991), más digitalizada (uses_ai_tools
     p=0.608 vs 0.573), algo más diversa (gender Male 0.53 vs 0.498).
     Sin impacto esperado en análisis ni modelos (test = sintético);
     justifica el ablation con/sin original de J1.
   - Niveles enanos nuevos del sintético (n suficiente para lift
     estable, NO se colapsan a priori; destino en preprocesamiento):
     gender Non-binary (3.315) + Prefer not to say (3.172) ≈ 0.9%;
     job_role Recruiter (4.626, 0.66% — el generador estiró la cola
     de roles).
3. Correlaciones/ecos ratificados sobre el ampliado: years_at_company ↔
   total_working_years ρ = 0.817 (original 0.80) → CAE
   total_working_years, 26 supervivientes DEFINITIVOS. Collinearity
   moderada-fuerte sin acción EDA (nota para VIF/modelos):
   age↔TWY 0.766 (muere con la clona), job_level↔income 0.761,
   job_level↔years_at_company 0.718, bloque sensible overtime↔wlb,
   overtime↔burnout, engagement↔wlb.
4. Bivariante dirigido — realizado sobre train_ampliado.

## Veredictos numéricas (cifras de train_ampliado, criterios firmados):

- burnout_score: r +0.377, diff 0.985 → ✓ CONFIRMADA (umbral 0.3 superado)
- engagement_score: r −0.378, diff 0.989 → ✓ CONFIRMADA
- manager_support_score: r −0.290, diff 0.758 → ✓ CONFIRMADA (umbral 0.25)
- work_life_balance_score: r −0.250, diff 0.653 → ✓ CONFIRMADA (umbral 0.2)
- training_hours: r +0.017 → ✓ irrelevancia confirmada
- uses_ai_tools_at_work: r −0.002 → ✓ irrelevancia confirmada
- overtime_hours_per_week: r +0.240, diff 0.628 → 🤔 gráfico obligatorio
  (criterio híbrido)
- years_at_company: r −0.042, diff 0.109 → 🤔 pendiente de TRAMOS (única
  vía; sin forma U: Pearson≈Spearman)
- salary_hike_pct: r −0.168, diff 0.441 → 🤔 matizada
- years_since_promotion: r +0.121, diff 0.318 → 🤔 matizada
- perceived_ai_job_risk: r +0.106, diff 0.276 → 🤔 zona gris ALTA —
  hipótesis de irrelevancia herida (0.05–0.15)
- commute_minutes: r +0.102, diff 0.266 → 🤔 zona gris — herida
- performance_rating: r −0.189, diff 0.494 → 🤔 según dirección firmada
  (pareja 18/19)
- last_review_score: r −0.089 → 🤔/✗ débil
- age: r −0.033, diff 0.087 → ✗ REFUTADA
- monthly_income: r −0.054, diff 0.141 → ✗ REFUTADA (la "clásica
  robusta" no se cumple)
- job_level: r −0.053, diff 0.138 → ✗ REFUTADA (signo contrario al
  firmado y débil)
- num_prior_companies: r +0.045 → ✗ REFUTADA
- business_travel_days_per_year: r +0.010 → ✗ REFUTADA
- stock_option_level: r −0.014, diff 0.038 → ⏳ pendiente (criterio
  categórico: V + lift nivel 0)

- LECTURA GLOBAL: la señal del dataset vive en BIENESTAR/QUEMA
  (burnout, engagement, wlb, manager_support) + overtime ±; la
  socioeconomía clásica (edad, sueldo, nivel, prior companies,
  viajes) queda barrida. Historia: pesa la EXPERIENCIA DIARIA, no el
  estatus.
- LECCIÓN DE LECTURA: la columna "diferencia de medias" CRUDA no es
  interpretable entre variables (314 de income vs 4.6 de commute);
  solo la ESTANDARIZADA (Cohen) es comparable — es el z-score
  aplicado a comparación entre grupos.

## Veredictos categóricas (V estándar + lift vs prevalencia 0.1779):

- work_mode: V 0.1136, lift máx 1.34 (Onsite, tasa 0.238) → 🤔 MATIZADA
  (V≥0.1 ✓; lift < 1.5; SIGNO CONTRARIO al intuitivo: abandonan más
  los PRESENCIALES)
- marital_status: V 0.0060, lift Divorced 1.04 → ✗ REFUTADA (el "hecho
  contrastado" muere; con él, su chequeo de confusión con edad queda
  sin objeto)
- job_role: V 0.0241, lift máx 1.08 (Account Executive) → ✗ REFUTADA
  (V<0.1 y 0 roles con lift≥1.5)
- gender: V 0.0058, lift Male 1.01 → ✓ irrelevancia confirmada (la
  reescritura de J3 salvó la fila)
- education_level: V 0.0046 → ✓ irrelevancia confirmada
- department: V 0.0185, lift Sales 1.04 → ✓ irrelevancia confirmada

- PENDIENTES CATEGÓRICAS: crosstab completo de work_mode (lifts de
  Remote y Hybrid — gradación esperable); stock_option_level como
  ordinal (V + lift nivel 0).

## Pendientes de gráfico (EDA visual dirigido — J5):

1. Tasa de abandono vs overtime_hours_per_week POR TRAMOS de horas
   (bar chart, prevalencia como referencia): ¿efecto umbral? El
   criterio híbrido lo exige.
2. Tasa por tramos de years_at_company (0–1, 1–2, 2–5, 5–10, 10+):
   ¿primer tramo con lift ≥2? Única vía de supervivencia de la
   hipótesis de forma.
3. (Opcional hoy) Curvas de tasa por deciles de score para
   burnout/engagement/manager_support: ¿lineal o zonas de no retorno?
   (alimenta futuro feature engineering).
- Regla: EDA visual dirigido SOLO donde la hipótesis promete una forma
  que los agregados no muestran. Sin catálogo de gráficos.

## Impacto en modelos (nota, no acción):

- Señal concentrada en bienestar/quema + presencialidad → la señal
  máxima |r|≈0.38 sugiere AUC moderado-alto alcanzable; anticipar que
  los ensembles digerirán la collinearity del bloque sensible mejor
  que una logística sin regularización.
- Candidatas a entrar "por sorpresa": perceived_ai_job_risk,
  commute_minutes (zona gris alta).
- Refutadas con evidencia sólida: NO eliminar todavía — la decisión
  de descarte se toma con la tabla COMPLETA (tras J5), no a medias.

# Próxima jornada (J5):

- EDA visual dirigido: overtime por tramos, years_at_company por
  tramos, crosstab work_mode, stock_option_level ordinal.
- Cierre de veredictos pendientes → TABLA FINAL del Bloque 1.
- (Tras tabla final) Decisiones derivadas: eliminación de variables,
  feature engineering, formalización del dataset de modelado.

PLAYGROUND S6E12 — JORNADA 5: EDA III — GRÁFICOS DIRIGIDOS + TRADUCCIÓN A LA MÉTRICA

Fecha: 07/12/2026

# Contexto:

- Dataset activo: train_ampliado (704.689, 28 col). Sanity check de
  arranque con shape + prevalencia (0.1779 ✓) — hábito desde J4.
- Objetivo: cerrar los pendientes de gráfico del bivariante (hipótesis
  con forma prometida) y traducir la señal al idioma de la métrica
  (ROC AUC) antes de decidir variables y modelos.
- 26 supervivientes del eco (total_working_years fuera desde J4-ratificado).

# Gráficos dirigidos (tabla de tramos primero, gráfico después):

## 1. overtime_hours_per_week por tramos → ✓ CONFIRMADA (no lineal)

- Tramos fijados por DISTRIBUCIÓN de la variable (percentiles: 10%=2.2,
  25%=3.5, 50%=5, 75%=8, 90%=10.9, 95%=12.9, 99%=17.4) ANTES de mirar
  tasas. Corte final: 0-3.5 / 3.5-5 / 5-8 / 8-11 / 11-17 / 17+.
  (Nota: distribución del ampliado mucho más plana que la del original —
  media 6.1 vs 2.42: otra manifestación de la deriva del sintético.)
- Tasas por tramo: 0.093 (lift 0.52) / 0.130 (0.73) / 0.174 (0.98) /
  0.262 (1.47) / 0.357 (2.01) / 0.583 (3.28; n=8.206).
- FORMA: monótona creciente y CONVEXA (no parábola/U): crecimiento suave
  hasta ~8h y despegue a partir de 8-11. Efecto de dosis con quiebre —
  los dos mecanismos predichos no se cancelan: gana "menos vida".
- VEREDICTO: 🤔→✓ confirmada, con forma no lineal documentada.
- LECCIÓN: mirar la distribución de la variable para fijar tramos
  (sin tocar el target) y luego las tasas — nunca al revés.

## 2. years_at_company por tramos → ✗ REFUTADA

- Tramos FIRmados en el criterio (0-1 / 1-2 / 2-5 / 5-10 / 10+) — no se
  reeligieron tras ver tasas (pesca).
- Tasas: 0-1 lift 1.02 (el criterio pedía ≥2: FALLA de plano); pico
  tardío 1.41 (2-5) y 1.23 (1-2); cola veterana 0.84 (10+).
- Forma: colina suave (inverted-U modesta, amplitud total 8 puntos de
  tasa, lifts 0.84-1.41) — lo CONTRARIO de la promesa (riesgo al inicio
  que decrece pronto).
- CONTRASTE con churn: allí tenure sí daba riesgo inicial decreciente;
  este generador no lo replicó. Lección: no trasladar hallazgos entre
  datasets sin verificar — las predicciones falsables hicieron su trabajo.

## 3. work_mode crosstab completo → 🤔 MATIZADA (dirección ✓, magnitud no)

- Tasas/lifts: Remote 0.128 (0.72) < Hybrid 0.171 (0.96) < Onsite 0.238
  (1.34). Gradación MONÓTONA perfecta, en la dirección predicha
  (mejores condiciones → menos abandono).
- Comparación directa: Onsite abandona 1.85x más que Remote.
- VEREDICTO: según criterio firmado (V≥0.1 ✓ y lift≥1.5 en nivel de
  riesgo ✗ — 1.34 < 1.5): 🤔 matizada. Señal real, dirección correcta,
  magnitud bajo umbral.

## 4. stock_option_level como ordinal → ✗ REFUTADA

- dtype int64 tratado como categórica (astype(str) temporal sobre copia —
  el dtype se adapta al tratamiento, flip-side de la decisión de J3 con
  la booleana). Nota librería: parámetro ordinales=[] para
  relacion_categoricas_target (backlog).
- V = 0.0155 (6x bajo el umbral). Lifts por nivel: 1.04 / 0.99 / 0.95 /
  0.96 — gradación irregular, sin pico de riesgo en nivel 0 (criterio
  pedía lift ≥1.5 allí; salió 1.038).
- Coherencia interna: r numérico era −0.014, V 0.0155 — con target
  binario y tabla 4x2, V y |r| emparentados. No había señal no lineal
  escondida.

# Traducción a la métrica: AUC univariante (descriptivo)

- Método: roc_auc_score por feature + Best-direction AUC = max(auc,
  1-auc); dirección seleccionada en train → DESCRITIVO, no estimación
  out-of-fold (advertencia del propio gráfico). Univariante puro: no
  aditivo, ignora redundancias e interacciones.
- TOP: engagement 0.778, burnout 0.778, manager_support 0.713, wlb
  0.681, overtime 0.655, performance_rating 0.624.
- Verificación de la referencia AUC ≈ 0.5 + 0.55·|r|: burnout predicho
  0.707 vs real 0.778... (nota: el |r| de engagement era mayor, el
  empate en 0.778 sugiere señal por debajo del lineal en enga/burnout;
  revisar en J6 si sobra tiempo). Overtime: predicho 0.632 vs real
  0.655 → EXCESO = firma matemática de la no-linealidad (documentada
  en tramos). Wlb/overtime intercambian posición respecto a sus |r|:
  overtime tiene forma extra que wlb no.
- COLA MUERTA confirmada en idioma AUC: age 0.512, monthly_income 0.511,
  business_travel 0.504 — pegadas al azar (coherente con refutación).
- Grises sostenidas: perceived_ai_job_risk ~0.578, commute ~0.573,
  salary_hike 0.623 — irrelevancia de ai_risk herida también en AUC.

# Tabla FINAL del Bloque 1 (27 hipótesis, 26 tras eco):

- ✓ CONFIRMADAS (5): 
  - burnout (r 0.377/diff 0.985/AUC 0.778),
  - engagement (−0.378/0.989/0.778), 
  - manager_support (−0.290/0.758/0.713),
  - work_life_balance (−0.250/0.653/0.681),
  - overtime (no lineal, tramos: lift 3.28 en 17+; AUC 0.655 > lineal esperado).

  - ✓ IRRELEVANCIAS CONFIRMADAS (5): 
  - training_hours, uses_ai_tools,
  - gender, 
  - education_level,
  - department.

- 🤔 MATIZADAS (6):
  - work_mode (V 0.114, gradación Remote<Hybrid<Onsite,
  lift máx 1.34 < 1.5; AUC implícito alto por gradación),
  - salary_hike (r −0.168), 
  - years_since_promotion (r +0.121), 
  - perceived_ai_job_risk (r +0.106, zona gris ALTA — irrelevancia herida),
  - commute (r +0.102),
  - performance_rating/last_review (según dirección firmada; AUC 0.624/
  0.565).

- ✗ REFUTADAS (9): 
  - age, monthly_income, job_level (signo contrario),
  - num_prior_companies, business_travel, marital_status (V 0.006 — el
  "hecho contrastado" muere),
  - job_role (0 roles lift≥1.5),
  - years_at_company (tramos: lift 1.02 en 0-1, pico tardío),
  - stock_option_level (V 0.0155, lifts 0.95-1.04).
- (Nota: performance_rating y last_review comparten hipótesis 18/19;
  contarlas como una sola decisión con dos variables.)

# HISTORIA FINAL DEL DATASET (narrativa del Bloque 1):

"El abandono, según este dataset, es fenómeno de EXPERIENCIA DIARIA (quema, soporte del
manager, conciliación, presencialidad, horas extra), no de estatus
socioeconómico (edad, sueldo, nivel, estado civil, educación,
departamento, rol)."

# Features candidatas (NOTAS para J6 — no decisiones aún):

1. overtime>=8 como binaria (o tramos): captura el quiebre que la
   recta subestima.
2. work_mode: 3 niveles con gradación ordinal de riesgo → One-Hot o
   codificación ordinal 0/1/2.
3. Quinteto bienestar (burnout, engagement, manager_support, wlb,
   overtime): núcleo de señal; collinearity moderada entre ellos
   (anotada J4) → ensembles la digieren; logística pediría regularización.
4. Grises a decidir con el modelo delante: perceived_ai_job_risk,
   commute, salary_hike, years_since_promotion, performance_rating.
5. Niveles enanos (gender x2, Recruiter): candidatos a colapso "Other"
   en One-Hot por columnas casi vacías (decisión de preprocesamiento).
6. Pendiente: MI (Mutual Information) como tercer punto de vista
   (no lineal, nométrico) sobre supervivientes antes de cerrar selección.

# Próxima jornada (J6):

- (Opcional) MI de supervivientes → consolidar ranking de variables.
- Decisiones derivadas: eliminación de refutadas, feature engineering
  (overtime binaria/tramos, work_mode), dataset de modelado formal.
- Discusión de candidatos a modelo dada la señal del EDA (AUC 0.5+
  0.55r sugiere techo razonable 0.75-0.80 combinado; lo dirá el CV).
- LOG de cierre del Bloque 1.

PLAYGROUND S6E12 — JORNADA 6: MUTUAL INFORMATION + DECISIONES DE DISEÑO
(NOTA — fecha real de esta jornada: 07/12/2026, tarde; continúa la J5)

# Contexto:

- Dataset activo: train_ampliado (704.689, 28 col). Bloque 1 (EDA)
  CERRADO: 27 hipótesis firmadas y contrastadas por 4 métodos.
- Objetivo: tercer punto de vista (MI) sobre supervivientes y fijar
  las decisiones de diseño del Bloque 2 (modelado).

# Mutual Information (mutual_info_classif) — tercer punto de vista

- Setup: X_mi = NUM_COLS + CAT_COLS (26), categóricas codificadas con
  astype('category').cat.codes (nominal, sin orden — correcto para MI);
  y_mi = target binarizado; discrete_features por MÁSCARA booleana
  (X_mi.columns.isin(DISCRETAS)); random_state=42.
- ERRORES DEL CAMINO (aprendizajes, todos reales):
  1. train[TARGET] revienta si TARGET ya ES la Serie → KeyError con
     Index([0,1,0,1,...]) como claves de columnas. Solución: y_mi = TARGET
     directamente (sanity: media 0.1779).
  2. discrete_features con NOMBRES de columna no soportado por nuestra
     versión de sklearn (ValueError: dtype numeric incompatible con
     strings) → máscara booleana.
  3. PRIMERA EJECUCIÓN INVÁLIDA (kernel desalineado): gender MI 0.028,
     job_role 0.082, department 0.077 — inflados x100-1000 sobre lo que
     sus V de Cramér implican (~0.00002, ~0.0004...). Detectado ANTES de
     interpretar contrastando con la evidencia previa. Kernel reiniciado
     → alineación reparada.
  4. SEGUNDA EJECUCIÓN PARCIALMENTE INVÁLIDA: uses_ai_tools 0.096,
     performance_rating 0.067, work_mode ~0.098 hinchados. Causa:
     variables de pocos valores únicos tratadas como CONTINUAS → el
     estimador k-NN de MI no tolera ties y fabrica señal. Arreglo:
     máscara DISCRETAS ampliada (regla: ≤ ~15 valores únicos → discreta).
- LECCIONES DE MÉTODO (para siempre):
  1. Un método nuevo se VALIDA contra un caso conocido antes de
     interpretarse (gender debía dar ~0; cuando daba 0.028, paramos).
  2. Variables de pocos valores únicos (binarias incluidas) SIEMPRE
     como discretas en MI.
  3. Un ranking "demasiado bonito" (categóricas infladas) es síntoma
     de bug, no hallazgo.
- RANKING FINAL VÁLIDO (bits, coherente con r/diff, AUC y V):
  engagement ~0.076, burnout ~0.076 (= teórico gaussiano de r 0.377:
  0.077 — clavado), manager_support, wlb, overtime, después franja gris
  (performance, salary_hike, years_since_promotion, last_review,
  commute, ai_risk, work_mode ~0.01), y cola de refutadas+irrelevantes
  pegadas a 0 (age, income, years_at_company, stock, job_role, gender,
  department, marital, education, uses_ai_tools ~0).
- RESULTADO CLAVE: MI no cambió NINGÚN veredicto — los confirmó todos.
  No hay señales no monótonas ocultas (ninguna MI alta con AUC ~0.5):
  no hay más "overtimes" escondidas. La tabla del EDA pasa a ser
  propiedad del dataset, no del analista.
- Nota higiene: total_working_years seguía en NUM_COLS (eco ratificado
  J4) — el MI lo delató otra vez al fondo del ranking. Limpiar constante.

# DECISIONES DE DISEÑO — Bloque 2 (modelado)

## 1. Eliminación de variables: POSPUESTA con criterio

- Ahora SOLO se elimina total_working_years (eco, decisión estructural
  ya ratificada). employee_id ya fuera desde J1.
- Las refutadas ENTRAN al dataset de modelado: sus veredictos dicen
  "señal ≈ 0 individual", no "inútil en combinación"; podarlas antes
  del primer modelo SESGARÍA el experimento SHAP (le impediría mostrar
  lo que el EDA no vio). La poda fina se hará tras el primer ciclo de
  modelos, con SHAP + AUC delante, documentada como "descarte
  confirmado por modelo".
- En logística regularizada, L1/L2 las apaga solas; en ensembles el
  coste es casi nulo.

## 2. SHAP como auditoría del EDA (plan)

- SHAP de cada candidato sobre TRAIN/folds (NUNCA sobre test — la regla
  anti-trampa: el examinador no filtra).
- Comparación entre modelos: ¿las mismas variables importantes? ¿coincide
  con el EDA? Coincidencia = validación; divergencia = pista de FE o
  interacción. Predicción falsable: el ensemble/árbol debe activar el
  quiebre de overtime (~8h) y la logística no.
- Con 704k filas: SHAP sobre muestra (2-5k) — sin pérdida de validez
  interpretativa.

## 3. Candidatos al concurso (lista propia, sin mirar notebooks ajenos
   — decisión metodológica: intentar primero, comparar después)

  1. Regresión logística (regularizada: L2 base, L1 para apagar
     refutadas) — línea base interpretable obligatoria.
  2. SVM LINEAL (LinearSVC / SGD hinge) — SVC con kernel RBF INVIABLE
     con 704k filas (escala cuadrática). Competirá con la logística,
     no con los árboles.
  3. Árbol de decisión — candidato diagnóstico más que serio: sus
     cortes deberían caer en ~8h de overtime (predicción falsable).
  4. Ensemble (familia a decidir: RF vs boosting — debate pendiente).

- Protocolo de concurso justo (heredado de churn): Pipeline +
  ColumnTransformer para todos (One-Hot categóricas; escalado solo
  lineales), mismo CV estratificado, mismas métricas, desempate F1 >
  recall > precision > PR-AUC. class_weight='balanced' como
  hiperparámetro de partida (nota: AUC-invariante; importa para F1).

## 4. PREDICCIONES FALSABLES DEL CONCURSO (guardar y contrastar):

  ensemble 0.78-0.81 | logística 0.75-0.78 | árbol 0.74-0.77 (overfit
  en CV) | LinearSVC ≈ logística.

# Estado del Bloque 1: CERRADO.
# Estado del Bloque 2: diseño fijado, notebook de modelado pendiente.

# Próxima jornada (J7):

- Debate RF vs boosting (o decidir el ensemble que entra).
- Notebook de modelos: pipeline común, concurso CV, SHAP por candidato,
  contraste con predicciones falsables.
- Pendientes anotados del bloque: ablation con/sin datos originales,
  colapso de niveles enanos (gender x2, Recruiter), overtime>=8 como
  FE candidate, poda de refutadas tras primer ciclo.

PLAYGROUND S6E12 — JORNADA 7: BLOQUE 2 (I) — BASELINES INGENUOS

Fecha: 09/12/2026

# Contexto:

- Dataset activo: train_ampliado SIN total_working_years
  (704.689, 27 col = 26 features + attrition). Drop ejecutado y
  verificado en shape; Bloque 1 (EDA) cerrado con 4 métodos
  coherentes (r/diff, V+lift, AUC univariante, MI).
- Objetivo de la jornada: abrir el notebook de modelado con los
  baselines ingenuos y certificar la función de métricas antes de
  que reciba modelos reales.

# 1. Sin split train/test interno — decisión ratificada

- El test lo da Kaggle (sellado, un solo uso al final). El papel de
  "datos no vistos" lo juega la validación cruzada (fold = mini-split
  efímero). Split fijo 80/20 quemaría 140k filas sin necesidad.
- Los ingenuos se calculan sobre train completo (no aprenden nada:
  no hay sobreajuste posible) y entrarán también al CV vía
  DummyClassifier cuando monte la pipeline, para comparación
  manzana-con-manzana.

# 2. Clasificadores ingenuos (sección 2 del notebook)

- pred_neg  = np.zeros(...)         → nunca predice abandono
- pred_pos  = np.ones(...)          → siempre predice abandono
- azar_puro = (rng.random(...) < 0.5).astype(int)   → moneda 50/50
- pred_strat = (rng.random(...) < p).astype(int), p = 0.1779
  → moneda calibrada con la prevalencia
- rng = np.random.default_rng(42) (semilla fija, reproducible).
- Nota técnica: bucle for+append reemplazado por versión vectorizada
  (idéntico algoritmo, ~100x más rápido en 704k filas).
- Sanity check estratificado: pred_strat.mean() = 0.1774 ≈ p (0.1779).

# 3. Métricas de los ingenuos (calcula_metricas certificada)

| modelo    | F1     | Recall | Precision | PR-AUC | Accuracy | ROC-AUC |
|-----------|--------|--------|-----------|--------|----------|---------|
| neg       | 0.0    | 0.0    | 0.0 (0/0) | 0.1779 | 0.8221   | 0.5     |
| pos       | 0.3020 | 1.0    | 0.1779    | 0.1779 | 0.1779   | 0.5     |
| azar_puro | 0.2620 | 0.4951 | 0.1777    | 0.1777 | 0.7074   | 0.4995  |
| strat     | 0.1768 | 0.1764 | 0.1770    | 0.1777 | 0.7074   | 0.4994  |

- VERIFICACIONES TEÓRICAS CLAVADAS (firma de que calcula_metricas
  funciona): accuracy del neg = 1 − p = 0.8221; F1 del pos =
  2p/(1+p) = 0.302; Precision del azar = p (la moneda no sabe nada:
  cuando dice "abandona" acierta solo la prevalencia); TODAS las
  métricas del estrat colapsan a p (ingenuo perfectamente calibrado
  con cero información); PR-AUC = prevalencia en los cuatro
  (predicciones sin información → AP = tasa positiva).

- Estrat vs azar_puro: el estrat NO es "mejor" ingenuo en F1
  (0.177 < 0.262) — cada ingenuo optimiza su tontería particular;
  el estrat solo es más honesto calibrando base rates.

# 4. Línea del piso (para el LOG y el concurso)

- ROC-AUC mínimo: 0.5 (agua).
- PR-AUC mínimo: 0.178 (prevalencia).
- F1-piso: 0.18–0.30 según ingenuo.
- Accuracy NO cualifica como métrica de decisión: el modelo del
  no-hacer-nada tiene el mejor accuracy de la mesa (0.8221) — trampa
  clásica del desbalance, misma lección de churn.

# Estado: sección 2 del notebook cerrada. Siguiente: pipeline común.

# Próxima jornada (J8):

- Pipeline común (ColumnTransformer):
- One-Hot de las 6 categóricas,
- Escalado solo para modelos lineales, 
- total_working_years: eliminado de train (EDA, persistido). En test no requiere acción: el ColumnTransformer selecciona por nombre y la ignora.

- ### Primer candidato: REGRESIÓN LOGÍSTICA 
(requiere más trabajo de pipelines que los árboles → se hace con calma).
- Después: LinearSVC, árbol (predicción falsable: cortes en ~8h de
  overtime), ensemble (debate RF vs boosting pendiente).
- Contraste de predicciones falsables del concurso: 
  - ensemble 0.78-0.81,
  - logística 0.75-0.78, 
  - árbol 0.74-0.77, 
  - LinearSVC ≈ logística.
- SHAP por candidato sobre train/folds (nunca test) como auditoría
  del EDA.

PLAYGROUND S6E12 — JORNADA 8: BLOQUE 2 (II) — PIPELINE + REGRESIÓN LOGÍSTICA

Fecha: 10/12/2026

# Contexto:

- Dataset activo: train_ampliado sin total_working_years
  (704.689, 27 col). Notebook de modelado iniciado con índice
  ES/EN (secciones: 1 carga, 2 ingenuos, 3 logística).

# 1. Baselines ingenuos (sección 2, cerrada J7)

- Cuatro ingenuos vectorizados (neg, pos, azar_puro, strat) con
  rng(42). Todas las verificaciones teóricas clavadas (accuracy del
  neg = 1-p = 0.8221, F1 del pos = 2p/(1+p), PR-AUC = p en los cuatro,
  ROC-AUC = 0.5 en los aleatorios). calcula_metricas CERTIFICADA.
- Piso: ROC-AUC 0.5 / PR-AUC 0.178 / F1 ≤ 0.30. Accuracy descalificada
  como juez (el neg tiene el mejor accuracy de la mesa: 0.8221).

# 2. Pipeline del preprocesamiento (sección 3)

- Decisiones de diseño:
  - NUM_COLS/CAT_COLS por select_dtypes + drop('attrition') — el
    target binarizado es int64 y se colaría en select_dtypes("number")
    si no se excluye explícitamente (bug cazado antes de ejecutar).
    Assert "carnet de identidad" tras la definición.
  - ColumnTransformer con 2 ramas: StandardScaler(NUM_COLS) +
    OneHotEncoder(handle_unknown='ignore')(CAT_COLS). Las categóricas
    entran como STRINGS (no cat.codes): el encoder aprende los niveles
    de train y gestiona desconocidos con ignore (cat.codes sería
    frágil: códigos dependientes de los niveles presentes en cada fold).
  - Sin drop de total_working_years en la Pipeline: ya eliminado del
    parquet de train (J6); en test la selección POR NOMBRE del
    ColumnTransformer simplemente lo ignora. Nota LOG J6 refinada.
- Bugs del camino: dtypes es propiedad (sin paréntesis); el Pipeline
  se construye con LISTA de pares [ (nom, obj), ... ]; la tupla de
  rama del ColumnTransformer es SIEMPRE (nombre, transformador,
  columnas) — un string 'scaler' suelto dentro rompe todo
  ("All estimators should implement fit...").
- LogisticRegression(class_weight='balanced', max_iter=2000,
  random_state=42) sobre la pipeline.

# 3. Resultados de la logística (candidato 1 del concurso)

- CV (StratifiedKFold 5, shuffle, rs42, scoring roc_auc, n_jobs=-1):
  [0.8303, 0.8306, 0.8300, 0.8309, 0.8313] → 0.8306 ± 0.0005.
  std minúscula: folds casi idénticos, dataset homogéneo, comparación
  limpia entre candidatos.
- Predicciones out-of-fold (cross_val_predict, predict_proba):
  - ROC-AUC oof: 0.83064 — idéntico a 4 decimales a la media del CV
    (doble verificación del protocolo).
  - PR-AUC continuo: 0.530 (vs 0.341 con corte duro en 0.5).
  - Perfil @0.5: Recall 0.757 / Precisión 0.394 / F1 0.518 /
    Accuracy 0.749 (menor que el 0.8221 del ingenuo negativo: lección
    accuracy en pantalla de nuevo).
  - Umbral óptimo de F1: 0.603 → F1-opt 0.533 (Recall@opt 0.643,
    Precisión@opt 0.456).
- Nota calibración: class_weight='balanced' INFLA las probas hacia
  arriba (por eso @0.5 el recall es altísimo y el umbral F1-opt sube
  a 0.603 en vez de bajar). El umbral óptimo es propiedad del par
  (modelo, calibración), no universal — clave para la fase de decisión
  de umbral.
- CONTRASTE con predicciones falsables de la mesa: logística 0.75-0.78
  → REAL 0.8306. FALLÓ por abajo: la señal es más lineal y separable
  de lo estimado. La vara del ensemble sube a 0.83+.

# 4. SHAP (auditoría del EDA, sobre train — nunca test)

- Metodología: fit del pipeline completo en train; SHAP sobre muestra
  de 3.000 filas transformada por el preprocesador (X_trans); 
  LinearExplainer con background subsampleado a 100 (advertencia
  benigna). Feature names recuperados con get_feature_names_out()
  + split('__') para limpiar prefijos (trampa: asignar
  feature_names dos veces sobre el mismo Explanation → KeyError del
  slicer interno; regenerar o pasar nombres al plot).
- Beeswarm (primer contraste SHAP ↔ EDA):
  - Confirmaciones: burnout #1 (alto → riesgo, cola hasta +2.5),
    engagement #2 (espejo protector), manager_support #3, 
    work_mode_Remote en top-10 (nivel protector de la gradación),
    masa de 58 features restantes pegada al 0 (refutadas haciendo
    nada: el EDA dibujado por el modelo).
  - DOS HALLAZGOS:
    1. REPARTO DE CRÉDITO por colinealidad: las grises (ai_risk #4,
       years_since_promotion #5, salary_hike #6) trepan por encima
       del quinteto parcial porque su señal es PROPIA (independientes,
       no compartible); los bienestar se reparten la señal común
       (corr 0.56-0.76). wlb ni aparece en top-10: su crédito lo
       absorbieron los correlacionados. El ranking SHAP de un modelo
       lineal con features correlacionadas NO es importancia absoluta:
       es contribución marginal única dentro de ese modelo. Para juzgar
       variables sigue mandando la triangulación EDA.
    2. Overtime #7 con beeswarm comprimido (cola derecha corta para
       ser r 0.24): huella de la no-linealidad que la RECTA no captura
       (misma pendiente para 3h y 20h). Predicción falsable del LOG en
       pantalla: el árbol/ensemble DEBE subir a overtime y darle cola
       si el quiebre de 8h es real.
- Escala de lectura: SHAP en log-odds (+0.7 ≈ odds x2).

# Estado: candidato 1 (logística) cerrado. Tabla del concurso:

  | candidato | ROC-AUC (CV) | PR-AUC | F1-opt |
  |-----------|--------------|--------|--------|
  | piso      | 0.5          | 0.178  | ~0.30  |
  | logística | 0.8306±0.0005| 0.530  | 0.533  |

# Próxima jornada (J9):

- LinearSVC (misma pipeline, cambia el clasificador; probas vía
  decision_function — no tiene predict_proba nativo). Predicción
  falsable: ≈ logística (~0.83).
- Después: árbol (falsable: cortes en ~8h overtime) y ensemble
  (debate RF vs boosting pendiente).
- SHAP del ensemble vs SHAP de la logística: contraste de reparto de
  crédito y del qui

  PLAYGROUND S6E12 — JORNADA 9: BLOQUE 2 (III) — LINEARSVC + ÁRBOL + DEBATE ENSEMBLE

Fecha: 11/12/2026

# Contexto:

- Dataset activo: train_ampliado sin total_working_years
  (704.689, 27 col). Continúa el concurso de modelos: 4 candidatos
  previstos (logística cerrada J8, LinearSVC, árbol, ensemble).
- Predicciones falsables de la mesa (J6): ensemble 0.78-0.81,
  logística 0.75-0.78 (ya falló por abajo: real 0.8306),
  árbol 0.74-0.77 (overfit en CV), LinearSVC ≈ logística.

# 1. LinearSVC (candidato 2 del concurso)

- Misma pipeline que la logística (reuso de 'preprocesamiento' y cv
  — concurso justo), cambiando el clasificador:
  LinearSVC(random_state=42, class_weight='balanced').
- CV (mismo protocolo): 0.8306 ± 0.0005 — clavado a la logística
  (diferencias por fold en el 4º-5º decimal, máximo 0.0003).
- Predicciones oof vía decision_function (no tiene predict_proba):
  - method='decision_function' en cross_val_predict; ROC-AUC y
    PR-AUC continuos van directos sobre las scores crudas (solo
    necesitan ranking); las métricas con umbral sobre la
    binarización (score > 0 = frontera del hiperplano, el análogo
    del 0.5 en probas).
- LECCIÓN DE MÉTODO (bug cazado): pasar a calcula_metricas las
  ETIQUETAS binarizadas fabricaba un "ROC-AUC" falso (0.752 = en
  realidad accuracy balanceado del corte duro) y un PR-AUC de corte
  duro (0.341). Las continuas se calculan sobre scores crudas; las
  con umbral, sobre binarizadas. Corregido: dict comparativo
  estructuralmente idéntico al de la logística.
- Mesa final comparativa (manzana-con-manzana):
  - ROC-AUC: 0.83064 vs 0.83062 (Δ 0.00002).
  - PR-AUC: 0.53011 vs 0.53012 (Δ 0.00001).
  - F1-opt: 0.5334 vs 0.5333 (Δ 0.0001; umbral óptimo 0.178 en
    escala de decision_function — unidades distintas, no comparar
    con el 0.603 de probas).
  - Recall@opt/Precisión@opt: 0.643/0.456 vs 0.629/0.463 —
    reordenación mínima cerca del corte.
  - Perfil @0.5/@0: Recall 0.757/0.758, Precisión 0.394/0.393,
    F1 0.518/0.518 — clavados.
- VEREDICTO: empate técnico certificado. Falsable "LinearSVC ≈
  logística" EXACTA. Descartado por practicidad: la logística se
  queda (predict_proba nativo, SHAP LinearExplainer ya montado de
  J8); el SVM no aporta nada extra y añade fricción.
- Lectura del empate: dos hiperplanos casi paralelos → rankings
  casi idénticos en AUC. Primera confirmación de que la superficie
  de decisión del dataset ES casi una recta.

# 2. Árbol de decisión (candidato 3) — DESCARTADO

- Cambios de preprocesamiento (racional):
  - Sin StandardScaler: los árboles parten por umbrales comparando
    cada variable consigo misma; la escala es irrelevante.
  - Sin One-Hot: OrdinalEncoder(handle_unknown='use_encoded_value',
    unknown_value=-1) sobre CAT_COLS + passthrough de numéricas.
    Un árbol puede partir directamente sobre códigos; One-Hot
    fragmentaría job_role (25 niveles) en 25 binarias.
  - Nota de justicia: el protocolo común es el mismo cv/mismas
    métricas/mismos datos, no el mismo preprocesamiento — cada
    modelo recibe el que le corresponde por naturaleza.
- DecisionTreeClassifier(random_state=42, class_weight='balanced')
  (defaults = profundidad ilimitada). class_weight añadido para que
  el F1 sea comparable y el desempate del concurso quede blindado.
- CV: [0.6104, 0.6087, 0.6096, 0.6067, 0.6133] → 0.6098 ± 0.0022.
- DECISIÓN: descartado del concurso. Ni tuning razonable rescata
  0.22 de AUC. Falsable (0.74-0.77) FALLÓ por abajo — más overfit
  del previsto.
- HALLAZGO informativo del fracaso: un árbol con libertad total no
  encuentra estructura no lineal aprovechable — encuentra ruido
  (hojas casi puras memorizan particularidades del fold con n=704k).
  La señal del dataset es LINEAL-ADITIVA y limpia; el quiebre de
  overtime (~8h, lift 3.28 en 17+) es real pero fino: no compensa
  el coste de varianza de un árbol libre. Coherencia: explica el
  empate SVM ≈ logística al 4º decimal.
- Puerta entreabierta (pendiente de decidir): árbol de profundidad
  3-4 como DIAGNÓSTICO fuera de concurso (2 minutos): dónde caen
  sus primeros cortes como auditoría visual del EDA.

# 3. Debate RF vs boosting + decisión de diseño

- Filosofía de los dos ensembles:
  - Random Forest: bagging paralelo (bootstrap de filas +
    subconjunto aleatorio de features), corrige VARIANZA por
    promedio; robusto, poco tuning.
  - Boosting: cadena secuencial donde cada árbol corrige los
    residuos del anterior; reduce SESGO; extrae señal fina pero
    más delicado de tunear y overfit-friendly.
- Encaje con ESTE dataset (señal lineal-aditiva limpia): RF
  probable 0.80-0.82 (árboles profundos sufren lo mismo que el
  árbol libre); boosting el único con recorrido para rascar
  interacciones finas (quiebre de overtime, eco
  bienestar↔overtime). En Kaggle tabular el boosting es el rey
  histórico.
- DECISIÓN: entran LOS DOS al concurso (RF + boosting), no solo
  uno:
  1. Coste bajo: un cross_val_score más con el protocolo montado.
  2. Elimina el sesgo de selección (sin contrafactual pendiente).
  3. Son complementarios: si ambos empatan con la logística →
     techo lineal confirmado por tres vías; si boosting destaca →
     pista de no-linealidad residual.
- Implementación: RF de sklearn (defaults + random_state=42); boosting con
  LightGBM/XGBoost (mucho más rápidos que GradientBoostingClassifier
  de sklearn con 704k filas) → INSTALAR uv add lightgbm xgboost
  (pendiente anotado desde J1).
- Nueva predicción falsable: boosting ≥ logística (0.83-0.85);
  RF ≈ 0.80-0.82 por debajo.

# Estado. Tabla del concurso:

| candidato | ROC-AUC (CV)     | veredicto |
|-----------|------------------|-----------|
| piso      | 0.5              | - |
| árbol     | 0.6098 ± 0.0022  | ❌ descartado |
| logística | 0.8306 ± 0.0005  | líder |
| LinearSVC | 0.8306 ± 0.0005  | empate, descartado por practicidad |

# Próxima jornada (J10):

- RF y boosting al concurso: misma cv, mismas métricas; boosting
  con defaults sensatos.
- Cierre del concurso: mesa final de 6 candidatos y veredicto.
- SHAP del ganador vs SHAP de la logística: contraste de reparto
  de crédito y del quiebre de overtime (falsable pendiente de J8:
  el ensemble DEBE subir a overtime y darle cola si el quiebre de
  ~8h es real).
- Pendientes anotados del bloque: ablation con/sin datos originales,
  colapso de niveles enanos (gender x2, Recruiter), overtime>=8 como
  FE candidate, poda de refutadas tras primer ciclo, árbol diagnóstico
  opcional (profundidad 3-4, fuera de concurso).

  PLAYGROUND S6E12 — JORNADA 10: BLOQUE 2 (IV) — RF + LIGHTGBM + CIERRE DEL CONCURSO

Fecha: 12/12/2026

# Contexto:

- Dataset activo: train_ampliado sin total_working_years
  (704.689, 27 col). Día 2 del cierre del concurso: entran los
  dos ensembles decididos en J9 (RF + boosting) y se dicta
  veredicto final con mesa de 6 candidatos.
- Predicciones falsables de la mesa: RF ≈ 0.80-0.82 por debajo
  de la logística; boosting ≥ logística (0.83-0.85).
- Instalación previa: uv add lightgbm xgboost (pendiente desde J1).

# 1. RandomForest (candidato 4 del concurso)

- Reuso del preprocesamiento del árbol (OrdinalEncoder +
  passthrough, sin escalar) y del mismo cv — protocolo común:
  cv/métricas/datos iguales, cada modelo con su preprocesamiento
  natural.
- RandomForestClassifier(random_state=42, class_weight='balanced',
  n_jobs=-1).
- CV: [0.8254, 0.8253, 0.8247, 0.8253, 0.8256] → 0.8252 ± 0.0003.
- Falsable ACERTADA (0.80-0.82 predichos, 0.8252 real). Gap de
  -0.005 sobre la logística: con 704k filas es abismo, no ruido
  (ni un solo fold roza a la logística).
- Matiz de método: la std menor del RF (0.0003 < 0.0005) NO es
  virtud — mide variabilidad entre folds, no calidad. Estabilidad
  ≠ superioridad.
- Lectura: bagging reduce varianza pero no inventa señal nueva;
  sobre señal lineal-aditiva limpia converge por debajo de la
  recta. Descartado.

# 2. LightGBM (candidato 5) — CAMPEÓN DEL CONCURSO

- Mismo preprocesamiento del árbol + mismo cv.
- Errores del camino:
  - SyntaxError "positional argument follows keyword argument":
    scale_pos_weight sin '=' tras argumentos con nombre.
  - Corrección de concepto: calcular el peso del propio train:
    neg, pos = (train['attrition']==0).sum(),
    (train['attrition']==1).sum() → scale_pos_weight = neg/pos
    ≈ 5.62 (equivalente exacto de class_weight='balanced',
    regla del concurso cumplida).
- LGBMClassifier(random_state=42, scale_pos_weight=neg/pos,
  n_jobs=-1), defaults sensatos (100 árboles, lr 0.1).
- CV: [0.8341, 0.8340, 0.8339, 0.8348, 0.8349] → 0.8344 ± 0.0004.
- Falsable ACERTADA (0.83-0.85). Gap de +0.0038 sobre la
  logística; el PEOR fold del LGBM (0.8339) pisa al MEJOR de la
  logística (0.8313) — superioridad modesta pero sólida.
- Métricas oof vía predict_proba (dict estructuralmente idéntico
  al de la logística). Verificación de sanidad: ROC-AUC oof
  0.83435 ≈ media CV 0.8344 (cuarta verificación del protocolo).

# 3. Mesa final del concurso (6 candidatos):

| candidato | ROC-AUC (CV)     | veredicto |
|-----------|------------------|-----------|
| piso      | 0.5              | agua |
| árbol     | 0.6098 ± 0.0022  | ❌ descartado |
| RF        | 0.8252 ± 0.0003  | ❌ descartado |
| LinearSVC | 0.8306 ± 0.0005  | empate, descartado por practicidad |
| logística | 0.8306 ± 0.0005  | subcampeona |
| LightGBM  | 0.8344 ± 0.0004  | CAMPEÓN |

# 4. Comparativa final logística vs LightGBM (oof):

| métrica         | logística | LightGBM | Δ       |
|-----------------|-----------|----------|---------|
| ROC-AUC         | 0.8306    | 0.8344   | +0.0038 |
| PR-AUC          | 0.5301    | 0.5380   | +0.0079 |
| F1-opt          | 0.5334    | 0.5382   | +0.0048 |
| Recall@opt      | 0.6431    | 0.6465   | +0.003  |
| Precisión@opt   | 0.4556    | 0.4610   | +0.005 |
| Umbral F1-opt   | 0.603     | 0.625    | — |

- VEREDICTO: LightGBM gana en TODAS las métricas, incluido el
  1er criterio de desempate (F1-opt 0.5382 vs 0.5334) — victoria
  en primera vuelta, sin llegar a 2º/3º criterio. Concurso justo
  y defendible: class_weight/scale_pos_weight en todos, mismo cv.

# 5. SHAP del LightGBM (TreeExplainer) vs logística

- Errores del camino (lecciones de método):
  - NotFittedError: modelo_lgbm[-1] de la pipeline VIRGEN no
    sirve — cada cross_val_score entrena clones internos y los
    tira. Hay que hacer modelo_lgbm.fit(train...) ANTES de
    construir el explainer.
  - TypeError: TreeExplainer.__call__() no acepta feature_names
    en esta versión de shap. VÍA PORTÁTIL: envolver la matriz
    preprocesada en un DataFrame con columns=get_feature_names_out()
    — SHAP hereda los nombres de las columnas (mismo principio
    que get_dummies() para pd.corr() en el EDA).
  - Receta final: fit → nombres de [:-1].get_feature_names_out()
    → X_prep = DataFrame([:-1].transform(...), columns=nombres)
    → TreeExplainer([-1]) → explainer(X_prep) → beeswarm.
  - Pendiente del typo cazado en captura: modelob_lgbm →
    modelo_lgbm (siguiente error tras el NotFitted).
- Beeswarm LGBM (top-8): burnout_score 👑 (rey absoluto, rojo
  alto → derecha hasta +1.7), engagement_score (protector, rojo
  → izquierda), manager_support_score (protector, moderado),
  salary_hike_pct (anomalía a investigar: subida salarial alta
  empuja levemente a abandono — posible artefacto del
  OrdinalEncoder o señal rara real; guardar, no interpretar en
  firme), years_since_promotion y perceived_ai_job_risk (suave
  hacia abandono), overtime_hours_per_week (séptimo),
  work_life_balance_score.
- Comparativa de reparto de crédito logística vs LGBM: jerarquía
  CASI CLÓNICA (mismos 5 pesos pesados arriba, overtime discreto
  en ambos). El +0.004 de AUC del LGBM NO viene de revalorar
  overtime: viene de pintar con más detalle la misma jerarquía.
  Refuerza el EDA: la jerarquía del MI se sostiene a través de
  tres familias de modelos.

# 6. EL HALLAZGO DE LA JORNADA: la rodilla de overtime a ~18h

- Scatter SHAP de overtime_hours_per_week (LGBM):
  - 0-5h: contribución fuertemente negativa (~-0.75) — protege.
  - 5-18h: meseta alrededor de 0 — ZONA INSENSIBLE (da igual
    6, 10 o 15 horas).
  - ~18-20h: rodilla clarísima y subida casi vertical hasta
    +0.75 — cada hora extra empuja hacia abandono.
- JUZGADO de la falsable de J8 ("el ensemble debe subir a
  overtime y darle cola si el quiebre de ~8h es real"):
  CUMPLIDA CON MATIZ GEOGRÁFICO. Hay cola y hay quiebre, pero
  NO está en ~8h: está en ~18h. Coherencia preciosa con el EDA:
  el lift despegaba de verdad en el tramo 17+ (lift 3.28), no
  en 8-12 (moderado). El modelo aprendió exactamente eso.
  ACTUALIZACIÓN de FE candidate: "overtime>=8" → overtime_mayor_18
  (binaria), con respaldo empírico doble (tramos EDA + rodilla
  SHAP).
- Síntesis del concurso: la no-linealidad que explota el
  boosting está FINAMENTE LOCALIZADA (rodilla de overtime, sin
  interacciones gordas) — coherente con árbol 0.61 y RF 0.8252
  (sin estructura gruesa, un montón de árboles no tiene dónde
  agarrarse). Los protagonistas absolutos del reparto siguen
  siendo burnout/engagement/manager.

# Próxima jornada (J11):

- Persistir la pipeline campeona: joblib.dump(modelo_lgbm,
  '../Modelos/...') (verificación del entorno del otro equipo con
  mismas versiones vía uv lock).
- GridSearchCV sobre el campeón cargado como plantilla (hereda
  defaults y scale_pos_weight; rejilla sobre la familia LGBM:
  n_estimators, learning_rate, num_leaves, max_depth...).
- Feature engineering versionado con las nuevas candidaturas:
  overtime_mayor_18 (FE candidate con doble respaldo).
- SHAP scatter de salary_hike_pct para resolver la anomalía del
  punto 5 (artefacto del encoder vs señal real).
- Pendientes anotados del bloque: ablation con/sin datos
  originales, colapso de niveles enanos (gender x2, Recruiter),
  poda de refutadas tras primer ciclo, árbol diagnóstico opcional
  (profundidad 3-4, fuera de concurso).
- Al cierre: commit + push a GitHub para continuar mañana en el
  otro equipo.

PLAYGROUND S6E12 — JORNADA 11: BLOQUE 3 (I) — GRIDSEARCH DEL CAMPEÓN

Fecha: 13/12/2026

# Contexto:

- Dataset activo: train_ampliado sin total_working_years
  (704.689, 27 col). Concurso cerrado en J10 con LightGBM campeón
  (0.8344 ± 0.0004). Fase de afinado: GridSearchCV sobre el
  ganador, después del estudio conceptual del modelo.
- Gestión de repos: lección del día anterior — el equipo nuevo
  había descargado ZIP de GitHub (archivos sin historia git).
  Solución: git clone real + copia de lo nuevo de hoy. Regla
  apuntada: para continuar historia entre equipos, SIEMPRE clone,
  nunca ZIP.

# 1. Estudio del LightGBM (antes de tunear, entender):

- Mecánica: gradient boosting en cadena — cada árbol predice los
  RESIDUOS del conjunto anterior, corrección multiplicada por
  learning_rate (pasos finos acumulados).
- Dos trucos de ingeniería del "Light": leaf-wise (crece la hoja
  de mayor ganancia, no por niveles) e histogramas (umbrales
  bucketizados, 255 bins → entrenamiento muy rápido).
- Mapa de parámetros por pregunta:
  (a) Presupuesto: n_estimators + learning_rate (socios
      inseparables — bajar lr sin subir árboles es aprender menos).
  (b) Complejidad por árbol: num_leaves (EL principal), max_depth,
      min_child_samples (hojas pequeñas = memorización).
  (c) Aleatoriedad/generalización: subsample, colsample_bytree,
      reg_alpha/reg_lambda.
  (d) Del problema: scale_pos_weight (4.62 — CORRECCIÓN de la
      asesora: dije 5.62 por error; 1/0.1779 = total/pos, la
      fórmula correcta es neg/pos = 0.8221/0.1779 ≈ 4.62 — como
      calculaba el código desde J10).
- Devuelve: predict_proba (sigmoid sobre la suma de árboles;
  infladas por scale_pos_weight), predict, feature_importances_,
  SHAP nativo por TreeExplainer, booster_ (trees_to_dataframe()
  para autopsia de splits).

# 2. GridSearchCV sobre el campeón:

- Setup: pipeline cargada de joblib como plantilla (hereda
  defaults y scale_pos_weight), cv idéntico al concurso
  (StratifiedKFold 5, shuffle, rs42), scoring='roc_auc'.
- param_grid (108 combos = 3×3×3×2×2 × 5 folds = 540 fits):
  num_leaves [31, 63, 127], n_estimators [200, 400, 600],
  learning_rate [0.01, 0.05, 0.1], min_child_samples [50, 100],
  colsample_bytree [0.8, 1.0]. lr=0.01 añadido a mano para
  explorar afinado fino con más árboles.
- Bugs del camino (lecciones de método):
  1. GridSearchCV creado ≠ GridSearchCV ejecutado: sin .fit no
     hay cv_results_ (AttributeError). La construcción solo arma
     la máquina.
  2. 'roc-auc' no existe: el scorer es 'roc_auc' (guion bajo).
     sklearn valida parámetros EN EL FIT, no al construir — por
     eso el error salió tarde y el run "murió en décimas".
  3. params con doble guion bajo (clasificador__num_leaves...) —
     verificado, estaba bien.
- Resultados (pd.DataFrame(cv_results_) + json_normalize de
  params + concat):
  - BUG CAZADO: concat(axis=1) desalineado — el reset_index iba
    solo en las métricas, los índices no casaban → NaN en
    silencio. LECCIÓN: concat(axis=1) alinea por ÍNDICE, no por
    posición; si no casan, rellena NaN sin avisar. Resetear
    ANTES de partir. (Familia del value_counts()[0] de J1:
    pandas presupone, hay que saber qué presupone.)
- GANADOR: num_leaves=31, lr=0.05, n_estimators=400,
  colsample_bytree=0.8, min_child_samples=100.
- best_score: 0.834841 (± 0.000362).

# 3. Veredicto del tuning:

- Ganancia vs defaults: best_score − 0.834437 = +0.000404
  (calculada por código, documentada).
- Lecturas del top-10:
  - num_leaves=31 (default) BARRE: no hay complejidad extra que
    exprimir—> coherente con señal lineal-aditiva + quiebre fino.
  - lr=0.05 gana al 0.1 default; el 0.01 no funcionó (ranks 104-107,
    0.82-0.83 incluso con 600 árboles): presupuesto de aprendizaje
    insuficiente. lr y n_estimators son socios.
  - colsample=0.8 acompaña a los 4 primeros: la única aportación
    propia sobre defaults (reparte crédito entre variables
    colineales).
  - min_child_samples 50 vs 100: indiferente (5º decimal).
- DECISIÓN: se adopta el tuneado como campeón (coste cero, top-4
  consistente entre folds, regla de Kaggle: décimas de milésima
  deciden ranking). Con honestidad: la ganancia es terciartina.
- HALLAZGO CONCEPTUAL: el default de LGBM está a 0.04% del óptimo
  de 108 combos → TECHO DE HIPERPARÁMETROS alcanzado. El recorrido
  real está en feature engineering y ablations, no en la máquina.
- Persistencia: grid.best_estimator_ (refit incluido) →
  ../Modelos/lgbm_tuneado.joblib ("Modelo guardado correctamente").

# 4. Falsables del tuning (balance):

- "Ganará lr 0.05 / 400-600 árboles con AUC 0.835-0.838" →
  PARCIAL: acertó lr y horquilla de n_estimators, pero la ganancia
  real (+0.0004) quedó por debajo del rango predicho (0.835 no se
  alcanza: 0.8348). Defaults cuasi-óptimos, como se advirtió.
- "num_leaves 63 podría rascar" → PINCHADA: 31 gana de calle.

# Próxima jornada (J12):

- SHAP del campeón TUNEADO (receta dominada: fit → DataFrame con
  get_feature_names_out → TreeExplainer → beeswarm). Contrastes:
  ¿jerarquía burnout/engagement/manager se mantiene?, ¿la rodilla
  de overtime sigue en ~18h?, ¿colsample=0.8 redistribuyó crédito?
- Decisiones de FE sobre ese retrato: overtime_mayor_18 (binaria,
  doble respaldo EDA+SHAP) como candidata estrella; scatter de
  salary_hike_pct pendiente (¿artefacto del OrdinalEncoder o señal
  rara real?).
- Si el FE promete: versionado V0/V1 con criterio firmado antes de
  mirar (método de siempre).
- Pendientes anotados del bloque: ablation con/sin datos
  originales, colapso de niveles enanos (gender x2, Recruiter),
  poda de refutadas tras primer ciclo, árbol diagnóstico opcional.
- Al cierre: commit + push a GitHub.

PLAYGROUND S6E12 — JORNADA 12: BLOQUE 3 (II) — SHAP DEL CAMPEÓN + FEATURE ENGINEERING V1

Fecha: 14/12/2026

# Contexto:

- Dataset activo: train_ampliado sin total_working_years
  (704.689, 27 col). Campeón: LightGBM tuneado (J11,
  0.834841), persistido en ../Modelos/lgbm_tuneado.joblib.
- Objetivo: retrato SHAP del campeón afinado y decisiones de
  feature engineering sobre él (regla de J12: FE se decide
  sobre el retrato del modelo definitivo, no sobre borradores).

# 1. SHAP del campeón tuneado

- Receta dominada (fit → DataFrame con get_feature_names_out →
  TreeExplainer → beeswarm) sin incidentes.
- RESULTADO: beeswarm CASI CALCADO al del modelo default:
  misma jerarquía (burnout #1, engagement, manager_support,
  salary_hike_anomalía, grises, overtime discreto), mismas
  direcciones y formas.
- ÚNICO cambio: colas MÁS ESTIRADAS en los extremos (burnout
  hasta ~+2.0 vs ~+1.7 del default; engagement espejo
  protector). Mecánica: 400 árboles a lr 0.05 acumulan más
  correcciones finas que 100 a 0.1 → más contundencia en las
  zonas de señal clara. AUC casi igual, nitidez mayor.

# 2. Scatters dirigidos (las dos no-linealidades del top-10)

## 2a. Overtime: rodilla confirmada por TERCERA vía

- Scatter del tuneado: 0-2h protección fuerte (~-1.0);
  2-18h MESETA CON ESCALONES (no plana: sube suave ~8-10 y
  ~14-16 — dosis gradual, no zona muerta); ~18-19h RODILLA en
  el mismo sitio que el default; despegue vertical hasta +0.9.
- Triple respaldo consumado: tramos EDA (lift 3.28 en 17+) +
  SHAP default + SHAP tuneado. overtime_mayor_18 sale para el
  FE con todas las de la ley.
- Matiz fino para la FE: la meseta escalonada sugiere que la
  binaria pura podría dejar migas; alternativa de lujo = tramos
  0-2/2-18/18+ (o binaria + numérica conviviendo).

## 2b. Salary_hike: el misterio de la anomalía, RESUELTO

- La "subida salarial → más abandono" del beeswarm era una
  CURVA EN U: 0% subida → contribución máxima al abandono
  (~+1.0); descenso monótono hasta mínimo en ~13-16% (zona de
  máxima retención); rebote desde ~18% (+0.4-0.5).
- NO es artefacto del OrdinalEncoder (delataría forma errática/
  quebrada; es curva suave simétrica con dos rodillas) → señal
  estructural REAL del dataset.
- Hipótesis interpretativa (documentada como hipótesis, no
  conclusión; dataset sintético): los de 0% subida = descontentos
  crónicos; los de subida alta = perfiles codiciados por el
  mercado (la subida como síntoma de empleabilidad, no medicina).
  Corroboración cruzando con income/performance_rating: fuera
  de alcance de este proyecto.

# 3. Feature engineering V1: overtime_mayor_18

- Diseño: CONVIVENCIA (columna nueva junto a la original, sin
  sustituir) — la binaria captura el quiebre, la numérica
  conserva la dosis suave de la meseta. Filosofía del proyecto:
  la poda se decide con evidencia delante, no a priori.
- Mecánica de la binaria entendida: comparación vectorizada
  fila a fila (>= 18 → True/False → astype(int)), NO filtro —
  nada se elimina; los que no cruzan quedan como 0 (afirmación:
  "por debajo del quiebre"), matices vía la original que convive.
- Sanity check ✓: proporción en 18+ = 0.72% (cuadra con p99=17.4
  de la J5 y con el tramo 17+ del EDA ~1.2%); columna original
  intacta (min 0, max 35, mean 6.1).
- BUG CONCEPTUAL CAZADO en el review (el más sutil del proyecto):
  la pipeline cargada del joblib lleva CONGELADAS las listas de
  columnas del ColumnTransformer dentro del objeto — pasarle
  train_v1 con NUM_COLS_V1 no cambia nada: la columna nueva se
  IGNORA EN SILENCIO → la V1 habría medido un placebo (empate
  fabricado, no medido). ARREGLO: función constructora
  construye_pipeline(num_cols, cat_cols) — reconstrucción con
  listas explícitas, reutilizable para V2+.
- Bug adicional cazado: cross_val_score llamando a `modelo`
  (vieja) en vez de `modelo_v1`; y faltaban los hiperparámetros
  GANADORES del GridSearch en el LGBMClassifier reconstruido
  (comparación viciada: cambia la feature Y el modelo). Con
  mismo modelo+cv+scoring, lo único variable = la columna nueva.
- CRITERIO FIRMADO antes de mirar: adopta si ≥ +0.002 de AUC;
  0 a +0.002 empate documentado, no se adopta; negativo descarta.
- RESULTADO V1: [0.8348, 0.8345, 0.8345, 0.8352, 0.8354] →
  0.834848 ± 0.000375 vs V0 0.834841 → +0.000007 (6º decimal).
  EMPATE TÉCNICO (la std es ~50x la diferencia) → NO SE ADOPTA.
- Falsable de la tarde CLAVADA (0.8346-0.8352): la rodilla ya
  la encontraba el modelo solo; la binaria le regala el split
  pero no aporta información nueva.
- LECTURA DE FONDO: en LightGBM, el FE por tramos de una
  no-linealidad que el modelo YA captura es redundante — la
  binaria habría ayudado a la logística (que no puede doblar la
  rodilla), pero no al ganador. Regla "primero tunea, luego FE"
  VALIDADA: sobre el default, +0.0002 habrían parecido ganancia.
  Resultado valioso igualmente: "no aporta" con número, no por
  intuición.

# 4. Decisión sobre la V2 (salary_hike tramos)

- NO SE EJECUTA. Extrapolación razonada y documentada: la V1
  demostró el patrón (tramos de no-linealidad ya aprendida →
  empate en el 6º decimal); el salary_hike es el mismo caso
  (el scatter del tuneado ya dibuja la U aprendida). Resultado
  esperado de V2: 0.8348 ± 0.0004, indistinguible. Se ahorra el
  presupuesto para interrogantes genuinos. Queda como
  extrapolación NO medida — honesto y suficiente.

# Balance del capítulo FE:

- CERRADO: no-linealidades de overtime y salary_hike
  documentadas e interpretadas (hallazgos reales de
  interpretación del fenómeno), pero el FE derivado de ellas no
  aporta al modelo ganador. V0 (dataset actual) sigue siendo el
  dataset de modelado.

# Próxima jornada (J13):

- ABLATION con/sin datos originales (deuda más vieja del
  proyecto, firmada en J1): cambia FILAS de entrenamiento, no
  columnas — el interrogante genuino que queda con recorrido
  real (3er-4º decimal posible). Pensar diseño: misma pipeline,
  mismo cv, V0-ampliado (704.689) vs V0-sintético (699.689).
- Poda de refutadas (experimento "todas vs núcleo") como segunda
  carta estructural.
- Con ambos resueltos: dataset de modelado DEFINITIVO y a por
  la submission.
- Al cierre: commit + push a GitHub.

PLAYGROUND S6E12 — JORNADA 13: BLOQUE 3 (III) — ABLATION DE FILAS + MODELO FINAL

Fecha: 15/12/2026

# Contexto:

- Dataset activo: train_ampliado sin total_working_years
  (704.689, 27 col), campeón LightGBM tuneado (J11: 0.834841
  sobre el ampliado). Pago de la deuda más vieja del proyecto:
  el ablation con/sin datos originales, firmado en J1.
- Criterio firmado antes de mirar: sintético gana por ≥ +0.002
  → original fuera; empate ±0.002 → se queda el ampliado;
  pierde → ampliado confirmado con número.
- Falsable de la asesora: empate técnico en ±0.001 (5.000 filas
  = 0.7% del total).

# 1. Ablation de filas: sintético puro vs ampliado

- Diseño: cargar el RAW de la competición (Datos/Raw/train.csv)
  — mucho mejor que recortar filas del ampliado: el sintético
  puro de fábrica, sin depender del orden del concat de J2.
- Preparación: mapeo True/False y Yes/No → 1/0 con el mismo
  'mapa' del proyecto (coherente con J2), astype('int64'),
  verificación de dtypes/nunique por print.
- Sanity checks: shape (699689, 29) ✓, prevalencia 0.1779 ✓
  (el carnet de identidad que cazó el despiste de J3/J4).
- Selección por nombre: train_comp[NUM_COLS + CAT_COLS] — el id
  del raw queda fuera sin drop explícito; el target no se cuela.
- VERIFICACIÓN de coherencia entre datasets: sets de numéricas
  y categóricas idénticos en ambos (mismas_num, mismas_cat =
  True/True) — chequeo de esquema nuevo, elegante, para blindar
  la comparación.
- Pipeline reconstruida con construye_pipeline() (hiperparámetros
  ganadores verificados dentro — print del clasificador antes de
  lanzar: lección de J13 aplicada).
- RESULTADO: [0.8353, 0.8358, 0.8345, 0.8359, 0.8353] →
  0.835346 ± 0.000504 vs ampliado 0.834841 ± 0.0004.
- VEREDICTO: el SINTÉTICO PURO GANA por +0.0005 — y con
  dominancia clara: el fold peor del sintético (0.8345) es mejor
  que la MEDIA del ampliado (0.8348); 4 de 5 folds superan al
  mejor del ampliado. Falsable del empate ±0.001: PINCHADA.

# 2. Interpretación: por qué las 5.000 filas "ensucian"

- Conexión con la DERIVA del sintético documentada en J4: el
  sintético es más joven (35.45 vs 37.12), más junior (2.83 vs
  2.93), menos sueldo (6800 vs 6991), más digitalizado (0.608 vs
  0.573).
- Mecanismo: el original es señal real pero OFF-TARGET — su
  distribución NO es la que hay que predecir (test = 100%
  sintético). 5.000 filas del "vecino raro" piden otro mundo
  (edad, sueldo, digitalización) y el modelo gasta ajuste en
  reconciliar dos poblaciones.
- Matiz honesto: esto NO invalida el original como REFERENCIA de
  compatibilidad (J1-J4 sirvió para verificar que el sintético
  replicaba el fenómeno). Solo dice que no ayuda al ENTRENAMIENTO
  dirigido a test sintético.
- LECCIÓN GENERAL (contraintuitiva y valiosa): "datos reales >
  datos sintéticos" NO siempre es cierto cuando el objetivo es
  sintético. La doctrina Kaggle de mezclar el original aplica
  cuando original y test comparten generador/distribución; con
  deriva, es off-target.
- La hipótesis de J1 ("el original aporta información genuinamente
  nueva") era razonable (filas reales, 0 solapamiento) pero la
  evidencia la desmonta: falsable refutada, de las que enseñan.

# 3. DECISIONES derivadas (cambio de dataset definitivo)

- Sintético puro (699.689) adoptado como dataset de
  ENTRENAMIENTO definitivo. Resultado en tierra de nadie del
  criterio (+0.0005 entre empate y umbral) → decisión por meta:
  alinear el modelo con la distribución del objetivo (test
  sintético).
- NUEVO BASELINE del proyecto: 0.835346 (sintético, tuneado) —
  0.834841 muere como referencia. TODA comparación futura (poda
  del núcleo incluida) va contra 0.835346.
- No re-tuneo de hiperparámetros sobre el sintético: decisión
  pragmática documentada (los óptimos del GridSearch eran casi
  empates entre sí; delta esperado entre 699.689 y 704.689 filas
  < 0.0002; transferibilidad asumida entre distribuciones casi
  idénticas).
- scale_pos_weight se mantiene en 4.62 (prevalencia 0.1779
  idéntica).
- PENDIENTE anotado: en teoría el SHAP del campeón también sería
  re-validable sobre el sintético; presupuesto de tiempo decide.

# 4. Modelo final consolidado y persistido

- Decisión de diseño: el id del raw se ELIMINA ANTES de
  persistir (criterio customer_id de churn: identificadores no
  entrenan; evitar el riesgo de select_dtypes colándolo como
  numérica en futuros notebooks — memória humana con fugas entre
  equipos, la cura es dataset persistido ya saneado).
  assert 'id' not in train_comp.columns.
- Persistencia: train_sintetico.parquet en Datos/Processed
  (parquet: menos peso, tipos preservados) + carnet de identidad
  tras el drop.
- Flujo de consolidación: modelo_final = construye_pipeline(...)
  → .fit(train_comp[NUM_COLS + CAT_COLS], train_comp['attrition'])
  → joblib.dump en ../Modelos/lgbm_final_sintetico.joblib.
- Higiene de versiones: tres artefactos, tres capítulos —
  lgbm.joblib (default, ampliado), lgbm_tuneado.joblib (tuneado,
  ampliado), lgbm_final_sintetico.joblib (FINAL: tuneado +
  sintético puro). Sin pisar historial; mini-README en Modelos/
  pendiente.
- Sanity check de carga: joblib.load + print de la pipeline +
  predict_proba de prueba (fitted y viva).
- Para la submission futura: ids_test.parquet (J2) mantiene su
  papel — los ids del TEST viven ahí; en train no hacen falta.

# Estado del proyecto:

- Dataset definitivo: train_sintetico.parquet (699.689, 28).
- Modelo final: lgbm_final_sintetico.joblib (tuneado, entrenado
  sobre sintético puro).
- Baseline de referencia: 0.835346 ± 0.0005.

# Próxima jornada (J14):

- PODA DEL NÚCLEO ("todas vs informativas"): segunda carta
  estructural. Diseño propuesto:
  - Núcleo-10 (agresivo): burnout, engagement, manager_support,
    wlb, overtime, work_mode, performance_rating, salary_hike,
    years_since_promotion, perceived_ai_job_risk.
  - Núcleo-conservador (13): los 7 casi-clavos + las 3 grises +
    commute + last_review — quitando solo las CONFIRMADAS
    irrelevantes por triangulación.
  - wlb incluida a pesar de su desaparición en SHAP top-10
    (reparto de crédito colineal; en el núcleo recuperaría su
    crédito — argumento de inclusión).
  - Criterio firmado antes de mirar: adopta la versión MÁS
    PODADA que empate (±0.002) con 0.835346 (parsimonia);
    pierde ≥ 0.002 → descarte documentado; gana ≥ 0.002 →
    celebración documentada (recorte limpió ruido real).
  - Falsable: núcleo-10 dará ~0.834-0.835 (empate o pérdida
    mínima) — la poda en LightGBM con 26 features casi nunca
    suma porque ya ignora las muertas... pero "casi nunca" no
    es "nunca" (el ablation de hoy lo demostró).
- Después del ablation de columnas: dataset DEFINITIVO cerrado
  y camino a la submission.
- Al cierre: commit + push a GitHub.

PLAYGROUND S6E12 — JORNADA 14: BLOQUE 3 (IV) — ABLATION DE COLUMNAS (PODA) + CIERRE ESTRUCTURAL

Fecha: 16/12/2026

# Contexto:

- Dataset definitivo: train_sintetico.parquet (699.689, 28: 27
  features + target), sin id (eliminado pre-persistencia en J13).
- Modelo final: lgbm_final_sintetico.joblib (LGBM tuneado,
  entrenado sobre todo el sintético).
- BASELINE de referencia: 0.835346 ± 0.0005 (J13).
- Objetivo de la jornada: ablation de COLUMNAS — el experimento
  "todas vs informativas" (segunda carta estructural del bloque).

# 1. Diseño del experimento de poda

- Listas decididas POR EVIDENCIA TRIANGULADA (EDA + SHAP lineal +
  SHAP LGBM), no por cifra redonda:
  - VARIABLES_NUCLEO (10): burnout, engagement, manager_support,
    work_life_balance, overtime, work_mode, performance_rating,
    salary_hike, years_since_promotion, perceived_ai_job_risk.
    (wlb incluida a pesar de su desaparición en top-10 SHAP:
    reparto de crédito colineal; en el núcleo recuperaría su
    crédito — argumento de inclusión documentado).
  - VARIABLES_CONSERVADORAS (12): núcleo + commute_minutes +
    last_review_score (las reservas 11-12).
  - Excluidas por confirmadas irrelevantes (triangulación):
    age, monthly_income, job_level, years_at_company,
    num_prior_companies, business_travel, training_hours,
    marital_status, education_level, department, job_role,
    gender, stock_option_level, uses_ai_tools.
- Bugs de sintaxis cazados al definir listas (lección Python):
  - lista + string revienta (TypeError: can only concatenate
    list to list) → concatenar con LISTA: nucleo + ['commute'].
  - corchetes externos envolviendo el resultado → lista anidada
    rara; la concatenación va SIN corchetes de fuera.
- Split por tipo resuelto: work_mode es CATEGÓRICA (CAT_*), el
  resto numéricas (NUM_*) — reparto explícito para el
  construye_pipeline de cada versión.
- Criterio firmado antes de mirar: empate ±0.002 → se adopta la
  versión MÁS PODADA (parsimonia); pierde ≥ 0.002 → descarte
  documentado; gana ≥ 0.002 → recorte limpió ruido real.
- Falsable de la asesora: núcleo-10 dará ~0.834-0.835, empate o
  pérdida mínima.

# 2. Resultados: ESCALERA MONÓTONA contra el dataset completo

| versión     | features | AUC CV           | vs baseline |
|-------------|----------|------------------|-------------|
| núcleo      | 10       | 0.832499 ± 0.0004| −0.0028 |
| conservador | 12       | 0.833068 ± 0.0004| −0.0023 |
| COMPLETO    | 26       | 0.835346 ± 0.0005| baseline |

- Núcleo: folds 0.8320-0.8330; su MEJOR fold no llega al PEOR
  del completo (0.8345) — dominancia total, ningún cruce.
- Conservador (corrído a pesar del fracaso del núcleo — decisión
  correcta: la hipótesis "las grises/reservas importan" seguía
  viva): folds 0.8325-0.8336, mismo panorama.
- VEREDICTO: AMBAS PODAS DESCARTADAS (−0.0028 y −0.0023, ambas
  por encima del umbral de descarte). La falsable falló por
  ABAJO (la pérdida fue mayor que "empate o mínima") — el
  "casi nunca" del LightGBM-que-ya-ignora-las-muertas resultó
  menos cierto que nunca: los datos sintéticos meten migas de
  señal en columnas aparentemente muertas.
- Detalle de rigor: el print original apuntaba a cross_nucleo
  tras correr el conservador (copia-pega) — corregido y
  reimprimido con su nombre propio antes de firmar resultados
  para el LOG. Typo bautizo: cross_consevador (nota al margen).

# 3. Interpretación: por qué gana el equipo completo

- Las refutaciones del EDA eran mayormente por DUPLICACIÓN/ECOS
  (redundantes entre sí, sin señal ÚNICA fuerte), no por vacías.
- La señal del fenómeno está DISTRIBUIDA por muchas variables
  (edad ↔ ingresos ↔ job_level ↔ años beben de la misma fuente):
  el modelo con 26 usa la redundancia como ensemble interno de
  predictores correlacionados — promediar muchas versiones
  ruidosas de la misma señal REDUCE SU VARIANZA.
- Escalera monótona 10 < 12 < 26: no es "más columnas = magia",
  es refuerzo por redundancia. Ni siquiera commute+last_review
  (las reservas) acercaron al completo: el valor estaba en el
  grueso, no en las dos sueltas.
- La parsimonia PIERDE, el dato manda — y es una victoria de
  método: probado, medido y descartado con número, no por dogma
  de simplicidad. Nadie puede decir "26 variables sin saber si
  hacen falta".

# 4. CIERRE DEL CAPÍTULO STRUCTURAL (estado definitivo)

| experimento               | resultado      | decisión |
|---------------------------|----------------|----------|
| Ablation filas (original) | +0.0005 sint.  | dataset = sintético puro ✅ |
| FE V1 (binaria overtime)  | +0.000007      | empate, no adopta ✅ |
| FE V2 (salary tramos)     | extrapolada   | no ejecutada ✅ |
| Poda núcleo-10            | −0.0028        | descartado ✅ |
| Poda conservador-12       | −0.0023        | descartado ✅ |

- DATASET DEFINITIVO: sintético puro, 26 features, 699.689 filas.
- MODELO FINAL: LGBM tuneado (lr 0.05, 400 estimadores,
  num_leaves 31, colsample 0.8, min_child_samples 100,
  scale_pos_weight 4.62), entrenado sobre todo el sintético,
  persistido en lgbm_final_sintetico.joblib.
- BASELINE: 0.835346 ± 0.0005.
- Camino estructural AGOTADO: filas, columnas y FE probados
  con veredicto. El proyecto queda a las puertas de la
  SUBMISSION.

# Próxima jornada (J15):

- SUBMISSION: predecir sobre test.csv con
  lgbm_final_sintetico.joblib cargado, montar el CSV con los
  ids de ids_test.parquet, subir a Kaggle (columna attrition
  con la probabilidad, formato de sample_submission).
- Pendientes sueltos de mantenimiento: mini-README de la
  carpeta Modelos/ (tres artefactos, tres capítulos), typo
  cross_consevador si se reutiliza.
- Al cierre: commit + push a GitHub.

PLAYGROUND S6E12 — JORNADA 14: BLOQUE 3 (IV) — ABLATION DE COLUMNAS (PODA) + CIERRE ESTRUCTURAL

Fecha: 17/12/2026

**Contexto:** modelo final LightGBM (`lgbm_final_competicion.joblib`) ya persistido tras tuning.
Test de la competición cargado desde `../Datos/Raw/test.csv` (299.867 filas, 28 columnas).

**Pasos seguidos:**
1. Extracción de `id` a variable aparte para el submission.
2. Eliminación de `id` y `total_working_years` en test (misma preparación que en train, coherente con la eliminación decidida en el EDA).
3. Sanity check de columnas contra `modelo.feature_names_in_`: mismo conjunto y mismo orden (26 columnas).

**Depuración:** el assert inicial falló con conjunto de diferencias vacío; diagnosticado como
estado intermedio del kernel (celdas ejecutadas fuera de orden). Con ejecución secuencial
limpia el assert pasa. Lección reforzada: reiniciar kernel y ejecutar en orden ante asserts "imposibles".

**Chequeo de probabilidades (`predict_proba`):**
- Rango: [0.003, 0.983]. Media: 0.388, muy por encima de la prevalencia (~17.8%).
- Causa esperada: `scale_pos_weight ≈ 4.62` infla sistemáticamente las probabilidades;
  el modelo NO está calibrado y no necesita estarlo (métrica AUC, ranking-based).
- Corte en 0.5: 35.3% de positivos, coherente con el inflado (~2× prevalencia).
- Percentiles [10, 25, 50, 75, 90] = [0.054, 0.134, 0.341, 0.623, 0.805]:
  reparto progresivo por todo el rango, sin amontonamiento → discriminación sana.

**Decisión:** se entrega `y_proba` directamente como probabilidad, sin umbral ni binarizar,
pues la métrica de la competición es AUC.

**Artefactos:** `submission.csv` (id + attrition), 299.867 filas, con `index=False`.

**Resultado:** Public score **0.83653 AUC** tras el primer submission.

**Interpretación:** resultado superior a la CV (0.8331 ± 0.0004), con una ganancia de +0.0035.
Se considera esperable y no sospechoso por dos razones:
- Con 299.867 filas de test, la variabilidad muestral puede favorecer ligeramente.
- El modelo final se entrenó con el 100% de train, mientras que la CV siempre evaluaba
  modelos entrenados con el 80% (cada fold cedía un 20%). La CV tiende a estimar
  conservadoramente el rendimiento del modelo final.
Pendiente: private score al cierre de la competición, que es el que cuenta para la clasificación final.

**Estado del proyecto:** flujo completo cerrado: EDA → MI → baselines → concurso de modelos →
tuning GridSearchCV → SHAP → ablation → selección final → evaluación en test → submission.
Primer submission con public score 0.83653.