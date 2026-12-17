# playground-s6e12 — Predicción de desgaste laboral (Employee Attrition)

Solución completa al Kaggle Playground Series S6E12: predicción de attrition
(abandono de empleados) sobre un dataset sintético de gran tamaño
(~300.000 filas de test, target binario desbalanceado con prevalencia ~17.8%).

**Resultado:** Public score **0.83653 AUC** con LightGBM tuneado
(CV: 0.8331 ± 0.0004), primer y único submission.

## Estructura del proyecto

```
├── Datos/
│   └── Raw/            # train.csv, test.csv (descargados vía API de Kaggle)
├── Modelos/            # lgbm_final_competicion.joblib (excluido por .gitignore)
├── notebooks/          # 01_descarga, 02_eda, 03_modelos, 04_evaluacion
├── LOG.md              # bitácora día a día del proceso
└── README.md
```

## Metodología

El flujo fue incremental, documentado en `LOG.md`:

1. **Descarga y primer chequeo** de datos vía API de Kaggle desde notebook.
2. **EDA univariante + bivariante** con librería propia de análisis estadístico
   (cardinalidad, frecuencias, nulos, concentración), primero en train, luego en test.
3. **Predicciones falsables**: hipótesis a priori sobre cada variable contra el target,
   validadas con estadísticos (|r|, tasas por tramos, V de Cramér).
4. **Correlaciones entre variables** con chequeo de "ecos": eliminación de
   `total_working_years` por solapamiento con `years_at_company`.
5. **Mutual Information** como cribado inicial de variables.
6. **Baselines**: negativo, positivo, aleatorio estratificado (rng=42).
7. **Concurso de modelos** con idéntica pipeline de preprocesamiento y CV
   (StratifiedKFold, 5 folds): regresión logística, LinearSVC, árbol de decisión,
   RandomForest y LightGBM, todos con ponderación de clases. Ganador: **LightGBM**.
8. **Tuning** con GridSearchCV (learning_rate, n_estimators, ...).
9. **Interpretación con SHAP** (TreeExplainer, beeswarms) y comparación contra el EDA.
10. **Ablation**: pruebas de subconjuntos de variables; el modelo con todas las
    features resultó mejor que cualquier recorte.
11. **Evaluación final en test**: sanity checks de columnas contra
    `feature_names_in_`, chequeo de distribución de probabilidades y submission.

## Decisiones clave

- **Sin remuestreo**: se maneja el desbalanceo con `scale_pos_weight ≈ 4.62`
  (equivalente a `class_weight='balanced'`), sin oversampling/undersampling.
- **Probabilidades no calibradas**: el ponderado de clases infla las probabilidades
  (media 0.388 vs prevalencia 0.178); irrelevante para AUC, que es ranking-based.
- **Dataset original descartado para entrenamiento**: el ampliado de competición
  solo añade ruido; se entrena con los datos originales de la competición.
- **Varones eliminadas**: `id` (identificador) y `total_working_years` (eco de
  `years_at_company`).
- **Reproducibilidad**: `random_state=42` en todo el flujo; test tocado una sola
  vez, al final.

## Stack

- Python 3.13, gestionado con `uv`
- pandas, numpy, scikit-learn, LightGBM, SHAP, scipy
- Jupyter Notebooks
- Git + GitHub

## Cómo reproducir

```bash
uv sync
uv run kaggle competitions download -c playground-series-s6e12
# Ejecutar los notebooks en orden: descarga → EDA → modelos → evaluación
```

## Autor

Jesús Riera — Proyecto de aprendizaje en Ciencia de Datos.
Paquete de análisis estadístico propio disponible en el perfil.