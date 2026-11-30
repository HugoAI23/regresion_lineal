# Instrucciones del Proyecto (`AGENTS.md`)

## 1. Propósito y referencia principal
Este repositorio implementa un laboratorio académico de **regresión lineal sobre el dataset Diabetes** para predecir la progresión de la enfermedad un año después y analizar el impacto de cada factor médico:
- **Fase 1 (Limpieza + EDA):** `1_regresion_lineal_diabetes.ipynb`
- **Fase 2 (Modelado + Diagnósticos + Interpretación médica):** `2_modelo_regresion_lineal_diabetes.ipynb`
- **Plan maestro, flujos y prompts:** consulta siempre `PLAN_EJECUCION.md` para el detalle de fases, fórmulas esperadas y criterios de aceptación.

## 2. Entorno de ejecución (`mlrl`)
- Usa exclusivamente el entorno virtual local **`mlrl`** (`mlrl/bin/python`, `mlrl/bin/pip`, kernel **`Python (mlrl)`**). Nunca instales paquetes ni ejecutes scripts en el Python global del sistema.
- Si en ejecuciones sin interfaz gráfica (`nbconvert`) aparecen avisos de permisos sobre directorios de usuario, ejecuta con:
  `MPLCONFIGDIR=/tmp/matplotlib JUPYTER_DATA_DIR=/tmp/jupyter mlrl/bin/...`

## 3. Arquitectura modular (`src/`) y contrato de datos
- **Código reutilizable en `src/`:** extrae funciones reutilizables (limpieza, detección/tratamiento de outliers, cálculo de métricas, pruebas de supuestos estadísticos y utilidades de gráficos) a módulos limpios en `src/` (p. ej. `src/__init__.py`, `src/data_prep.py`, `src/visualization.py`, `src/modeling.py`) con *type hints* y *docstrings* concisos.
- **Notebooks limpios y narrativos:** importa las funciones de `src/` desde los notebooks para evitar duplicar código extenso en celdas y mantener la lectura enfocada en análisis, fórmulas y resultados.
- **Contrato de datos entre fases:**
  - La Fase 1 exporta `data/diabetes_clean.csv` (Opción 1: conservar outliers clínicos) y `data/diabetes_winsorized.csv` (Opción 2: winsorización IQR).
  - La Fase 2 consume el CSV aprobado por el usuario en el checkpoint humano y usa el alternativo para el análisis de sensibilidad.

## 4. Estándares técnicos, estadísticos y didácticos (obligatorios)
- **Idioma:** toda la prosa, comentarios, *docstrings*, títulos/ejes de gráficas y conclusiones deben estar en **español**.
- **Rigor matemático y explicaciones:** el usuario tiene **sólida base matemática**. Acompaña cada transformación, métrica, prueba de hipótesis y función objetivo con su **fórmula formal en LaTeX** y una **explicación detallada en Markdown** (intuición matemática, justificación y lectura de resultados).
- **Reproducibilidad y cero *data leakage*:** usa `random_state=42` en particiones/validaciones y encapsula todo escalado o transformación (`StandardScaler`, etc.) dentro de `sklearn.pipeline.Pipeline` ajustado únicamente sobre entrenamiento.
- **Protección de celda inicial:** mantén intacta la celda base con `load_diabetes()` y `df.head()` en `1_regresion_lineal_diabetes.ipynb`.

## 5. Autonomía, límites y checkpoints humanos
- **Autonomía técnica permitida:** puedes instalar librerías faltantes en `mlrl` (`mlrl/bin/pip install ...`) y actualizar `requirements.txt` o `.gitignore` (por ejemplo, para ignorar `mlrl/` o archivos temporales) cuando sea técnicamente necesario, documentando qué añadiste.
- **Confirmación humana obligatoria:**
  - **Decisiones metodológicas:** nunca decidas por tu cuenta el criterio definitivo de outliers tras la Fase 1; presenta la comparativa + recomendación y espera el **checkpoint humano** antes de ejecutar la Fase 2.
  - **Operaciones en Git:** no ejecutes `git commit`, `git push` ni reescrituras de historial sin autorización explícita del usuario.

## 6. Verificación obligatoria antes de finalizar
Antes de reportar cualquier fase o cambio como terminado:
1. Verifica que todos los módulos de `src/` se importen y ejecuten sin errores con `mlrl/bin/python`.
2. Ejecuta los notebooks afectados de principio a fin con `mlrl/bin/jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb` y comprueba que no existan errores ni celdas rotas.
3. Confirma con `git status --short` que solo se crearon o modificaron los archivos esperados.
