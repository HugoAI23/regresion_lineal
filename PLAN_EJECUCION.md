# Plan de Ejecución: Predicción de la Progresión de la Diabetes con Regresión Lineal

## 1. Contexto, Objetivo Académico y Entregables

### Objetivo del proyecto
> *"El objetivo es construir un modelo de regresión lineal que prediga la progresión de la diabetes un año después, utilizando características médicas como entrada. Este modelo permitirá analizar cómo los factores médicos impactan en la progresión de la enfermedad."*

### Perfil del lector y enfoque matemático/didáctico
El plan está diseñado para alguien con **sólida base matemática** que busca no solo ejecutar código sino **comprender a fondo el porqué teórico y estadístico de cada paso**. Por ello, ambos notebooks deberán incluir:
- **Fórmulas matemáticas formales en LaTeX** antes o junto a cada transformación, métrica, prueba estadística o función objetivo.
- **Explicaciones detalladas paso a paso en Markdown** (intuición matemática, derivación o significado de cada estadístico, por qué se elige una técnica sobre otra y cómo interpretar los números y gráficos resultantes).

### Entorno técnico configurado
Todo el trabajo se ejecutará sobre el entorno virtual `mlrl` creado en la raíz del repositorio (`/Users/hugoportillo/regresion_lineal/mlrl`), usando **Python 3.13.2** y el kernel registrado **Python (mlrl)**:

- **Manipulación y análisis:** `pandas` (`3.1.1`), `numpy` (`2.5.5`), `scipy` (`1.18.1`)
- **Visualización:** `matplotlib` (`3.11.2`), `seaborn` (`0.13.2`)
- **Modelado y estadística:** `scikit-learn` (`1.9.1`), `statsmodels` (`0.15.0`)
- **Notebooks:** `jupyterlab` (`4.6.6`), `ipykernel` (`7.4.0`), `ipywidgets` (`8.1.9`)

### Entregables y contrato de datos entre notebooks

> Las reglas operativas permanentes para los agentes (entorno `mlrl`, arquitectura modular en `src/`, rigor matemático y checkpoints) están definidas en [`AGENTS.md`](AGENTS.md).

| Artefacto | Rol en el flujo | Detalle y contrato de datos |
| :--- | :--- | :--- |
| `src/` (`data_prep.py`, `visualization.py`, `modeling.py`) | **Capa modular reutilizable** | Módulos Python con funciones limpias, tipadas y documentadas (limpieza/outliers, gráficos EDA/diagnóstico, métricas, supuestos y modelos) importadas desde ambos notebooks. |
| `1_regresion_lineal_diabetes.ipynb` | **Fase 1:** Limpieza, comparación de outliers y EDA | Respeta la celda inicial con `load_diabetes()` y `df.head()`. Consume utilidades de `src/`, compara Opción 1 vs Opción 2 de outliers, recomienda la mejor alternativa y exporta los CSV limpios. |
| `data/diabetes_clean.csv` | **Contrato principal** | Dataset limpio (442 × 11) conservando la estructura original de `load_diabetes()` (`age`, `sex`, `bmi`, `bp`, `s1`–`s6`, `target`). |
| `data/diabetes_winsorized.csv` | **Contrato alternativo (sensibilidad)** | Versión paralela con winsorización por límites IQR (capping) para evaluar sensibilidad y comparar el impacto de los extremos. |
| `2_modelo_regresion_lineal_diabetes.ipynb` | **Fase 2:** Modelado, diagnóstico e interpretación médica | Notebook nuevo que consume el dataset aprobado en el checkpoint humano e importa funciones de `src/`, entrena y compara OLS, Ridge y Lasso, valida supuestos estadísticos y responde al objetivo médico del profesor. |

---

## 2. Estrategia de Orquestación de Agentes (Google Antigravity)

De acuerdo con la documentación oficial de **Google Antigravity**, la estrategia óptima para este proyecto es una **orquestación por fases con comandos slash encadenados y un checkpoint humano intermedio**:

1. **Fase 1 (Limpieza + Comparativa de Outliers + EDA):** se lanza con **`/plan`**.
   - El agente analiza primero el repositorio, propone un plan revisable sobre `1_regresion_lineal_diabetes.ipynb` y, tras tu aprobación, ejecuta la limpieza, las gráficas y la comparativa entre conservar outliers o winsorizarlos, entregando una recomendación fundamentada.
2. **Checkpoint Humano Intermedio:** tú revisas los hallazgos del EDA y la recomendación del agente sobre los outliers, y decides si para el modelado principal usarás **Opción 1** (`data/diabetes_clean.csv`) u **Opción 2** (`data/diabetes_winsorized.csv`).
3. **Fase 2 (Modelado + Diagnósticos + Interpretación Médica):** se lanza con **`/boost`** (opción principal) o **`/plan`** (alternativa más ágil).
   - **`/boost`** es ideal aquí porque combina planificación estratégica con verificación rigurosa y múltiples perspectivas estadísticas (supuestos OLS, multicolinealidad entre lípidos `s1`–`s4`, regularización Ridge/Lasso, sensibilidad a outliers e interpretación clínica).

### Justificación frente a otros modos de orquestación

| Modo Antigravity | Uso en este proyecto | Justificación |
| :--- | :--- | :--- |
| **`/plan`** | **Fase 1 (principal)** y Fase 2 (alternativa) | Diseñado para trabajo estructurado paso a paso sobre un único archivo `.ipynb`; permite revisar el plan antes de modificar celdas. |
| **`/boost`** | **Fase 2 (principal)** | Aporta razonamiento profundo y verificación estricta para validar métricas, pruebas de hipótesis, supuestos de residuos y consistencia entre `scikit-learn` y `statsmodels`. |
| **Checkpoint Humano** | **Entre Fase 1 y Fase 2** | Mantiene control humano en una decisión metodológica clave (tratamiento de outliers clínicos en `n = 442`) antes de entrenar modelos. |
| **`/swarm`** | **No aplica** | Pensado para dividir trabajo en paralelo entre muchos archivos independientes. Dos workers editando el mismo `.ipynb` (JSON) causarían conflictos de fusión. |
| **`/teamwork`** | **No aplica** | Reservado para proyectos largos multi-subsistema (horas o días); resultaría sobredimensionado para dos notebooks académicos. |
| **`run_workflow`** (`pipeline()` + `phase()`) | **No necesario hoy** | Útil solo si en el futuro quisieras automatizar este flujo en lote de forma repetitiva sobre múltiples datasets distintos. |

---

## 3. Flujo de Trabajo

### Diagrama del flujo completo

```mermaid
flowchart TD
    Start["Inicio: Entorno virtual mlrl (Python 3.13.2) + reglas AGENTS.md"] --> F1["Fase 1: /plan sobre src/ y 1_regresion_lineal_diabetes.ipynb"]
    F1 --> F1A["1.1 Auditoría de calidad, nulos, duplicados y escalas"]
    F1A --> F1B["1.2 Comparativa outliers: Conservar (Opción 1) vs Winsorizar IQR (Opción 2)"]
    F1B --> F1C["1.3 EDA univariado, correlaciones y VIF inicial"]
    F1C --> F1D["1.4 Exportar data/diabetes_clean.csv y data/diabetes_winsorized.csv + recomendación"]
    F1D --> CP{"Checkpoint Humano: Elegir criterio de outliers para el modelo"}
    CP --> F2["Fase 2: /boost (o /plan) sobre src/ y 2_modelo_regresion_lineal_diabetes.ipynb"]
    F2 --> F2A["2.1 Carga del CSV elegido y split Train/Test (80/20, random_state=42)"]
    F2A --> F2B["2.2 Pipeline sin data leakage (StandardScaler + LinearRegression)"]
    F2B --> F2C["2.3 Diagnóstico OLS con statsmodels, VIF y supuestos de residuos"]
    F2C --> F2D["2.4 Comparativa RidgeCV y LassoCV + sensibilidad a outliers"]
    F2D --> F2E["2.5 Interpretación médica de factores e impacto en diabetes"]
    F2E --> Verify["Verificación final: ejecución limpia de ambos notebooks en mlrl"]
```

---

### Detalle de la Fase 1 — Limpieza, Comparativa de Outliers y EDA (`1_regresion_lineal_diabetes.ipynb`)

> **Requisitos transversales:**
> - **Rigor matemático:** cada bloque del notebook debe incluir la **fórmula matemática en LaTeX** correspondiente y una **explicación detallada en Markdown** sobre qué mide, por qué se aplica y qué implica para el dataset.
> - **Arquitectura modular (`src/`):** encapsular las funciones reutilizables de auditoría, detección/winsorización de outliers, cálculo de VIF y generación de gráficos en módulos bajo `src/` (p. ej. `src/data_prep.py` y `src/visualization.py`) e importarlas limpiamente en el notebook.

1. **1.1 Auditoría y verificación de integridad**
   - Mantener intacta la celda inicial existente (`load_diabetes()` -> `df` con 442 filas y 11 columnas).
   - Revisar `df.shape`, `df.info()`, valores nulos (`isna().sum()`), filas duplicadas (`duplicated().sum()`), tipos numéricos y los dos valores únicos codificados en `sex`.
   - Documentar con fórmula explícita la normalización L2 centrada que ya aplica `load_diabetes()` a cada predictor $j$:
     $$x_{ij}^{\text{norm}} = \frac{x_{ij} - \bar{x}_j}{\|x_j - \bar{x}_j\|_2}, \quad \text{con } \sum_{i=1}^{n} x_{ij}^{\text{norm}} = 0 \;\text{ y }\; \sum_{i=1}^{n} (x_{ij}^{\text{norm}})^2 = 1$$
     explicando por qué `target` conserva sus unidades originales de progresión de la enfermedad.
2. **1.2 Exploración comparativa de outliers (Opción 1 vs Opción 2)**
   - Detectar valores atípicos por variable y en `target` explicando e implementando ambos criterios:
     - **Criterio IQR:** $\text{IQR} = Q_3 - Q_1$, con límites $L = Q_1 - 1.5\,\text{IQR}$ y $U = Q_3 + 1.5\,\text{IQR}$.
     - **Criterio Z-score:** $z_i = \frac{x_i - \mu}{\sigma}$, marcando extremos con $|z_i| > 3$ (explicando la diferencia de sensibilidad frente a la mediana/IQR ante distribuciones asimétricas).
   - Comparar cuantitativamente ambos enfoques en una tabla resumen:
     - **Opción 1 — Conservar outliers clínicos:** mantener las 442 observaciones originales preservando variabilidad clínica real (evaluando luego su influencia con distancia de Cook en Fase 2).
     - **Opción 2 — Winsorización por límites IQR (capping):** transformar cada observación mediante:
       $$\tilde{x}_i = \min\big(\max(x_i, L),\, U\big)$$
       sin eliminar filas ni reducir $n = 442$.
   - Medir y explicar cómo cambian la media, desviación estándar, asimetría y correlaciones de Pearson/Spearman con `target` entre ambas opciones.
   - Emitir una **recomendación justificada** (en Markdown) sobre qué opción conviene priorizar como dataset principal y por qué.
3. **1.3 EDA univariado**
   - Estadísticos descriptivos (`describe().T`), **asimetría (skewness)** $\gamma_1 = \frac{\mathbb{E}[(X-\mu)^3]}{\sigma^3}$ y **curtosis (excess kurtosis)** $\gamma_2 = \frac{\mathbb{E}[(X-\mu)^4]}{\sigma^4} - 3$, explicando su impacto en supuestos de normalidad y sensibilidad de MCO.
   - Histogramas con curva KDE y *boxplots* para `target` y las 10 características médicas (`age`, `sex`, `bmi`, `bp`, `s1`–`s6`), interpretando colas, simetría y bimodalidad de `sex`.
4. **1.4 EDA bivariado y multivariado**
   - Matrices de correlación de **Pearson** $r = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}$ (dependencia lineal) y **Spearman** $\rho$ (dependencia monótona basada en rangos), explicando qué revela comparar ambas y visualizándolas con mapas de calor (`seaborn.heatmap`).
   - Gráficos de dispersión con línea de tendencia para las variables más correlacionadas con `target` (especialmente `bmi`, `s5`, `bp`, `s4`, `s3`).
   - Diagnóstico preliminar de multicolinealidad explicando y calculando el **VIF (Variance Inflation Factor)** con `statsmodels`:
     $$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
     donde $R_j^2$ es el coeficiente de determinación al regresar el predictor $X_j$ sobre los demás predictores, prestando especial atención al bloque de lípidos (`s1` colesterol total, `s2` LDL, `s3` HDL, `s4` ratio colesterol/HDL).
5. **1.5 Exportación y conclusiones accionables**
   - Crear la carpeta `data/` si no existe y exportar:
     - `data/diabetes_clean.csv` (dataset limpio siguiendo Opción 1).
     - `data/diabetes_winsorized.csv` (dataset winsorizado siguiendo Opción 2).
   - Cerrar el notebook con una sección Markdown detallada de hallazgos matemáticos/estadísticos clave para el modelado y la recomendación de outliers para el Checkpoint.

---

### Detalle del Checkpoint Humano Intermedio

Antes de iniciar la Fase 2, revisa en `1_regresion_lineal_diabetes.ipynb`:
- La tabla de outliers detectados por IQR y Z-score.
- La comparativa de correlaciones y distribuciones entre **Opción 1 (conservar)** y **Opción 2 (winsorizar)**.
- La recomendación final redactada por el agente.

Con base en esa evidencia, reemplaza el marcador `<ELEGIR_OPCION>` en el comando de la Fase 2 indicando si el modelo principal usará `data/diabetes_clean.csv` (Opción 1) o `data/diabetes_winsorized.csv` (Opción 2) — manteniendo en ambos casos la comparativa de sensibilidad frente a la otra versión.

---

### Detalle de la Fase 2 — Modelado e Interpretación Médica (`2_modelo_regresion_lineal_diabetes.ipynb`)

> **Requisitos transversales:**
> - **Rigor matemático:** documentar cada etapa con sus **fórmulas en LaTeX** y **explicaciones detalladas en Markdown** (formulación algebraica, sentido estadístico de cada prueba y lectura clínica de los resultados).
> - **Arquitectura modular (`src/`):** encapsular las funciones reutilizables de entrenamiento/validación cruzada, métricas, diagnóstico de supuestos (`statsmodels`) y gráficos de coeficientes/residuos en módulos bajo `src/` (p. ej. `src/modeling.py` y `src/visualization.py`) e importarlas en el notebook.

1. **2.1 Carga y partición de datos**
   - Cargar el CSV aprobado en el Checkpoint (`data/diabetes_clean.csv` o `data/diabetes_winsorized.csv`) y cargar también la versión complementaria para el análisis de sensibilidad.
   - Separar variables predictoras $X \in \mathbb{R}^{n \times p}$ y objetivo $y \in \mathbb{R}^{n}$ (`df['target']`).
   - Realizar `train_test_split(X, y, test_size=0.2, random_state=42)`, explicando por qué evaluar generalización fuera de muestra evita el sobreajuste optimista.
2. **2.2 Preprocesamiento sin data leakage y modelo base OLS (`scikit-learn`)**
   - Construir un `Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())])` ajustado **exclusivamente sobre train**:
     $$z_{ij} = \frac{x_{ij} - \mu_{j,\text{train}}}{\sigma_{j,\text{train}}}$$
     explicando por qué estandarizar dentro del `Pipeline` evita *data leakage* y vuelve directamente comparables las magnitudes de $\hat{\beta}_j$ (cambio en `target` por cada aumento de $1\sigma$ en el predictor $j$).
   - Formular el problema de **Mínimos Cuadrados Ordinarios (OLS)** y sus ecuaciones normales:
     $$\min_{\beta} \|y - X\beta\|_2^2 \implies \hat{\beta}_{\text{OLS}} = (X^\top X)^{-1} X^\top y, \qquad \text{Var}(\hat{\beta}_{\text{OLS}}) = \sigma^2 (X^\top X)^{-1}$$
     explicando cómo la multicolinealidad hace que $X^\top X$ esté mal condicionada e infla $\text{Var}(\hat{\beta}_{\text{OLS}})$.
3. **2.3 Evaluación predictiva**
   - Explicar e implementar las métricas de desempeño en entrenamiento, prueba y validación cruzada **5-Fold CV** (`cross_validate`):
     $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}, \qquad \text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|, \qquad R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$$
     explicando la diferencia de penalización cuadrática (RMSE) vs. lineal (MAE) y la varianza explicada ($R^2$).
   - Graficar **Valores Reales vs. Valores Predichos** con línea de identidad $y = \hat{y}$.
4. **2.4 Inferencia estadística y diagnóstico de supuestos (`statsmodels.OLS`)**
   - Ajustar `sm.OLS(y_train, sm.add_constant(X_train_scaled))` detallando:
     - Estadístico $t_j = \frac{\hat{\beta}_j}{\text{SE}(\hat{\beta}_j)}$, **valores $p$**, **intervalos de confianza al 95%** $\hat{\beta}_j \pm t_{\alpha/2,\, n-p-1}\,\text{SE}(\hat{\beta}_j)$ y **$R^2$ ajustado**:
       $$R^2_{\text{adj}} = 1 - (1 - R^2)\frac{n - 1}{n - p - 1}$$
   - Validar e interpretar formalmente los supuestos clásicos de Gauss-Markov y normalidad de residuos ($e_i = y_i - \hat{y}_i$):
     - **Linealidad y homocedasticidad ($\text{Var}(e_i \mid X) = \sigma^2$):** gráfico de residuos vs. valores predichos + prueba de **Breusch-Pagan** ($H_0$: homocedasticidad).
     - **Normalidad de residuos ($e_i \sim \mathcal{N}(0, \sigma^2)$):** histograma/KDE de residuos + Q-Q plot + prueba de **Shapiro-Wilk** ($H_0$: normalidad).
     - **Independencia de errores:** estadístico de **Durbin-Watson** ($DW \approx 2$ indica ausencia de autocorrelación).
     - **Multicolinealidad:** tabla de **VIF** ($\text{VIF}_j = \frac{1}{1 - R_j^2}$) sobre los predictores.
     - **Puntos influyentes:** cálculo y gráfico de la **distancia de Cook** $D_i = \frac{e_i^2}{p\,\text{MSE}}\frac{h_{ii}}{(1 - h_{ii})^2}$ (`OLSInfluence`), explicando el rol del residuo y del *leverage* $h_{ii}$.
5. **2.5 Comparativa con regularización (`RidgeCV` y `LassoCV`)**
   - Entrenar `Pipeline` con `StandardScaler` + `RidgeCV` y `Pipeline` con `StandardScaler` + `LassoCV` (con validación cruzada sobre train), formulando e interpretando sus funciones objetivo:
     - **Ridge (L2):** $\min_{\beta} \|y - X\beta\|_2^2 + \alpha \|\beta\|_2^2 \implies \hat{\beta}_{\text{Ridge}} = (X^\top X + \alpha I)^{-1} X^\top y$ (estabiliza la inversión de $X^\top X$ y reparte peso entre predictores correlacionados).
     - **Lasso (L1):** $\min_{\beta} \frac{1}{2n}\|y - X\beta\|_2^2 + \alpha \|\beta\|_1$ (promueve esparsidad y selección automática de variables).
   - Presentar una tabla comparativa unificada (OLS vs. Ridge vs. Lasso) con RMSE, MAE, $R^2$ (test y CV) y magnitudes de coeficientes.
6. **2.6 Análisis de sensibilidad a outliers**
   - Comparar las métricas (RMSE, MAE, $R^2$ en test/CV) y la estabilidad de los coeficientes $\hat{\beta}_j$ del modelo principal frente al dataset alternativo (Opción 1 vs Opción 2) y frente a la exclusión de puntos con alta distancia de Cook.
7. **2.7 Interpretación médica y respuesta al objetivo del profesor**
   - Graficar los coeficientes estandarizados con sus intervalos de confianza del 95% (destacando variables estadísticamente significativas con $p < 0.05$).
   - Elaborar un **ranking médico** explicando en unidades de desviación estándar ($\pm 1\sigma$) qué factores aumentan o reducen más la progresión de la diabetes al cabo de un año (`bmi`, `s5` triglicéridos, `bp` presión arterial, `sex`, `s1`–`s4`, etc.).
   - Explicar matemática y clínicamente por qué variables altamente correlacionadas en el bloque lipídico (`s1`, `s2`, `s3`, `s4`) pueden mostrar cambios de signo o altos valores $p$ en OLS debido a la inflación de varianza en $(X^\top X)^{-1}$, y cómo Ridge/Lasso aclaran su aporte.
   - Cerrar con conclusiones claras, respuesta directa al objetivo del profesor y limitaciones del modelo lineal sobre este conjunto de datos.

---

## 4. Comandos y Prompts Listos para Ejecutar

### Resumen de modelos, profundidad de pensamiento y modo Orquestador

En Google Antigravity puedes elegir entre **modelos individuales** (con control manual de profundidad de pensamiento: `Low`, `Medium`, `High` o `XHigh`) y el **modo Orquestador** (que combina un modelo *frontier* como **Gemini 4 Carbon** o **Gemini 4 Neon** para planificar y verificar, junto con **Gemini 4 Hydrogen** para ejecutar código y pruebas con mayor rapidez y menor consumo de cuota):

- **Nota clave sobre Orquestador vs. profundidad manual:** el modo **Orquestador** gestiona la profundidad de pensamiento automáticamente (no permite fijar manualmente `XHigh`). Cuando quieras forzar el **máximo nivel de razonamiento (`XHigh`)** en cada microdecisión matemática y estadística, selecciona el **modelo individual más alto** directamente.

| Etapa / Comando | Modelo recomendado | Profundidad de pensamiento | ¿Conviene modo Orquestador? |
| :--- | :--- | :--- | :--- |
| **Fase 1 (`Comando 1 — /plan`)** | **Modo Orquestador** *(preferido)* o **Gemini 4 Neon / Carbon** | Automática en Orquestador (`High` si usas modelo individual) | **Sí.** Combina diseño modular en `src/`, múltiples gráficas de EDA y ejecución en `nbconvert`. |
| **Checkpoint Humano** | **Gemini 4 Neon / Carbon** | `Medium` o `High` | **No.** Es lectura y criterio metodológico sin edición masiva de archivos. |
| **Fase 2 Principal (`Comando 2A — /boost`)** | **Gemini 4 Carbon / Neon** *(modelo individual más alto)* | **`XHigh`** *(máxima)* | **No (preferir individual en `XHigh`).** Concentra el mayor rigor matemático (OLS matricial, `statsmodels`, supuestos, `s1`–`s4`, Ridge/Lasso e interpretación médica). |
| **Fase 2 Alternativa (`Comando 2B — /plan`)** | **Modo Orquestador** *(preferido)* o **Gemini 4 Neon / Carbon** | Automática en Orquestador (`High` si usas modelo individual) | **Sí.** El planificador diseña `src/modeling.py` y las fórmulas, y `Hydrogen` agiliza implementación y pruebas. |

---

### Comando 1 — Fase 1: Limpieza, Comparativa de Outliers y EDA (`/plan`)

**Configuración recomendada en Antigravity:**
- **Modelo:** **Modo Orquestador** *(alternativa individual: Gemini 4 Neon o Carbon)*.
- **Profundidad de pensamiento:** Automática en Orquestador *(o `High` en modelo individual; no hace falta `XHigh` salvo que quieras máxima profundización en la recomendación de outliers)*.
- **¿Usar modo Orquestador?** **Sí.** Vale mucho la pena porque combina planificación modular (`src/data_prep.py`, `src/visualization.py`), generación de múltiples celdas/gráficos de EDA y verificación con `nbconvert`.

Copia y pega este comando en el chat de Antigravity:

```text
/plan Ejecuta la Fase 1 de @PLAN_EJECUCION.md siguiendo las reglas de @AGENTS.md para completar la limpieza de datos y el EDA en @1_regresion_lineal_diabetes.ipynb usando el entorno virtual mlrl (mlrl/bin/python). Extrae la lógica reutilizable (auditoría, detección/winsorización de outliers, VIF y gráficos EDA) a módulos limpios en src/ (p. ej. src/data_prep.py y src/visualization.py) e impórtalos en el notebook. Ten en cuenta que entiendo bien las matemáticas, así que acompaña cada paso del notebook con sus fórmulas matemáticas en LaTeX y explicaciones detalladas en Markdown (intuición matemática, por qué se aplica cada técnica/prueba y cómo interpretar los resultados obtenidos). Respeta intacta la celda inicial con load_diabetes() y agrega secciones claras en español: (1) auditoría de calidad (dimensiones, info, nulos, duplicados, fórmula L2 de escalado en load_diabetes y valores de sex); (2) detección de outliers con IQR (1.5x) y Z-score (|z|>3) comparando cuantitativamente Opción 1 (conservar outliers clínicos) vs Opción 2 (winsorización por límites IQR con fórmula de capping) en estadísticos y correlaciones con target, cerrando con una recomendación justificada para que yo elija antes de modelar; (3) EDA univariado (describe, asimetría, curtosis, histogramas+KDE y boxplots); (4) EDA bivariado y multivariado (heatmaps y fórmulas de Pearson y Spearman, scatterplots con línea de tendencia de las variables más correlacionadas vs target, y tabla VIF con statsmodels); (5) exportación a data/diabetes_clean.csv (Opción 1) y data/diabetes_winsorized.csv (Opción 2), más conclusiones accionables. Verifica al final que src/ importe y el notebook ejecute completo sin errores usando mlrl/bin/python.
```

---

### Checkpoint Humano — Antes de lanzar la Fase 2

**Configuración recomendada en Antigravity:**
- **Modelo:** **Gemini 4 Neon** o **Gemini 4 Carbon** *(individual)*.
- **Profundidad de pensamiento:** `Medium` o `High`.
- **¿Usar modo Orquestador?** **No.** Aquí solo conversas y revisas la comparativa de outliers (sin edición multiarchivo), por lo que el cambio dinámico de Orquestador no aporta ventaja.

Cuando termine la Fase 1, revisa la recomendación sobre outliers en `1_regresion_lineal_diabetes.ipynb`. Luego copia **uno** de los dos comandos siguientes y sustituye `[Opción 1: data/diabetes_clean.csv | Opción 2: data/diabetes_winsorized.csv]` por tu decisión final.

---

### Comando 2A — Fase 2 Principal: Modelado y Análisis Médico (`/boost`)

**Configuración recomendada en Antigravity:**
- **Modelo:** **Gemini 4 Carbon** o **Gemini 4 Neon** *(modelo individual más alto disponible en tu plan)*.
- **Profundidad de pensamiento:** **`XHigh`** *(sí conviene usar el nivel más alto)*.
- **¿Usar modo Orquestador?** **No (usa modelo individual en `XHigh`).** Como `/boost` ya coordina razonamiento profundo y verificación estricta para fórmulas OLS, pruebas de supuestos (`statsmodels`), multicolinealidad `s1`–`s4`, Ridge/Lasso e interpretación clínica, conviene mantener control manual en `XHigh` de principio a fin.

```text
/boost Ejecuta la Fase 2 de @PLAN_EJECUCION.md siguiendo las reglas de @AGENTS.md para crear el nuevo notebook 2_modelo_regresion_lineal_diabetes.ipynb usando el entorno virtual mlrl (mlrl/bin/python) y cumplir el objetivo académico: "El objetivo es construir un modelo de regresión lineal que prediga la progresión de la diabetes un año después, utilizando características médicas como entrada. Este modelo permitirá analizar cómo los factores médicos impactan en la progresión de la enfermedad." Extrae la lógica reutilizable de modelado, métricas, pruebas de supuestos y gráficos a módulos limpios en src/ (p. ej. src/modeling.py y src/visualization.py) e impórtalos en el notebook. Ten en cuenta que entiendo bien las matemáticas, así que acompaña cada paso del notebook con sus fórmulas matemáticas en LaTeX y explicaciones detalladas en Markdown (intuición matemática, por qué se aplica cada técnica/prueba y cómo interpretar los resultados obtenidos). Usa como dataset principal [Opción 1: data/diabetes_clean.csv | Opción 2: data/diabetes_winsorized.csv] y utiliza el archivo alternativo para el análisis de sensibilidad a outliers. Incluye: (1) carga y split train/test (80/20, random_state=42); (2) Pipeline sin data leakage con StandardScaler y LinearRegression (ecuaciones normales OLS, RMSE, MAE, R² en train, test y 5-Fold CV + gráfico Real vs Predicho); (3) ajuste OLS con statsmodels para obtener coeficientes estandarizados, errores estándar, p-values, IC 95%, R² ajustado, VIF y verificación completa de supuestos (residuos vs predichos, Breusch-Pagan, Q-Q plot, Shapiro-Wilk, Durbin-Watson y distancia de Cook); (4) comparativa con RidgeCV y LassoCV en Pipeline (con sus funciones objetivo L2/L1) para evaluar estabilidad ante multicolinealidad de lípidos (s1-s4); (5) análisis de sensibilidad comparando Opción 1 vs Opción 2 y puntos influyentes; (6) gráfico de coeficientes con IC 95% e interpretación médica detallada en español respondiendo cómo cada factor impacta la progresión de la diabetes y explicando limitaciones. Verifica que src/ y todas las celdas del notebook ejecuten sin errores en mlrl.
```

### Comando 2B — Fase 2 Alternativa (`/plan`, más ágil)

**Configuración recomendada en Antigravity:**
- **Modelo:** **Modo Orquestador** *(alternativa individual: Gemini 4 Neon o Carbon)*.
- **Profundidad de pensamiento:** Automática en Orquestador *(o `High` / `XHigh` si usas modelo individual)*.
- **¿Usar modo Orquestador?** **Sí.** Es el escenario ideal si prefieres agilidad y ahorro de cuota: el modelo *frontier* diseña el plan matemático y de supuestos en `/plan`, mientras `Hydrogen` implementa `src/modeling.py`, gráficos y pruebas en `mlrl`.

```text
/plan Ejecuta la Fase 2 de @PLAN_EJECUCION.md siguiendo las reglas de @AGENTS.md para crear el notebook 2_modelo_regresion_lineal_diabetes.ipynb en el entorno virtual mlrl (mlrl/bin/python) y alcanzar el objetivo: "El objetivo es construir un modelo de regresión lineal que prediga la progresión de la diabetes un año después, utilizando características médicas como entrada. Este modelo permitirá analizar cómo los factores médicos impactan en la progresión de la enfermedad." Extrae funciones reutilizables de modelado, evaluación, supuestos y gráficos a módulos en src/ (p. ej. src/modeling.py y src/visualization.py) e impórtalas en el notebook. Ten en cuenta que entiendo bien las matemáticas, así que acompaña cada paso del notebook con sus fórmulas matemáticas en LaTeX y explicaciones detalladas en Markdown (intuición matemática, por qué se aplica cada técnica/prueba y cómo interpretar los resultados obtenidos). Toma como dataset principal [Opción 1: data/diabetes_clean.csv | Opción 2: data/diabetes_winsorized.csv] y el otro CSV para sensibilidad. Implementa: split 80/20 (random_state=42), Pipeline con StandardScaler + LinearRegression (ecuaciones OLS, RMSE, MAE, R² en train/test/5-Fold CV y gráfico Real vs Predicho), OLS en statsmodels (p-values, IC 95%, R² ajustado, VIF, Breusch-Pagan, Shapiro-Wilk, Q-Q plot, Durbin-Watson y distancia de Cook), comparativa con RidgeCV y LassoCV (funciones objetivo L2/L1), sensibilidad a outliers, gráfico de coeficientes con IC 95% y conclusiones médicas detalladas en español. Verifica ejecución completa de src/ y del notebook sin errores en mlrl.
```

---

## 5. Verificación Técnica y Checklist de Entrega Académica

### Comandos de verificación técnica (en la terminal del proyecto)

```bash
# 1. Ejecutar y guardar salidas del Notebook 1 con el entorno mlrl
mlrl/bin/jupyter nbconvert --to notebook --execute --inplace 1_regresion_lineal_diabetes.ipynb

# 2. Ejecutar y guardar salidas del Notebook 2 con el entorno mlrl
mlrl/bin/jupyter nbconvert --to notebook --execute --inplace 2_modelo_regresion_lineal_diabetes.ipynb

# 3. Verificar que ambos CSV existen y tienen el formato esperado (442 filas x 11 columnas)
mlrl/bin/python -c "import pandas as pd; print('clean:', pd.read_csv('data/diabetes_clean.csv').shape); print('wins:', pd.read_csv('data/diabetes_winsorized.csv').shape)"
```

*(Nota: si al ejecutar `jupyter nbconvert` en entornos restringidos aparece un aviso de directorio temporal de Matplotlib/Jupyter, puedes definir `MPLCONFIGDIR=/tmp/matplotlib JUPYTER_DATA_DIR=/tmp/jupyter` antes del comando).*

### Checklist de entrega académica

- [ ] **Entorno y reglas:** `mlrl` activo con todas las librerías de `requirements.txt` más `seaborn`, `statsmodels`, `scipy`, `ipykernel` e `ipywidgets`, y trabajo alineado con `AGENTS.md`.
- [ ] **Arquitectura modular (`src/`):** funciones reutilizables extraídas a módulos en `src/` con *type hints* y *docstrings* en español, importadas limpiamente desde ambos notebooks.
- [ ] **Notebook 1 (`1_regresion_lineal_diabetes.ipynb`):** celda inicial preservada, auditoría completa (sin nulos/duplicados), comparativa cuantitativa de outliers (Opción 1 vs Opción 2) y recomendación clara.
- [ ] **EDA visual y estadístico:** distribuciones (histogramas + KDE, boxplots), correlaciones Pearson/Spearman, scatterplots vs. `target` y VIF preliminar calculado.
- [ ] **Datos exportados y Checkpoint resuelto:** `data/diabetes_clean.csv` y `data/diabetes_winsorized.csv` generados (442 × 11) y criterio de outliers seleccionado explícitamente.
- [ ] **Notebook 2 (`2_modelo_regresion_lineal_diabetes.ipynb`):** partición 80/20 reproducible (`random_state=42`) y `Pipeline` con `StandardScaler` sin data leakage.
- [ ] **Métricas y diagnósticos:** RMSE, MAE y $R^2$ (train, test y 5-Fold CV), tabla OLS de `statsmodels` ($p$-values, IC 95%, $R^2$ ajustado), VIF y supuestos (linealidad, homocedasticidad, normalidad, Durbin-Watson y distancia de Cook).
- [ ] **Regularización y sensibilidad:** comparativa OLS vs. `RidgeCV` vs. `LassoCV`, y comparación de estabilidad entre Opción 1 y Opción 2 de outliers.
- [ ] **Respuesta al objetivo del profesor:** interpretación clínica clara en español de los factores médicos que más impactan la progresión de la diabetes al año, explicación de la multicolinealidad en lípidos (`s1`–`s4`) y limitaciones del modelo.
- [ ] **Rigor matemático y didáctico:** ambos notebooks incluyen fórmulas formales en LaTeX y explicaciones detalladas paso a paso en Markdown para cada transformación, métrica, prueba de hipótesis y comparación de modelos.
- [ ] **Reproducibilidad:** ambos notebooks ejecutados de principio a fin con sus celdas y gráficos guardados sin errores usando el kernel **Python (mlrl)**.
