# ⚽ Cebollitas FC — Ecosistema de Machine Learning en Producción (Python → ONNX → .NET 11)

Repositorio técnico de grado de producción que consolida, valida y despliega los modelos analíticos desarrollados a lo largo de las **20/20 clases del curso de Machine Learning aplicado a Cebollitas FC**.

El sistema implementa una arquitectura híbrida de **entrenamiento e investigación reproducible en Python (`scikit-learn` + `skl2onnx`)** e **inferencia de baja latencia en tiempo real en `.NET 11` (`Microsoft.ML.OnnxRuntime`)**, garantizando **paridad numérica estricta** mediante *fixtures* JSON y pruebas automatizadas en **xUnit**.

---

## 📑 Tabla de Contenidos

1. [Fundamento Conceptual: Laboratorio, Plano y Línea de Ensamblaje](#1-fundamento-conceptual-laboratorio-plano-y-línea-de-ensamblaje)
2. [Arquitectura de los Tres Pilares](#2-arquitectura-de-los-tres-pilares)
3. [Trazabilidad Completa de Conceptos Técnicos (20/20 Clases)](#3-trazabilidad-completa-de-conceptos-técnicos-2020-clases)
4. [Fundamentos Matemáticos y Métricas de Evaluación](#4-fundamentos-matemáticos-y-métricas-de-evaluación)
5. [Ingeniería de Datos y Prevención de Fuga (Data Leakage)](#5-ingeniería-de-datos-y-prevención-de-fuga-data-leakage)
6. [Frontera de Preprocesamiento y Exportación ONNX](#6-frontera-de-preprocesamiento-y-exportación-onnx)
7. [Contrato de Paridad Numérica (Python ↔ .NET 11)](#7-contrato-de-paridad-numérica-python--net-11)
8. [Estructura del Repositorio](#8-estructura-del-repositorio)
9. [Guía de Ejecución Rápida (macOS ARM64 / Windows)](#9-guía-de-ejecución-rápida-macos-arm64--windows)
10. [Nota sobre Deep Learning (PyTorch — Clase 19)](#10-nota-sobre-deep-learning-pytorch--clase-19)

---

## 1. Fundamento Conceptual: Laboratorio, Plano y Línea de Ensamblaje

La relación entre este ecosistema híbrido (**Python + ONNX + .NET**) y la **manufactura moderna** es la base conceptual de MLOps en producción. Así como una planta industrial no experimenta con matraces en la línea de montaje ni detiene la fábrica para probar una fórmula, este repositorio separa la libertad científica de la ejecución determinista:

* **Laboratorio de I+D (`ml/scripts/export_onnx.py`):** entrena y valida `DecisionTreeRegressor` (`TimeSeriesSplit` vs. `DummyRegressor`), `Pipeline(StandardScaler + KMeans)` y `Pipeline(TfidfVectorizer + LogisticRegression)` con deduplicación y `GroupShuffleSplit` frente a `DummyClassifier`.
* **Plano técnico universal (`ml/models/*.onnx`):** congela pesos y transformaciones matemáticas (incluyendo `zipmap: False` en clasificación) en un grafo interoperable, desacoplado de Python para eliminar la reescritura manual de preprocesamiento.
* **Línea de ensamblaje (`src/Cebollitas.ML.Core` y `Console` en `net11.0`):** ejecuta `InferenceSession` y `DenseTensor<T>` sobre el SDK fijado en `global.json` y `Directory.Build.props`, ofreciendo inferencia tipada y de baja latencia.
* **Control de calidad / QA (`tests/Cebollitas.ML.Tests/ParityTests.cs`):** contrasta `y_onnx` contra `y_sklearn` usando `ml/fixtures/*.json` (`atol`/`rtol` en regresión; coincidencia exacta en clústeres y etiquetas), exigiendo la existencia previa de los artefactos.

> **Crítica al despliegue tradicional de ML:** servir notebooks de Jupyter directamente en producción o duplicar manualmente `StandardScaler`/`TfidfVectorizer` en C# genera sistemas frágiles y deriva silenciosa entre entrenamiento e inferencia. Centralizar el contrato en `.onnx` y exigir pruebas automatizadas de paridad acota esa frontera con rigor de ingeniería.

---

## 2. Arquitectura de los Tres Pilares

El ecosistema desacopla los notebooks interactivos de exploración (`ipywidgets`, visualizaciones estáticas) y el procesamiento NLP dependiente de Python (`spaCy`/`NLTK`), exponiendo únicamente tres grafos **ONNX** independientes (`opset 17`):

```text
┌───────────────────────────┐      ┌──────────────────────────┐      ┌──────────────────────────────┐
│   Investigación (Python)  │      │   Contrato Intermedio    │      │    Producción (.NET 11)      │
│  scikit-learn + skl2onnx  │ ───► │  .onnx + *_fixture.json  │ ───► │ Microsoft.ML.OnnxRuntime     │
│  TimeSeriesSplit / Group  │      │  X_sample, y_sklearn,    │      │ OnnxInferenceService (C#)    │
│  Dummy Baselines          │      │  y_onnx, atol / rtol     │      │ ParityTests (xUnit)          │
└───────────────────────────┘      └──────────────────────────┘      └──────────────────────────────┘
```

| Pilar | Artefacto ONNX | Dataset Base | Pipeline / Modelo Principal | Baseline Obligatorio | Estrategia de Validación |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Predicción de Partidos** | `partidos_diferencia_goles.onnx` | `partidos_cebollitas.csv` (100 registros) | `DecisionTreeRegressor` (`max_depth=5`) | `DummyRegressor(strategy="mean")` | `TimeSeriesSplit` (orden cronológico estricto) |
| **2. Scouting de Jugadores** | `scouting_jugadores.onnx` | `jugadores_cebollitas.csv` (60 registros) | `StandardScaler` + `KMeans(n_clusters=3)` (con soporte `PCA`) | N/A (No supervisado) | Inercia / Coeficiente de Silueta + Manifiesto externo |
| **3. Sentimiento de Fans** | `sentimientos_fans.onnx` | `comentarios_deportivos.csv` (200 filas / **30 únicos**) | `TfidfVectorizer` + `LogisticRegression` (`zipmap: False`) | `DummyClassifier(strategy="most_frequent")` | Deduplicación por `comentario` + `GroupShuffleSplit` |

---

## 3. Trazabilidad Completa de Conceptos Técnicos (20/20 Clases)

| Bloque | Conceptos Técnicos Aplicados | Implementación en el Repositorio |
| :--- | :--- | :--- |
| **Fundamentos y EDA** | Aprendizaje supervisado vs. no supervisado, inspección de distribuciones, detección de valores faltantes, duplicados y *outliers*. | Diagnóstico de `comentarios_deportivos.csv` (170 duplicados detectados) y análisis de `partidos_cebollitas.csv`. |
| **Preprocesamiento y Escalamiento** | Estandarización Z-score (`StandardScaler`), `ColumnTransformer`, encapsulamiento en `Pipeline` para evitar contaminación estadística entre *train* y *test*. | Integrado en `export_scouting()` dentro de `ml/scripts/export_onnx.py` previo a `KMeans`. |
| **Regresión Supervisada** | `LinearRegression`, `Ridge` (regularización L2), `DecisionTreeRegressor`, compromiso sesgo-varianza (*bias-variance tradeoff*), hiperparámetro `max_depth`. | `DecisionTreeRegressor(max_depth=5)` validado contra `DummyRegressor`. |
| **Validación Temporal** | Prohibición de `train_test_split` aleatorio en series de tiempo; uso de `TimeSeriesSplit` para evitar *look-ahead bias*. | `tscv = TimeSeriesSplit(n_splits=5)` en `export_partidos()`. |
| **Clustering y Reducción de Dimensionalidad** | `KMeans` (`n_init=10`), inicialización determinista (`random_state=42`), proyección `PCA` para visualización/compresión, interpretación de centroides y roles tácticos. | `Pipeline([("scaler", StandardScaler()), ("kmeans", KMeans(...))])` exportado a `scouting_jugadores.onnx`. |
| **NLP y Clasificación de Texto** | Normalización offline, vectorización **TF-IDF** (`TfidfVectorizer`), clasificación lineal probabilística (`LogisticRegression`), desactivación de `zipmap` para compatibilidad con tensores en ONNX Runtime. | `export_sentimientos()` en `export_onnx.py` + `PredictSentiment(string[])` en `OnnxInferenceService.cs`. |
| **Evaluación y Baselines** | Comparación obligatoria contra modelos nulos (`DummyRegressor`, `DummyClassifier`), `MAE`, $R^2$, `Accuracy`, prevención de sobreajuste en datasets pequeños. | Impresión de métricas *Dummy vs. Modelo* durante la exportación y aserciones de paridad. |
| **MLOps y Despliegue** | Serialización interoperable **ONNX (`opset 17`)**, pruebas de regresión numérica con *fixtures*, aislamiento de entornos (`.venv`, `global.json`, `Directory.Build.props`). | Solución `Cebollitas.ML.sln` en `.NET 11` con `ParityTests.cs`. |

---

## 4. Fundamentos Matemáticos y Métricas de Evaluación

### A. Estandarización Z-score (`StandardScaler`)

Indispensable antes de `KMeans` y `PCA` porque ambos algoritmos operan sobre distancias euclidianas y varianzas; sin escalamiento, `pases_completados` ($[100, 900]$) dominaría sobre `goles` ($[0, 20]$):

$$
z = \frac{x - \mu}{\sigma}
$$

### B. Regresión: Error Absoluto Medio (MAE) y Coeficiente de Determinación ($R^2$)

Para **Predicción de Partidos**, evaluamos tanto el error en unidades reales de goles como la varianza explicada frente al *baseline*:

$$
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert \qquad\qquad R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}
$$

### C. Ponderación TF-IDF (`TfidfVectorizer`)

Transforma cada comentario deportivo en un vector disperso ponderado por la frecuencia del término $t$ en el documento $d$ y su rareza en el corpus $D$:

$$
\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \ln\left(\frac{1 + \lvert D \rvert}{1 + \text{DF}(t)}\right) + 1
$$

### D. Tolerancia de Paridad Numérica (Python ↔ .NET 11)

Cualquier modelo `.onnx` exportado debe satisfacer la desigualdad de tolerancia combinada absoluta/relativa contra la predicción original de `scikit-learn`:

$$
\lvert y_{\text{sklearn}} - y_{\text{onnx}} \rvert \le \text{atol} + \text{rtol} \cdot \lvert y_{\text{sklearn}} \rvert
$$

---

## 5. Ingeniería de Datos y Prevención de Fuga (Data Leakage)

1. **Temporalidad en Partidos (`partidos_cebollitas.csv`):**
   * Un `train_test_split` aleatorio permitiría entrenar con partidos futuros para predecir partidos pasados.
   * **Regla aplicada:** validación estricta con `TimeSeriesSplit(n_splits=5)`.
2. **Duplicación en Sentimientos (`comentarios_deportivos.csv`):**
   * El dataset original contiene **200 filas pero solo 30 comentarios únicos** (170 repeticiones exactas). Sin deduplicación, los mismos textos caerían en *train* y *test*, inflando artificialmente el *accuracy*.
   * **Regla aplicada:** `df_comentarios.drop_duplicates(subset=["comentario"])` y partición mediante `GroupShuffleSplit(groups=X_text)`.
3. **Aislamiento de Estadísticos de Escalamiento:**
   * `StandardScaler` se ajusta únicamente dentro del `Pipeline`, garantizando que en inferencia `.NET` se apliquen exactamente la media $\mu$ y desviación estándar $\sigma$ del entrenamiento.

---

## 6. Frontera de Preprocesamiento y Exportación ONNX

* **Qué SÍ vive dentro del grafo `.onnx`:**
  * Transformaciones numéricas vectoriales (`StandardScaler`, `KMeans`, `DecisionTreeRegressor`).
  * Vectorización de texto estándar (`TfidfVectorizer` con `lowercase=True`) y `LogisticRegression` con `options={"zipmap": False}` para emitir tensores nativos en lugar de diccionarios de Python.
* **Qué se mantiene FUERA del grafo `.onnx`:**
  * Librerías de NLP dependientes de CPython (`spaCy`, `NLTK`) para lematización o *stemming* complejo.
  * Controles interactivos de notebooks (`ipywidgets`).
  * Mapeos de negocio o etiquetas tácticas (`cluster_id → rol`).

---

## 7. Contrato de Paridad Numérica (Python ↔ .NET 11)

La suite **`tests/Cebollitas.ML.Tests/ParityTests.cs`** utiliza **xUnit** para validar los artefactos exportados. **No se permiten falsos verdes:** cada prueba exige la existencia real del archivo `.onnx` y su fixture JSON mediante `Assert.True(File.Exists(...))`.

| Prueba xUnit | Artefacto Validado | Criterio de Aprobación |
| :--- | :--- | :--- |
| `Partidos_Matches_Sklearn_Fixture` | `partidos_diferencia_goles.onnx` | $\text{atol} = 10^{-4}$, $\text{rtol} = 10^{-4}$ sobre `float[]` |
| `Scouting_Matches_Sklearn_Fixture` | `scouting_jugadores.onnx` | Igualdad exacta de etiquetas de clúster (`long[]`) |
| `Sentimientos_Matches_Sklearn_Fixture` | `sentimientos_fans.onnx` | Igualdad exacta de clase predicha (`string[]`) |

---

## 8. Estructura del Repositorio

```text
cebollitas_fc_ml/
├── Cebollitas.ML.sln                 # Solución .NET 11
├── global.json                       # Fija SDK 11.0.0 (rollForward: latestFeature)
├── Directory.Build.props             # Fuerza TargetFramework net11.0 globalmente
├── .gitignore                        # Excluye bin/, obj/, .venv/ y cachés
├── README.md                         # Documentación técnica completa
├── ml/
│   ├── requirements.txt              # numpy, pandas, scikit-learn, skl2onnx, onnxruntime
│   ├── data/
│   │   ├── partidos_cebollitas.csv
│   │   ├── jugadores_cebollitas.csv
│   │   └── comentarios_deportivos.csv
│   ├── models/                       # Artefactos compilados (*.onnx)
│   ├── fixtures/                     # Vectores de paridad (*_fixture.json)
│   └── scripts/
│       └── export_onnx.py            # Entrenamiento, validación y exportación ONNX
├── src/
│   ├── Cebollitas.ML.Core/
│   │   ├── Cebollitas.ML.Core.csproj
│   │   └── OnnxInferenceService.cs   # Wrapper IDisposable sobre InferenceSession
│   └── Cebollitas.ML.Console/
│       ├── Cebollitas.ML.Console.csproj
│       └── Program.cs                # Smoke test de inferencia de los 3 pilares
└── tests/
    └── Cebollitas.ML.Tests/
        ├── Cebollitas.ML.Tests.csproj
        └── ParityTests.cs            # Suite xUnit de paridad numérica
```

---

## 9. Guía de Ejecución Rápida (macOS ARM64 / Windows)

### Paso 1: Entrenar, validar y exportar modelos ONNX (Python)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r ml/requirements.txt
python ml/scripts/export_onnx.py
```

### Paso 2: Ejecutar pruebas de paridad y consola (.NET 11)

```bash
dotnet --version
dotnet test Cebollitas.ML.sln
dotnet run --project src/Cebollitas.ML.Console/Cebollitas.ML.Console.csproj
```

---

## 10. Nota sobre Deep Learning (PyTorch — Clase 19)

Las arquitecturas de redes neuronales trabajadas en la **Clase 19** (`ModuleList` + función de pérdida `BCEWithLogitsLoss`) se mantienen aisladas en una línea experimental aparte (`research/pytorch_experiments/`). Con datasets tabulares pequeños ($n \le 100$ partidos o $n = 30$ textos únicos), los modelos clásicos regularizados (`DecisionTreeRegressor`, `LogisticRegression`, `KMeans`) ofrecen mejor interpretabilidad, menor varianza y menor costo de inferencia en producción que una red neuronal profunda.
