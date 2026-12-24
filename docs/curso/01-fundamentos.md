# Módulo 1 · Fundamentos (clases 1–4)

## Clase 1 · Tres maneras de aprender
**La idea.** Una máquina puede aprender de ejemplos con respuesta conocida (supervisado), descubrir estructura sin respuestas (no supervisado) o aprender por ensayo, error y recompensa (refuerzo). Elegir el enfoque es elegir la pregunta.

**La matemática.**
- Supervisado: estimar `p(y | x)` o una función `f(x) ≈ E[y | x]`, minimizando un riesgo empírico `(1/n) Σ ℓ(f(xᵢ), yᵢ)`.
- No supervisado: describir la estructura de `p(x)`: grupos, direcciones de máxima varianza, densidad.
- Refuerzo: elegir acciones `aₜ` que maximicen la recompensa esperada `E[Σ γᵗ rₜ]`. El caso más simple es el *bandido multibrazo*: cada "brazo" (por ejemplo, qué categoría mostrar en la portada de Musa) tiene una recompensa media desconocida, y hay que equilibrar explorar con explotar (ε-greedy, UCB, muestreo de Thompson).

**En nuestros datos** (`dotnet run -- 1`): el ticket de un pedido de Musa es una regresión; la cancelación de un pedido y la categoría de un producto según su texto son clasificaciones; los segmentos de clientes son clustering; ver 7 rasgos de compra en un plano es reducción de dimensionalidad.

## Clase 2 · Qué modelo supervisado y por qué
**La idea.** Cada algoritmo trae una apuesta sobre cómo es el mundo (su *sesgo inductivo*). No hay uno mejor en abstracto.

**La matemática que decide.** Minimizar una pérdida equivale a suponer una distribución del ruido (máxima verosimilitud):

| Supuesto sobre y \| x | Pérdida | Predice | ML.NET |
|---|---|---|---|
| Gaussiano | MSE | la media | `Regression.Trainers.Sdca` |
| Laplace | MAE | la mediana | (LightGBM con objetivo L1) |
| Poisson (conteos: goles) | −log-verosimilitud Poisson | la tasa | `LbfgsPoissonRegression` |
| Bernoulli | log-loss | P(y = 1) | `LbfgsLogisticRegression` |

Los árboles aproximan con funciones constantes a trozos alineadas a los ejes, los bosques promedian para reducir varianza y el boosting suma árboles para reducir sesgo. Las redes componen funciones no lineales y necesitan muchos datos.

**Lección de artista.** Elige la pérdida por el costo del error en el negocio, no por costumbre. Para el ticket de Musa (positivo, de cola larga) modelamos `ln(Total)`: el error pasa a ser relativo y la pérdida cuadrática se vuelve razonable.

## Clase 3 · No supervisado
**La idea.** Sin respuestas correctas, el modelo agrupa (clustering) o resume (reducción de dimensionalidad).

**La matemática.**
- K-Means minimiza la inercia `Σ ‖xᵢ − μ_c(i)‖²` alternando dos pasos: asignar cada punto a su centroide y recalcular cada centroide como la media de sus puntos. Es descenso por coordenadas y converge a un mínimo *local*.
- DBSCAN agrupa por densidad (radio ε, `minPts`) y admite formas arbitrarias y ruido. El jerárquico fusiona grupos y produce un dendrograma.
- PCA encuentra las direcciones de máxima varianza, que son los autovectores de la matriz de covarianza (clase 17).
- t-SNE y UMAP preservan vecindarios locales. Sirven para *mirar*, no para medir distancias globales.

**Evaluar sin etiquetas.** La inercia mide compacidad; la silueta `s = (b − a)/max(a, b)` mide separación. A eso se suman la **estabilidad** (¿el resultado se repite con otras muestras o semillas?) y la **utilidad** (¿alguien decide algo distinto gracias a los grupos?). Las clases 15–16 miden ambas.

## Clase 4 · Entorno
`dotnet run -- 4` informa las versiones de .NET, ML.NET, TorchSharp y ONNX Runtime, y si encuentra los CSV de Musa (`MUSA_CSV_DIR`, que por defecto apunta a `../../SQL/SQLDeep/cvs`), la BD opcional (`MUSA_SQL`) y la carpeta de modelos que lee la API (`MUSA_MODELOS_DIR`).

**Stack, todo de Microsoft:** SDK .NET 11 · ML.NET 6.0 (entrenamiento y transformaciones) · Microsoft.ML.OnnxConverter (exportación) · ONNX Runtime 1.32 (inferencia portable) · TorchSharp (redes) · ASP.NET Core + Microsoft.Extensions.ML (servicio) · Microsoft.Data.SqlClient (SQL Server) · xUnit. Para explorar de forma interactiva, el equivalente de un notebook son los Polyglot Notebooks de VS Code (`#r "nuget: Microsoft.ML, 6.0.0"`).

Detalle de plataforma (Apple Silicon): `libtorch` de TorchSharp-cpu 0.107 busca `libomp` en la ruta de Homebrew. El proyecto precarga el `libomp` que trae el propio paquete, así que no hace falta instalar nada (ver `Modulo7`, constructor estático).
