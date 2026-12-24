# Fundamentos de Machine Learning, en C# con los datos de Musa

Las 20 clases del curso *Fundamentos de Machine Learning* (Platzi, 2025) reconstruidas **solo con C# y la infraestructura .NET de Microsoft**, sobre los datos reales de la tienda de arte **Musa** (repo SQLDeep: 9 tablas y 200 pedidos, 2023–2024). Cada clase se mira desde tres ángulos:

- **Matemático**: qué se minimiza, bajo qué supuesto, y la fórmula escrita a mano y verificada por tests.
- **Científico**: línea base, partición que imita producción, intervalos de confianza y controles positivos. Cada número es reproducible.
- **Artista**: la pregunta correcta, la representación correcta, mirar los datos antes de modelar y contar el hallazgo con honestidad.

| El curso usa | Aquí (solo .NET de Microsoft) |
|---|---|
| pandas / numpy | LINQ + `Musa.ML/Ciencia` (estadística y álgebra escritas a mano) + `IDataView` de ML.NET |
| scikit-learn | **ML.NET 6.0**: SDCA, FastTree, FastForest, K-Means, PCA, FeaturizeText, PFI |
| exportar modelos | **Microsoft.ML.OnnxConverter** → **ONNX Runtime 1.32** (paridad 4.8·10⁻⁷) |
| PyTorch | **TorchSharp 0.107** |
| matplotlib / seaborn | gráficos en la terminal + CSV en `artifacts/curso/` |
| ipywidgets | barridos de parámetros que además *miden* la variación |
| Streamlit (sugerido para producción) | **ASP.NET Core** + **Microsoft.Extensions.ML** (`PredictionEnginePool`) + Health Checks + OpenAPI |
| dataset de partidos | **pedidos de Musa** (ticket en lugar de goles) |
| dataset de jugadores | **perfiles de clientes de Musa** (segmentos en lugar de estilos de juego) |
| comentarios de fans | **catálogo de Musa**: 39 productos con nombre y descripción |

## Ejecutar

```bash
# Requisitos: SDK .NET 11 y el repo hermano SQLDeep (o MUSA_CSV_DIR=/ruta/a/SQLDeep/cvs)
dotnet build EcosistemaML.slnx
dotnet run --project src/Musa.ML.Curso -- lista       # índice
dotnet run --project src/Musa.ML.Curso -- 14          # una clase
dotnet run --project src/Musa.ML.Curso -- todas       # el curso completo (~30 s)
dotnet run --project src/Musa.ML.Api                  # API que sirve los modelos de la clase 18
dotnet test EcosistemaML.slnx                         # 30 pruebas

# Opcional: la clase 5 compara los CSV con la BD de Docker
export MUSA_SQL='Server=localhost,1433;Database=Musa;User Id=sa;Password=…;TrustServerCertificate=true'
```

## Mapa clase → implementación → documento

| # | Clase del curso | Qué hacemos aquí con Musa | Doc |
|---|---|---|---|
| 1–4 | Tipos de aprendizaje, modelos, no supervisado, entorno | Cada concepto aterrizado en una pregunta de Musa; catálogo de trainers de ML.NET ↔ pérdida ↔ supuesto; diagnóstico del stack | [01](01-fundamentos.md) |
| 5 | Limpieza | Ficha de los 9 CSV, 10 reglas de integridad (**31 pedidos anteriores al registro del cliente**), experimento de imputación, one-hot, CSV vs BD | [02](02-datos.md) |
| 6 | Estadística descriptiva | describe, histogramas, Tukey, "local vs visitante" con IC bootstrap, correlaciones con umbral | [02](02-datos.md) |
| 7 | Escalado | Ajuste solo en train; **la trampa `fixZero` de ML.NET**; número de condición κ | [02](02-datos.md) |
| 8 | Feature engineering | Features *as-of* (gemelo T-SQL validado contra Docker); **experimento de fuga: R² de −0.09 a 1.00** | [03](03-features.md) |
| 9 | Selección | F de f_regression, ganancia, PFI y estabilidad bootstrap de la selección | [03](03-features.md) |
| 10–14 | Split, regresión, métricas, R², árbol vs lineal | OLS a mano, ridge de ML.NET, IC bootstrap, camino de regularización, **torneo 5×5 de CV + controles positivos** | [04](04-supervisado.md) |
| 15–17 | K-Means, interpretación, PCA | **Segmentos de clientes**: escalado, k, estabilidad (ARI 0.55), PCA con Jacobi verificado contra ML.NET, **validación externa contra TipoCliente (ARI 0.002)** | [05](05-no-supervisado.md) |
| 18 | Pipeline final | ticket + segmentos + co-compra → `.zip` y **`.onnx`** → manifiesto → **API ASP.NET Core** | [06](06-pipeline.md) |
| 19 | Redes con PyTorch | TorchSharp: MLP, BCEWithLogits, control positivo (99% vs 64%), profundidad, cancelaciones (AUC 0.51) | [07](07-deep-learning.md) |
| 20 | NLP | **Catálogo de Musa**: clasificador de categoría con ablación (67%/51% vs 21% de línea base), buscador por coseno, similares vs co-compra | [08](08-nlp.md) |

## Las lecciones que dejan los datos

1. **El protocolo es el resultado.** El mismo modelo de ticket da R² = 1.00 con una fuga y −0.09 sin ella (clase 8). El mismo clasificador de productos da 67% o 51% según si ve el nombre (clase 20).
2. **Que no haya señal es un hallazgo.** Con lo que se sabe antes de la compra, nada predice el ticket ni las cancelaciones mejor que la media. Los controles positivos confirman que el método sí detecta señal cuando existe.
3. **"R² negativo ⇒ no lineal ⇒ árbol" es un salto lógico.** En Musa el árbol es el *peor* modelo (clase 14).
4. **Cuando hay estructura, se valida de tres maneras.** Los segmentos de clientes son estables (bootstrap), geométricos (PCA) y nuevos para el negocio: **no coinciden en absoluto con el TipoCliente del CRM** (clase 16).
5. **Los defaults de las librerías no son los del libro.** `NormalizeMeanVariance` no centra, la L2 de SDCA está escalada por n, K-Means multihilo no es reproducible y TorchSharp en arm64 necesita precargar `libomp`. Todo está verificado y corregido.
6. **Servir es parte de la ciencia.** La API acompaña cada predicción con la línea base y advierte cuando el modelo no la supera.

## Reproducibilidad
- Semillas fijas y entrenadores en un solo hilo: **tres corridas completas de `todas` dan salidas idénticas**.
- Paridad ML.NET ↔ ONNX Runtime en los 200 pedidos: 4.8·10⁻⁷ (y un test autocontenido).
- Paridad C# ↔ T-SQL de las features as-of: 200/200 filas, Δ máximo 5·10⁻⁶.
- Hashes SHA-256 de los datos en `manifest.json`. Si falta un CSV, el programa falla con un mensaje claro: nunca usa datos sintéticos en silencio.
