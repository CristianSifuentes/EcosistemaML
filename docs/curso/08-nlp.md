# Módulo 8 · NLP sobre el catálogo de Musa (clase 20)

**La idea del curso.** Limpiar textos, hacer una nube de palabras, contar categorías y explorar ejemplos; como siguiente paso, clasificar automáticamente.

**Nuestro corpus.** Los **39 productos de Musa**: documento = nombre + descripción (texto real en español, con tildes y ñ), etiquetado con una de 8 categorías. Dos tareas: **clasificar la categoría por el texto** y **buscar en el catálogo**.

## Exploración (`dotnet run -- 20`)
- **Limpieza** (`Texto.Limpiar`): minúsculas, sin puntuación (incluidos `¡` y `¿`); se conservan las tildes y la ñ.
- **Distribución**: Pintura 8, Escultura 6, Fotografía 5, Cerámica 5, Materiales 4, Libros 4, Láminas 4, Grabado 3. Los 39 textos son únicos. La **línea base** (predecir siempre la clase mayoritaria) acierta 8/39 = 21%.
- **Términos por categoría**: "fotografía" aparece en los 5 productos de Fotografía y "escultura" en 4 de 6. Los nombres a menudo *contienen* la etiqueta, lo que motiva la ablación de abajo.
- **Cuasi-duplicados** (Jaccard ≥ 0.3): solo un par, y **cruza categorías**: *Acuarela Puerto de Valparaíso* [Pintura] ≈ *Bloc de Acuarela* [Materiales]. Comparten vocabulario ("acuarela", "papel", "algodón") pero no son lo mismo.

## Clasificador: protocolos y ablación
`FeaturizeText` (n-gramas de palabras 1–2 y de caracteres 1–3, normalizados L2) + `SdcaMaximumEntropy` (logística multinomial).

| Protocolo | Accuracy | IC 95% Wilson |
|---|---|---|
| A. nombre + descripción, leave-one-out | **26/39 = 67%** | [51%, 79%] |
| B. nombre + descripción, GroupKFold por cuasi-duplicados | 21/39 = 54% | [39%, 68%] |
| C. **solo descripción**, leave-one-out | 20/39 = 51% | [36%, 66%] |
| línea base (clase mayoritaria) | 8/39 = 21% | |

**Lectura científica:**
- El modelo **sí aprende**: incluso sin el nombre (C), el IC [36%, 66%] queda muy por encima del 21% de la línea base.
- La **ablación** A vs C mide cuánto ayuda el nombre (+16 puntos). Parte de esa ventaja es "leer la etiqueta" ("Fotografía …", "Lámina …"), pero las descripciones solas ya bastan para la mitad de los casos.
- B < A muestra que incluso con textos únicos, agrupar los parecidos endurece la evaluación.
- **El análisis de errores** muestra qué falta. Los 4 libros fallan todos: ningún libro comparte vocabulario con otro ("Gombrich", "Berger", "Botero", "Frida"). Hay ambigüedades reales: un "Set de Platos de Barro" se clasifica como Materiales por "Set de", y un "Tríptico … en acrílico" como Escultura por "paneles". Con 3–8 ejemplos por clase, el techo lo pone la cantidad de datos, no el algoritmo.

## Búsqueda y recomendación de contenido
`BuscadorProductos`: vectoriza el catálogo con `FeaturizeText` y ordena por **similitud coseno** con `System.Numerics.Tensors.TensorPrimitives` (SIMD). Con vectores unitarios, coseno = producto punto.

| Consulta | Top 1 (similitud) | Lectura |
|---|---|---|
| "acuarela pequeña enmarcada" | Acuarela Colibrí (0.49) | ✓ ("miniatura enmarcada") |
| "oleo grande firmado" | Óleo Atardecer en los Andes (0.42) | ✓ sin tilde: los n-gramas de caracteres toleran variaciones |
| "libro de frida" | El Diario de Frida Kahlo (0.34) | ✓ |
| "escultura de metal" | Piedra Pachamama (0.34) | ✗ "metal" no aparece en el catálogo; bronce y hierro no se asocian |
| "regalo para un pintor" | Set de Pinceles (0.23) | ✓ por casualidad: el n-grama "pin" coincide, no hay comprensión |

**Similares vs co-compra** para *Acuarela Colibrí*: por contenido, otra acuarela, un bloc de acuarela y pinceles; por co-compra, la *Fotografía Patagonia Nocturna* (lift 6.7). "Se parece" y "se compra junto" son preguntas distintas, y un recomendador real combina ambas. La API expone las dos.

## Siguiente paso, en el stack de Microsoft
El límite visible es el **léxico**: el sistema no sabe que bronce y hierro son metales, ni que un pintor usa pinceles. Para eso hacen falta embeddings: `IEmbeddingGenerator<string, Embedding<float>>` de **Microsoft.Extensions.AI**, con un modelo de embeddings multilingüe ejecutado localmente con ONNX Runtime o en Azure OpenAI, y los vectores en `Microsoft.Extensions.VectorData` (por ejemplo, SQL Server con tipo vector). Se evaluaría con el mismo protocolo C y con el set de consultas de arriba como pruebas de regresión.
