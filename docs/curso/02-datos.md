# Módulo 2 · Preparación y exploración (clases 5–7)

El curso usa un dataset de partidos de fútbol. Aquí usamos los **200 pedidos de Musa** (SQLDeep): 9 tablas, 2023–2024. La pregunta que sustituye a "diferencia de goles" es:

> **¿Qué ticket (ln Total) esperamos de un cliente cuando entra a la tienda, antes de que arme el carrito?**

## Clase 5 · Limpieza y validación
**La idea del curso.** Cargar el CSV, revisar tipos y nulos, imputar, codificar categóricas con one-hot, quitar duplicados y convertir fechas.

**Lo que hacemos y encontramos** (`dotnet run -- 5`):
- La ficha de cada CSV: filas, columnas, duplicados ignorando el ID y vacíos. Los 9 están limpios, salvo `Pedidos.Notas`, que está **100% vacía**, así que se descarta. Imputar una columna sin datos sería inventar.
- **10 reglas de integridad** que pandas no revisa por ti: llaves foráneas, unicidad, dominios y totales. Dos hallazgos:
  - `Pedidos.Total = Σ Cantidad·PrecioUnitario` **exactamente**. Cualquier feature construida con las líneas del pedido es una fuga del objetivo (la clase 8 lo demuestra).
  - **31 pedidos tienen fecha anterior al registro del cliente.** Es un error de calidad de los datos fuente: la antigüedad del cliente sale negativa en esos pedidos. Lo dejamos visible, no lo escondemos. Encaja con el ejercicio 089 de SQLDeep (calidad de datos).
- **Experimento de imputación.** Inyectamos un 20% de faltantes en `Total` y los rellenamos con la media: la desviación estándar baja de 1999 a 1613. La teoría predice exactamente esa caída, `σ_obs·√((n_obs−1)/(n−1)) = 1613.3`. Imputar con la media encoge la varianza y atenúa las correlaciones; con colas largas conviene la mediana más un indicador de "faltaba".
- **One-hot en ML.NET** (`Transforms.Categorical.OneHotEncoding`). Con K categorías y un intercepto, las K columnas son colineales (suman 1): OLS necesita quitar una; ridge lo tolera.
- **CSV vs BD de Docker** (si `MUSA_SQL` está definida). La BD tenía 3 categorías `string`, que es basura de pruebas con Swagger, y una tabla `ç`. Los CSV versionados son la fuente reproducible.

## Clase 6 · Estadística descriptiva
**Resultados** (`dotnet run -- 6`):
- `Total`: media 1597, mediana 893, máximo 12 069. La razón media/mediana es 1.79, así que la cola derecha es larga. En `ln(Total)` la distribución es casi simétrica (media 6.69, desviación 1.28).
- **Tukey (boxplot).** 14 pedidos "atípicos" en escala lineal, solo 2 en escala log. Antes de borrar un outlier pregunta si es un error o es el negocio: una obra de arte cara no es un error.
- **"Local vs visitante".** El curso compara 2.2 contra 2.6 goles sin incertidumbre. Aquí, cuando la sucursal está en el país del cliente el ticket es mayor (diferencia de 0.485 en ln, ×1.6), pero el **IC 95% bootstrap es [−0.06, 1.01]** y contiene el 0. Con 22 pedidos "locales", la diferencia no se distingue del ruido.
- **Correlaciones con un umbral honesto.** Bajo independencia, `|r| < 1.96/√n = 0.139` no se distingue de 0. Ninguna feature as-of supera el umbral; la mayor es `SinHistoria`, con r = −0.128. **Hipótesis registrada antes de modelar: R² ≈ 0.** Las clases 11–14 la confirman.

**Lección de científico.** Registrar la predicción *antes* del experimento convierte el modelado en una prueba, no en una búsqueda.

## Clase 7 · Escalado
**La matemática.** MinMax calcula `(x − min)/(max − min)`; la estandarización calcula `(x − μ)/σ`. Los parámetros se **ajustan solo con train**, así que en test los valores pueden salir de [0, 1].

**Hallazgo verificado: la trampa `fixZero` de ML.NET.** `NormalizeMeanVariance` y `NormalizeMinMax` usan `fixZero: true` por defecto para conservar el cero de los vectores dispersos. Por eso **no restan la media ni el mínimo**: solo multiplican por una escala. Medido en train:

| Transformación | media | desv |
|---|---|---|
| `NormalizeMeanVariance(fixZero: false)` = StandardScaler | 0.000 | 1.003 |
| `NormalizeMeanVariance()` (default) | 0.968 | 0.250 |

Todo el proyecto usa `fixZero: false`. Para K-Means la traslación no importa, pero la escala sí: con el default, cada variable se divide por algo parecido a su RMS en lugar de su σ, y deja de tener el mismo peso.

**Por qué escalar: el número de condición.** `κ(XᵀX/n)` vale 4.1·10³ sin escalar y 1.7·10² estandarizado. El descenso de gradiente necesita del orden de κ iteraciones. El κ que queda después de estandarizar viene de la **colinealidad** entre `SinHistoria` y `LogTicketPrevio` (sin historia ⇒ ticket previo = 0): la clase 11 la vuelve a encontrar en los coeficientes.

**Lección de artista.** Escalar no cambia la información; cambia la geometría del problema. Los árboles no lo necesitan porque son invariantes a transformaciones monótonas.
