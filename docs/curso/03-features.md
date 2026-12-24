# Módulo 3 · Ingeniería y selección de características (clases 8–9)

## Clase 8 · Feature engineering *as-of*
**La idea del curso.** Crear variables más informativas: diferencia de goles, ratio tiros/posesión.

**Ojo con el curso.** Construir `diferencia_goles = goles_local − goles_visitante` y luego medir su correlación con `goles_local` (0.67) es circular: una variable está hecha de la otra. Esa es la puerta de entrada a la **fuga de datos**.

**Nuestras features** (`Datos/FeaturesPedido.cs`, gemelo T-SQL en `sql/features_pedidos.sql`). Cada pedido se mira desde *el instante en que ocurre*:

| Feature | Definición | Por qué |
|---|---|---|
| `PedidosPrevios` | nº de pedidos del cliente **antes** de este | historia conocida |
| `LogTicketPrevio` | media de ln(Total) de los pedidos previos (0 si no hay) | nivel de gasto habitual |
| `SinHistoria` | 1 si no hay pedidos previos | separa "0 = sin datos" de "0 = gasta poco" |
| `LogDiasDesdeUltimo` | ln(1 + días desde el último pedido) | recencia (escala log: 1→2 días ≠ 300→301) |
| `AntiguedadAnios` | (fecha del pedido − registro)/365.25 | madurez del cliente |
| `MismoPais` | sucursal en el país del cliente | el "local/visitante" de Musa |
| `MesSin`, `MesCos` | sin/cos(2π·mes/12) | estacionalidad circular: diciembre y enero quedan vecinos |
| `Hora`, `DiaSemana`, `TipoCliente`, `PaisCliente` | contexto | — |

El SQL usa `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`: la ventana termina **antes** de la fila actual. Ejecutado en la BD de Docker coincide con C# en las 200 filas (diferencia máxima 5·10⁻⁶).

**Experimento de fuga** (`dotnet run -- 8`). Es la misma regresión ridge con 5×5 de validación cruzada; solo cambia una feature:

| Features | R² (CV) |
|---|---|
| as-of (honesto) | **−0.092 ± 0.132** |
| + nº de pedidos del cliente (todo el histórico) | −0.100 ± 0.150 |
| + ticket medio del cliente (incluye este pedido) | **0.414 ± 0.154** |
| + ln Σ líneas del pedido | **1.000 ± 0.000** |

La media "de todo el histórico" contiene el propio objetivo: para los 30 clientes con un solo pedido, *es* el objetivo. **Regla: si una feature mejora demasiado, sospecha primero de una fuga y después del genio.**

## Clase 9 · Selección de características
**La matemática.**
- **F de f_regression** = `r²/(1−r²)·(n−2)`: el test de que la pendiente de `y ~ x` es cero. Ordena igual que |r|. El valor crítico al 5% con (1, 198) grados de libertad es ≈ 3.89.
- **Ganancia de un árbol**: reducción total de impureza (varianza) que aporta cada feature en sus cortes.
- **Importancia por permutación (PFI)**: cuánto empeora la métrica al barajar una columna. Mide *qué usa el modelo*, no qué causa el resultado.

**Resultados** (`dotnet run -- 9`):
- Ninguna feature supera F = 3.89; la mayor es `SinHistoria`, con F = 3.32.
- Para el boosting, la feature "más importante" por PFI es **`Hora`**, con F = 0.40, la penúltima. El boosting usa `Hora` para memorizar ruido de train, y PFI calculado sobre train lo premia.
- **Estabilidad.** En 200 remuestreos bootstrap, ninguna feature entra al top-3 por F más del 61% de las veces. Una selección que cambia con cada muestra está eligiendo ruido.

**Lección de científico.** El curso muestra que dos métodos coinciden; aquí medimos además si *cada método coincide consigo mismo*. Y si se seleccionan features, se seleccionan **dentro** de cada fold de CV: seleccionar con todo el dataset y luego validar es una fuga.
