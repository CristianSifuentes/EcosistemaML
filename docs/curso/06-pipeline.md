# Módulo 6 · Pipeline integrado y servicio (clase 18 + API)

**La idea del curso.** Un `Pipeline` que encadena escalado y modelo; un modelo supervisado (Ridge) y uno no supervisado (K-Means) presentados juntos, más un escenario interactivo.

**Nuestra versión: de punta a punta en .NET** (`dotnet run -- 18`, código en `Clases/Modulo6.cs` y `src/Musa.ML/Modelos/`):

```
                 ML.NET (entrenar)                    artefactos                       servicio
PedidoFila ─▶ one-hot → concat → estandarizar → SDCA ─▶ musa_ticket.zip ──▶ PredictionEnginePool  ─┐
                                   │                                                                 ├─▶ Musa.ML.Api
                                   └─ Microsoft.ML.OnnxConverter ─▶ musa_ticket.onnx ──▶ ONNX Runtime ┤   (ASP.NET Core)
PerfilCliente ─▶ estandarizar → K-Means(3) ──────────▶ musa_segmentos.zip ─▶ PredictionEnginePool  ─┤
BaseMusa ─▶ CoCompra (lift) · BuscadorProductos (FeaturizeText + coseno) ─────────────────────────────┘
                                                        manifest.json (métricas, línea base, paridad, hashes)
```

## Resultados
1. **Ticket.** CV 5×3: el ridge obtiene MAE ln = 1.134 y la línea base 1.019. Se reentrena con los 200 pedidos para el artefacto; smearing de Duan = 1.833.
2. **ONNX en .NET puro.** `ml.Model.ConvertToOnnx` genera `musa_ticket.onnx` (8 KB, 14 entradas: una por columna del `IDataView`). `TicketOnnx` lo ejecuta con ONNX Runtime y en los 200 pedidos **max |Δ| = 4.8·10⁻⁷** frente a ML.NET.
   - El contrato se valida al arrancar: si el grafo pide una entrada que `PedidoFila` no tiene, falla en el constructor, no en producción (hay un test).
   - El exportador de ML.NET declara las salidas one-hot como `[-1,1,k]` y ONNX Runtime infiere `[-1,k]`. ORT lo resuelve con *lenient merge* y emite una advertencia por cada salida; el proyecto sube el nivel de log a Error para silenciarla.
3. **Segmentos.** Los de la clase 16 (coleccionistas nuevos de ticket alto, leales exploradores y ocasionales de bajo gasto), guardados en `musa_segmentos.zip`.
4. **Co-compra** (ejercicio 085 de SQLDeep) con reglas de asociación sobre 175 canastas no canceladas. El par más fuerte es *Acuarela Colibrí + Fotografía Patagonia Nocturna*: 6 veces juntos, **lift 6.7**. Los demás pares tienen 2–3 co-ocurrencias: son pistas, no leyes.
5. **Manifiesto** con features, regla as-of, MAE de CV del modelo y de la línea base, `SuperaLineaBase = false`, paridad ONNX, perfiles de los segmentos y hashes SHA-256 de los 9 CSV.

## La API: `src/Musa.ML.Api`
```bash
dotnet run --project src/Musa.ML.Curso -- 18     # genera los artefactos
dotnet run --project src/Musa.ML.Api             # sirve los artefactos (OpenAPI en /openapi/v1.json)
```

| Endpoint | Qué hace | Infraestructura |
|---|---|---|
| `POST /ticket` | ticket esperado de un cliente al entrar (en unidades de negocio) | `PredictionEnginePool` (Microsoft.Extensions.ML) |
| `POST /ticket/onnx` | lo mismo, con el modelo ONNX | ONNX Runtime (`InferenceSession` singleton) |
| `GET /clientes/{id}/segmento` | segmento y perfil del cliente | `PredictionEnginePool` |
| `GET /productos/buscar?q=` | búsqueda en el catálogo | `FeaturizeText` + `TensorPrimitives` |
| `GET /productos/{id}/similares` | contenido parecido | idem |
| `GET /productos/{id}/se-compran-con` | co-compra (lift, confianza) | `CoCompra` |
| `GET /modelo` | manifiesto | — |
| `GET /health/live`, `/health/ready` | proceso vivo / artefactos presentes | Health Checks |

**Decisiones de diseño:**
- **Sin desfase entre entrenamiento y servicio.** El cliente envía `TicketSolicitud` en unidades de negocio (fechas, ticket previo en dinero), y la conversión a features vive en un solo lugar (`TicketSolicitud.APedidoFila`). Un test verifica que produce exactamente las mismas features que el entrenamiento.
- **Validación anti-fuga en la frontera.** Una `FechaUltimoPedido` posterior a la `Fecha` se rechaza con un 400 en formato ProblemDetails.
- **Honestidad en cada respuesta.** Como el manifiesto dice que el modelo no supera a la línea base, cada respuesta incluye `lineaBase` y una advertencia explícita. Servir un modelo que no le gana a la media sin decirlo es deuda técnica disfrazada de producto.
- **Concurrencia.** `PredictionEngine` no es thread-safe, así que se usa el pool (que además recarga el `.zip` si cambia en disco). `InferenceSession` sí es thread-safe y es cara de crear, así que se registra como singleton.

Verificado con peticiones reales: health 200, `/ticket` y `/ticket/onnx` devuelven el mismo `lnTotal` (7.6912), la validación responde 400, un cliente inexistente responde 404 y OpenAPI lista los 7 endpoints.

**Siguiente paso natural.** Integrar este servicio como una célula más de la API de SQLDeep (fase 7), o en el mismo proceso detrás de un puerto `IPredictorDeTicket`, siguiendo el skill `dotnet-microservices`.
