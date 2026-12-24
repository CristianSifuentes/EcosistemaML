# EcosistemaML

Machine learning **100% en C#** sobre la infraestructura .NET de Microsoft, con los datos de la tienda de arte **Musa** (repo SQLDeep), trabajado con el rigor de un científico, la precisión de un matemático y el criterio de un artista.

## Proyectos (`EcosistemaML.slnx`)

| Proyecto | Qué es |
|---|---|
| `src/Musa.ML` | Biblioteca: carga de Musa (9 CSV), features *as-of*, perfiles de cliente, estadística y álgebra escritas a mano, clustering, texto, buscador, co-compra, entrenamiento, exportación ONNX e inferencia con ONNX Runtime |
| `src/Musa.ML.Curso` | Las 20 clases de *Fundamentos de Machine Learning* (Platzi) replicadas y ejecutables, con TorchSharp para la clase de redes |
| `src/Musa.ML.Api` | ASP.NET Core minimal API: ticket esperado (ML.NET y ONNX), segmento de cliente, búsqueda, similares y co-compra, con health checks y OpenAPI |
| `tests/Musa.ML.Tests` | 30 pruebas xUnit: matemática verificada, reglas anti-fuga, paridad ONNX y contrato de la API |
| `sql/features_pedidos.sql` | Las features *as-of* en T-SQL (funciones de ventana), validadas contra C# |

**Stack:** .NET 11 · ML.NET 6.0 · Microsoft.ML.OnnxConverter · ONNX Runtime 1.32 · TorchSharp 0.107 · ASP.NET Core · Microsoft.Extensions.ML · System.Numerics.Tensors · Microsoft.Data.SqlClient · xUnit.

## Empezar

```bash
dotnet build EcosistemaML.slnx
dotnet run --project src/Musa.ML.Curso -- todas   # el curso completo (~30 s); la clase 18 genera los modelos
dotnet run --project src/Musa.ML.Api              # sirve los modelos → http://localhost:5xxx/openapi/v1.json
dotnet test EcosistemaML.slnx
```

Se necesitan los CSV de Musa en `../../SQL/SQLDeep/cvs`, o en la ruta indicada por la variable `MUSA_CSV_DIR`.

**Documentación:** [docs/curso/README.md](docs/curso/README.md).
