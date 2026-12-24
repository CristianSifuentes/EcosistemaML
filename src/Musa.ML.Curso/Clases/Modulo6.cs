using Microsoft.ML;
using Microsoft.ML.Data;
using Musa.ML.Ciencia;
using Musa.ML.Datos;
using Musa.ML.Modelos;
using static Musa.ML.Curso.Contexto;

namespace Musa.ML.Curso.Clases;

/// <summary>
/// Módulo 6 · Pipeline integrado (clase 18), 100% .NET:
/// ML.NET entrena → .zip (PredictionEnginePool) y → .onnx (Microsoft.ML.OnnxConverter) → ONNX Runtime verifica paridad.
/// </summary>
public static class Modulo6
{
    public static void Clase18(Contexto ctx)
    {
        var dir = Rutas.Modelos;
        var ml = new MLContext(seed: 42);
        var f = ctx.Pedidos;

        // ── 1. Supervisado: ticket esperado ──
        Titulo("1 · Ticket: one-hot → concatenar → estandarizar → Ridge (SDCA)   [estimación honesta: CV 5×3]");
        var cv = Regresores.ValidacionCruzada(f, ["LineaBase(media)", "Ridge(SDCA)"], r => Particiones.KFold(f.Count, 5, r), 3);
        Console.Write(Regresores.Resumen(cv));
        var dTodo = ml.Data.LoadFromEnumerable(f);
        var ticket = Entrenamiento.EntrenarTicket(ml, f);
        ml.Model.Save(ticket, dTodo.Schema, Path.Combine(dir, Artefactos.Ticket));
        var predMl = ticket.Transform(dTodo).GetColumn<float>("Score").ToArray();
        double smearing = f.Select((x, i) => Math.Exp(x.LogTotal - predMl[i])).Average();
        double maeModelo = cv["Ridge(SDCA)"].Average(m => m.Mae), maeBase = cv["LineaBase(media)"].Average(m => m.Mae);
        Console.WriteLine($"  → {Artefactos.Ticket}  (re-entrenado con los {f.Count} pedidos; smearing de Duan = {smearing:F3})");

        // ── 2. ONNX: el mismo modelo, portable, ejecutado por ONNX Runtime ──
        Titulo("2 · Exportar a ONNX (Microsoft.ML.OnnxConverter) y verificar paridad con ONNX Runtime");
        var rutaOnnx = Path.Combine(dir, Artefactos.TicketOnnx);
        Entrenamiento.ExportarOnnx(ml, ticket, dTodo, rutaOnnx);
        double maxAbs;
        using (var onnx = new TicketOnnx(rutaOnnx))
        {
            var predOnnx = onnx.Predecir(f);
            maxAbs = predMl.Zip(predOnnx, (a, b) => Math.Abs(a - b)).Max();
            Console.WriteLine($"  → {Artefactos.TicketOnnx}  ({new FileInfo(rutaOnnx).Length / 1024.0:F1} KB, entradas del grafo: {onnx.Entradas.Count})");
            Console.WriteLine($"  paridad ML.NET vs ONNX Runtime en {f.Count} pedidos: max |Δ| = {maxAbs:E2}  {(maxAbs < 1e-4 ? "✓" : "✗ revisar")}");
        }
        Nota("Contrato ONNX: cada columna del IDataView es una entrada [N,1]; TicketOnnx valida al arrancar que PedidoFila las cubra todas.");
        Nota("ONNX desacopla dónde se entrena de dónde se ejecuta: el .onnx corre en ONNX Runtime (C#, C++, móvil, navegador) sin ML.NET.");

        // ── 3. No supervisado: segmentos de clientes ──
        Titulo("3 · Segmentos de clientes: estandarizar → K-Means(3)");
        var perfiles = ctx.Perfiles;
        var segmentos = Entrenamiento.EntrenarSegmentos(ml, perfiles, 3);
        var dSeg = Entrenamiento.CargarSegmentos(ml, perfiles);
        ml.Model.Save(segmentos, dSeg.Schema, Path.Combine(dir, Artefactos.Segmentos));
        var et = segmentos.Transform(dSeg).GetColumn<uint>("PredictedLabel").Select(c => (int)c - 1).ToArray();
        var xs = Clustering.Estandarizar(perfiles.Select(p => p.Vector()).ToList());
        var nombres = new string[3];
        foreach (var g in Enumerable.Range(0, perfiles.Count).GroupBy(i => et[i]).OrderBy(g => g.Key))
        {
            nombres[g.Key] = Modulo5.NombrarPerfil(Enumerable.Range(0, PerfilCliente.Columnas.Length).Select(c => g.Average(i => xs[i][c])).ToArray());
            Console.WriteLine($"  segmento {g.Key + 1}: n={g.Count(),2}  recencia={g.Average(i => perfiles[i].RecenciaDias),5:F0} d  frecuencia={g.Average(i => perfiles[i].Frecuencia),4:F1}  " +
                              $"ticket≈${Math.Exp(g.Average(i => perfiles[i].LogTicketMedio)),6:F0}  ⇒ {nombres[g.Key]}");
        }
        Console.WriteLine($"  → {Artefactos.Segmentos}");

        // ── 4. Reglas de asociación: qué se compra junto ──
        var co = new CoCompra(ctx.Musa);
        Titulo($"4 · Co-compra (ejercicio 085 de SQLDeep): lift sobre {co.Canastas} canastas no canceladas, mínimo 2 co-ocurrencias");
        foreach (var (a, b, juntos, lift) in co.MejoresPares(2, 6))
            Console.WriteLine($"  {a.Nombre,-34} + {b.Nombre,-34} juntos={juntos}  lift={lift:F1}");
        Nota("lift = P(A∧B)/(P(A)·P(B)); >1 ⇒ más juntos que por azar. Con 2–3 co-ocurrencias es una pista a validar, no una ley.");

        // ── 5. Manifiesto ──
        Titulo("5 · Manifiesto (model card mínima)");
        var manifiesto = new Manifiesto(
            Creado: DateTime.UtcNow.ToString("u"), Semilla: 42,
            MlNet: typeof(MLContext).Assembly.GetName().Version?.ToString() ?? "?",
            OnnxRuntime: typeof(Microsoft.ML.OnnxRuntime.InferenceSession).Assembly.GetName().Version?.ToString() ?? "?",
            Ticket: new TicketInfo("ln(Pedidos.Total)", PedidoFila.Numericas, PedidoFila.Categoricas,
                "as-of: solo pedidos anteriores del cliente; sin líneas del pedido (fuga)",
                Math.Round(smearing, 4), Math.Round(maeModelo, 4), Math.Round(maeBase, 4), Math.Round(cv["Ridge(SDCA)"].Average(m => m.R2), 4),
                SuperaLineaBase: maeModelo < maeBase, MediaLnTotal: Math.Round(f.Average(x => (double)x.LogTotal), 4), ParidadOnnxMaxAbs: maxAbs),
            Segmentos: new SegmentosInfo(ctx.Musa.Pedidos.Max(p => p.Fecha).Date.AddDays(1).ToString("yyyy-MM-dd"), PerfilCliente.Columnas, 3, nombres),
            DatosSha256: BaseMusa.Archivos.ToDictionary(a => a, a => Entrenamiento.Sha256Corto(Path.Combine(ctx.Musa.Directorio, a))));
        manifiesto.Guardar(dir);
        Console.WriteLine($"  → {Path.Combine(dir, Artefactos.Manifiesto)}");

        // ── 6. Escenario: lo que hará la API ──
        Titulo("6 · Escenario: recargar los artefactos (como la API) y responder");
        var cargado = ml.Model.Load(Path.Combine(dir, Artefactos.Ticket), out _);
        var motor = ml.Model.CreatePredictionEngine<PedidoFila, Prediccion>(cargado); // en ASP.NET Core: PredictionEnginePool (thread-safe)
        var caso = new PedidoFila
        {
            TipoCliente = "Premium", PaisCliente = "AR", DiaSemana = "Saturday", MismoPais = 1,
            MesSin = (float)Math.Sin(2 * Math.PI * 12 / 12), MesCos = (float)Math.Cos(2 * Math.PI * 12 / 12), Hora = 18,
            AntiguedadAnios = 2, PedidosPrevios = 3, LogTicketPrevio = (float)Math.Log(1500), SinHistoria = 0, LogDiasDesdeUltimo = (float)Math.Log(61),
        };
        float pMl = motor.Predict(caso).Score;
        using (var onnx = new TicketOnnx(rutaOnnx))
            Console.WriteLine($"  Premium AR, 3 pedidos previos (~$1500), sábado de diciembre → ML.NET ${Math.Exp(pMl) * smearing:F0} · ONNX ${Math.Exp(onnx.Predecir([caso])[0]) * smearing:F0}");
        Console.WriteLine($"  …pero la línea base (media) predice ${Math.Exp(manifiesto.Ticket.MediaLnTotal) * smearing:F0} y en CV es {(manifiesto.Ticket.SuperaLineaBase ? "PEOR" : "MEJOR")} que el modelo.");
        var motorSeg = ml.Model.CreatePredictionEngine<SegmentoEntrada, SalidaCluster>(ml.Model.Load(Path.Combine(dir, Artefactos.Segmentos), out _));
        var cliente = perfiles[0];
        Console.WriteLine($"  Cliente {cliente.ClienteID} ({cliente.TipoCliente}) → segmento {motorSeg.Predict(new SegmentoEntrada { Features = cliente.Vector() }).Cluster}: {nombres[motorSeg.Predict(new SegmentoEntrada { Features = cliente.Vector() }).Cluster - 1]}");
        Nota("La API (src/Musa.ML.Api) sirve exactamente estos artefactos: dotnet run --project src/Musa.ML.Api.");
        Nota("Decisión honesta: si el manifiesto dice SuperaLineaBase=false, la API advierte en cada respuesta que el modelo no le gana a la media.");
    }
}
