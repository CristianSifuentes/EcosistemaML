using Microsoft.Extensions.Diagnostics.HealthChecks;
using Microsoft.Extensions.ML;
using Musa.ML.Ciencia;
using Musa.ML.Datos;
using Musa.ML.Modelos;

// API de ML de Musa — sirve los artefactos que produce la clase 18 (dotnet run --project src/Musa.ML.Curso -- 18).
// Todo es infraestructura de Microsoft: ASP.NET Core (minimal APIs), Microsoft.Extensions.ML (PredictionEnginePool),
// ONNX Runtime, health checks y OpenAPI.
var builder = WebApplication.CreateBuilder(args);

string modelos = builder.Configuration["Musa:ModelosDir"] is { Length: > 0 } m ? m : Rutas.Modelos;
string csv = builder.Configuration["Musa:CsvDir"] is { Length: > 0 } c ? c : Rutas.MusaCsv;
string Ruta(string archivo) => Path.Combine(modelos, archivo);

// PredictionEngine NO es thread-safe; el pool sí (y recarga el .zip si cambia en disco).
builder.Services.AddPredictionEnginePool<PedidoFila, Prediccion>()
    .FromFile(modelName: "ticket", filePath: Ruta(Artefactos.Ticket), watchForChanges: true);
builder.Services.AddPredictionEnginePool<SegmentoEntrada, SalidaCluster>()
    .FromFile(modelName: "segmentos", filePath: Ruta(Artefactos.Segmentos), watchForChanges: true);

// InferenceSession SÍ es thread-safe y cara de crear ⇒ singleton. Igual con el catálogo y los índices.
builder.Services.AddSingleton(_ => new TicketOnnx(Ruta(Artefactos.TicketOnnx)));
builder.Services.AddSingleton(_ => Manifiesto.Leer(modelos));
builder.Services.AddSingleton(_ => BaseMusa.Cargar(csv));
builder.Services.AddSingleton(sp => new BuscadorProductos(sp.GetRequiredService<BaseMusa>()));
builder.Services.AddSingleton(sp => new CoCompra(sp.GetRequiredService<BaseMusa>()));
builder.Services.AddSingleton(sp => PerfilCliente.Construir(sp.GetRequiredService<BaseMusa>()).ToDictionary(p => p.ClienteID));

builder.Services.AddProblemDetails();
builder.Services.AddOpenApi();
builder.Services.AddHealthChecks()
    .AddCheck("artefactos", () =>
    {
        var faltan = new[] { Artefactos.Ticket, Artefactos.TicketOnnx, Artefactos.Segmentos, Artefactos.Manifiesto }.Where(a => !File.Exists(Ruta(a))).ToArray();
        return faltan.Length == 0
            ? HealthCheckResult.Healthy($"modelos en {modelos}")
            : HealthCheckResult.Unhealthy($"faltan {string.Join(", ", faltan)}: ejecuta la clase 18 del curso", data: new Dictionary<string, object> { ["dir"] = modelos });
    }, tags: ["ready"]);

var app = builder.Build();
app.UseExceptionHandler();
app.MapOpenApi();                                                        // /openapi/v1.json
app.MapHealthChecks("/health/live", new() { Predicate = _ => false });   // el proceso responde
app.MapHealthChecks("/health/ready", new() { Predicate = r => r.Tags.Contains("ready") }); // los modelos existen

// ── Modelo ──
app.MapGet("/modelo", (Manifiesto man) => man).WithSummary("Manifiesto: features, métricas de CV, línea base, paridad ONNX, hashes de datos");

// ── Ticket esperado ──
TicketRespuesta Responder(string motor, float ln, Manifiesto man)
{
    var t = man.Ticket;
    return new(motor, Math.Round(ln, 4),
        TicketMediana: Math.Round((decimal)Math.Exp(ln), 2),
        TicketMedia: Math.Round((decimal)(Math.Exp(ln) * t.SmearingDuan), 2),
        LineaBase: Math.Round((decimal)(Math.Exp(t.MediaLnTotal) * t.SmearingDuan), 2),
        ModeloSuperaLineaBase: t.SuperaLineaBase,
        Advertencia: t.SuperaLineaBase ? null : $"En validación cruzada el modelo (MAE ln {t.CvMaeLn}) NO supera a la línea base (MAE ln {t.CvMaeLnLineaBase}). Usar LineaBase para decidir.");
}

app.MapPost("/ticket", (TicketSolicitud s, PredictionEnginePool<PedidoFila, Prediccion> pool, Manifiesto man) =>
{
    var errores = s.Validar().ToArray();
    if (errores.Length > 0) return Results.ValidationProblem(new Dictionary<string, string[]> { ["solicitud"] = errores });
    return Results.Ok(Responder("ML.NET PredictionEnginePool", pool.Predict("ticket", s.APedidoFila()).Score, man));
}).WithSummary("Ticket esperado de un cliente al entrar (ML.NET)");

app.MapPost("/ticket/onnx", (TicketSolicitud s, TicketOnnx onnx, Manifiesto man) =>
{
    var errores = s.Validar().ToArray();
    if (errores.Length > 0) return Results.ValidationProblem(new Dictionary<string, string[]> { ["solicitud"] = errores });
    return Results.Ok(Responder("ONNX Runtime", onnx.Predecir([s.APedidoFila()])[0], man));
}).WithSummary("El mismo modelo exportado a ONNX y ejecutado con ONNX Runtime");

// ── Segmentos de clientes ──
app.MapGet("/clientes/{id:int}/segmento", (int id, Dictionary<int, PerfilCliente> perfiles, PredictionEnginePool<SegmentoEntrada, SalidaCluster> pool, Manifiesto man) =>
{
    if (!perfiles.TryGetValue(id, out var p)) return Results.NotFound(new { error = $"El cliente {id} no tiene compras no canceladas al corte {man.Segmentos.Corte}." });
    var seg = pool.Predict("segmentos", new SegmentoEntrada { Features = p.Vector() }).Cluster;
    return Results.Ok(new SegmentoRespuesta(id, seg, man.Segmentos.Perfiles[seg - 1], p.Vector(), PerfilCliente.Columnas));
}).WithSummary("Segmento de comportamiento de un cliente (K-Means sobre su perfil RFM ampliado)");

// ── Catálogo ──
app.MapGet("/productos/buscar", (string q, int? k, BuscadorProductos b) =>
{
    if (string.IsNullOrWhiteSpace(q)) return Results.ValidationProblem(new Dictionary<string, string[]> { ["q"] = ["La consulta no puede estar vacía."] });
    var n = Math.Clamp(k ?? 5, 1, 20);
    return Results.Ok(b.Buscar(q, n).Select(r => new { r.Producto.ProductoID, r.Producto.Nombre, r.Categoria, Similitud = Math.Round(r.Similitud, 4) }));
}).WithSummary("Búsqueda en el catálogo (FeaturizeText + coseno)");

app.MapGet("/productos/{id:int}/similares", (int id, int? k, BaseMusa db, BuscadorProductos b) =>
    db.Productos.Any(p => p.ProductoID == id)
        ? Results.Ok(b.Similares(id, Math.Clamp(k ?? 5, 1, 20)).Select(r => new { r.Producto.ProductoID, r.Producto.Nombre, r.Categoria, Similitud = Math.Round(r.Similitud, 4) }))
        : Results.NotFound()).WithSummary("Productos con contenido parecido");

app.MapGet("/productos/{id:int}/se-compran-con", (int id, int? minimo, BaseMusa db, CoCompra co) =>
    db.Productos.Any(p => p.ProductoID == id)
        ? Results.Ok(co.SeCompranCon(id, Math.Max(1, minimo ?? 2)).Select(r => new { r.Producto.ProductoID, r.Producto.Nombre, r.Juntos, Confianza = Math.Round(r.Confianza, 3), Lift = Math.Round(r.Lift, 2) }))
        : Results.NotFound()).WithSummary("Co-compra: reglas de asociación (lift)");

app.Run();

public partial class Program;
