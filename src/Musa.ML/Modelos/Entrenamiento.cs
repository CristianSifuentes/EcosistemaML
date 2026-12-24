using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Trainers;
using Musa.ML.Ciencia;
using Musa.ML.Datos;

namespace Musa.ML.Modelos;

/// <summary>Nombres de los artefactos que produce la clase 18 y consume la API.</summary>
public static class Artefactos
{
    public const string Ticket = "musa_ticket.zip";
    public const string TicketOnnx = "musa_ticket.onnx";
    public const string Segmentos = "musa_segmentos.zip";
    public const string Manifiesto = "manifest.json";
}

/// <summary>Manifiesto (model card mínima): lo que hace reproducible y auditable a un modelo.</summary>
public sealed record Manifiesto(
    string Creado, int Semilla, string MlNet, string OnnxRuntime,
    TicketInfo Ticket, SegmentosInfo Segmentos, Dictionary<string, string> DatosSha256)
{
    public static readonly JsonSerializerOptions Json = new() { WriteIndented = true };
    public void Guardar(string dir) => File.WriteAllText(Path.Combine(dir, Artefactos.Manifiesto), JsonSerializer.Serialize(this, Json));
    public static Manifiesto Leer(string dir) =>
        JsonSerializer.Deserialize<Manifiesto>(File.ReadAllText(Path.Combine(dir, Artefactos.Manifiesto)))
        ?? throw new InvalidDataException("manifest.json vacío");
}

public sealed record TicketInfo(
    string Objetivo, string[] FeaturesNumericas, string[] FeaturesCategoricas, string Regla,
    double SmearingDuan, double CvMaeLn, double CvMaeLnLineaBase, double CvR2, bool SuperaLineaBase,
    double MediaLnTotal, double ParidadOnnxMaxAbs);

public sealed record SegmentosInfo(string Corte, string[] Features, int K, string[] Perfiles);

public static class Entrenamiento
{
    /// <summary>Ticket: one-hot → concatenar → estandarizar (fixZero:false) → ridge por SDCA (1 hilo, λ=0.01 ≈ alpha≈1.6 de sklearn).</summary>
    public static ITransformer EntrenarTicket(MLContext ml, IEnumerable<PedidoFila> filas) =>
        Regresores.Preparacion(ml).Append(Regresores.Trainer(ml, "Ridge(SDCA)")).Fit(ml.Data.LoadFromEnumerable(filas));

    /// <summary>Segmentos de clientes: estandarizar → K-Means (1 hilo para que sea reproducible).</summary>
    public static ITransformer EntrenarSegmentos(MLContext ml, IReadOnlyList<PerfilCliente> perfiles, int k) =>
        ml.Transforms.NormalizeMeanVariance("Features", fixZero: false)
          .Append(ml.Clustering.Trainers.KMeans(new KMeansTrainer.Options { FeatureColumnName = "Features", NumberOfClusters = k, NumberOfThreads = 1 }))
          .Fit(CargarSegmentos(ml, perfiles));

    public static IDataView CargarSegmentos(MLContext ml, IEnumerable<PerfilCliente> perfiles) =>
        ml.Data.LoadFromEnumerable(perfiles.Select(p => new SegmentoEntrada { Features = p.Vector() }));

    /// <summary>Exporta un modelo de ML.NET a ONNX (Microsoft.ML.OnnxConverter): mismo grafo, ejecutable con ONNX Runtime en cualquier plataforma.</summary>
    public static void ExportarOnnx(MLContext ml, ITransformer modelo, IDataView muestra, string ruta)
    {
        using var fs = File.Create(ruta);
        ml.Model.ConvertToOnnx(modelo, muestra, fs);
    }

    public static string Sha256Corto(string ruta) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(ruta)))[..16];
}

/// <summary>
/// Inferencia del ticket con ONNX Runtime (sin ML.NET en tiempo de ejecución). InferenceSession es thread-safe y cara de
/// crear ⇒ una por proceso (singleton). Las entradas del grafo exportado por ML.NET son las columnas del IDataView,
/// cada una un tensor [N,1]; se rellenan por reflexión desde PedidoFila, validando el contrato al construir.
/// </summary>
public sealed class TicketOnnx : IDisposable
{
    private readonly InferenceSession _sesion;
    private readonly string _salida;
    private readonly List<(string Nombre, PropertyInfo Propiedad, bool EsTexto)> _entradas = [];

    public TicketOnnx(string ruta)
    {
        // LogSeverityLevel = Error: el grafo de ML.NET declara salidas one-hot [-1,1,k] y ORT infiere [-1,k]; ORT lo resuelve ("lenient merge") y avisa por cada una.
        _sesion = new InferenceSession(ruta, new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL, LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR });
        foreach (var (nombre, meta) in _sesion.InputMetadata)
        {
            var prop = typeof(PedidoFila).GetProperty(nombre)
                       ?? throw new InvalidDataException($"El grafo ONNX pide la entrada '{nombre}', que PedidoFila no tiene: contrato roto.");
            _entradas.Add((nombre, prop, meta.ElementDataType == TensorElementType.String));
        }
        _salida = _sesion.OutputNames.FirstOrDefault(n => n.StartsWith("Score", StringComparison.Ordinal))
                  ?? throw new InvalidDataException("El grafo ONNX no tiene salida Score.");
    }

    public IReadOnlyList<string> Entradas => _entradas.Select(e => e.Nombre).ToList();

    public float[] Predecir(IReadOnlyList<PedidoFila> filas)
    {
        var valores = new List<OrtValue>();
        try
        {
            var entradas = new Dictionary<string, OrtValue>();
            var forma = new long[] { filas.Count, 1 };
            foreach (var (nombre, prop, esTexto) in _entradas)
            {
                OrtValue v;
                if (esTexto)
                {
                    v = OrtValue.CreateTensorWithEmptyStrings(OrtAllocator.DefaultInstance, forma);
                    for (int i = 0; i < filas.Count; i++) v.StringTensorSetElementAt((string?)prop.GetValue(filas[i]) ?? "", i);
                }
                else
                    v = OrtValue.CreateTensorValueFromMemory(filas.Select(f => Convert.ToSingle(prop.GetValue(f))).ToArray(), forma);
                valores.Add(v);
                entradas[nombre] = v;
            }
            using var opciones = new RunOptions();
            using var res = _sesion.Run(opciones, entradas, [_salida]);
            return res[0].GetTensorDataAsSpan<float>().ToArray();
        }
        finally { foreach (var v in valores) v.Dispose(); }
    }

    public void Dispose() => _sesion.Dispose();
}
