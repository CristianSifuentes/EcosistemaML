using Microsoft.ML.Data;

namespace Musa.ML.Modelos;

/// <summary>Salida de un regresor de ML.NET (Score = ln(Total) predicho).</summary>
public sealed class Prediccion
{
    public float Score { get; set; }
}

/// <summary>Vector de tamaño variable (el tamaño se fija con una SchemaDefinition al cargar).</summary>
public sealed class FilaVector
{
    [VectorType] public float[] Features { get; set; } = [];
}

/// <summary>Entrada del modelo de segmentos: tamaño FIJO para poder usarse con PredictionEnginePool (sin SchemaDefinition).</summary>
public sealed class SegmentoEntrada
{
    public const int Dimension = 7;
    [VectorType(Dimension)] public float[] Features { get; set; } = new float[Dimension];
}

public sealed class SalidaCluster
{
    [ColumnName("PredictedLabel")] public uint Cluster { get; set; }
    [ColumnName("Score")] public float[] Distancias { get; set; } = [];
}

/// <summary>Texto de un producto (nombre + descripción) y su categoría: el corpus de NLP de Musa.</summary>
public sealed class ProductoTexto
{
    public string Texto { get; set; } = "";
    public string Categoria { get; set; } = "";
}

public sealed class PrediccionTexto
{
    [ColumnName("PredictedLabel")] public string Prediccion { get; set; } = "";
    public float[] Score { get; set; } = [];
}
