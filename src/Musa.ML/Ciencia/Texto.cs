using System.Numerics.Tensors;
using System.Text.RegularExpressions;
using Microsoft.ML;
using Microsoft.ML.Data;
using Musa.ML.Datos;
using Musa.ML.Modelos;

namespace Musa.ML.Ciencia;

/// <summary>Procesamiento de texto en español para el catálogo de Musa.</summary>
public static partial class Texto
{
    [GeneratedRegex(@"[^\p{L}\p{N}\s]")] private static partial Regex NoAlfanumerico();
    [GeneratedRegex(@"\s+")] private static partial Regex Espacios();

    /// <summary>Minúsculas, sin puntuación (incluye ¡ ¿), espacios unificados. Conserva tildes y ñ.</summary>
    public static string Limpiar(string s) => Espacios().Replace(NoAlfanumerico().Replace(s.ToLowerInvariant(), " "), " ").Trim();

    private static readonly HashSet<string> Vacias =
        ["el", "la", "los", "las", "de", "del", "en", "y", "a", "un", "una", "que", "por", "con", "para", "sobre", "al", "se", "x", "cm", "ml", "g"];

    public static HashSet<string> Tokens(string s) =>
        Limpiar(s).Split(' ').Where(t => t.Length > 1 && !Vacias.Contains(t) && !t.All(char.IsDigit)).ToHashSet();

    public static double Jaccard(HashSet<string> a, HashSet<string> b) => a.Count + b.Count == 0 ? 1 : a.Intersect(b).Count() / (double)a.Union(b).Count();

    /// <summary>Agrupa cuasi-duplicados: componentes conexas del grafo "Jaccard ≥ umbral" (union-find).</summary>
    public static int[] GruposCuasiDuplicados(IReadOnlyList<string> textos, double umbral)
    {
        var padre = Enumerable.Range(0, textos.Count).ToArray();
        int Raiz(int i) => padre[i] == i ? i : padre[i] = Raiz(padre[i]);
        var tok = textos.Select(Tokens).ToArray();
        for (int i = 0; i < textos.Count; i++)
            for (int j = i + 1; j < textos.Count; j++)
                if (Jaccard(tok[i], tok[j]) >= umbral) padre[Raiz(i)] = Raiz(j);
        return Enumerable.Range(0, textos.Count).Select(Raiz).ToArray();
    }

    /// <summary>Corpus: un documento por producto = nombre + descripción, etiquetado con su categoría.</summary>
    public static List<(Producto Producto, ProductoTexto Doc)> Corpus(BaseMusa m)
    {
        var cat = m.Categorias.ToDictionary(c => c.CategoriaID, c => c.Nombre);
        return m.Productos.Select(p => (p, new ProductoTexto { Texto = $"{p.Nombre}. {p.Descripcion}", Categoria = cat[p.CategoriaID] })).ToList();
    }

    /// <summary>FeaturizeText: n-gramas de palabras (1–2) y de caracteres (1–3), ponderados y normalizados L2.</summary>
    public static IEstimator<ITransformer> Featurizar(MLContext ml) =>
        ml.Transforms.Text.FeaturizeText("Features", nameof(ProductoTexto.Texto));

    /// <summary>Clasificador de categoría: FeaturizeText + regresión logística multinomial (SDCA MaxEnt).</summary>
    public static ITransformer EntrenarClasificador(MLContext ml, IEnumerable<ProductoTexto> docs) =>
        ml.Transforms.Conversion.MapValueToKey("Label", nameof(ProductoTexto.Categoria))
          .Append(Featurizar(ml))
          .Append(ml.MulticlassClassification.Trainers.SdcaMaximumEntropy(new Microsoft.ML.Trainers.SdcaMaximumEntropyMulticlassTrainer.Options { NumberOfThreads = 1 }))
          .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"))
          .Fit(ml.Data.LoadFromEnumerable(docs));
}

/// <summary>
/// Buscador semántico-léxico del catálogo: vectores de FeaturizeText (normalizados L2) + similitud coseno con
/// System.Numerics.Tensors.TensorPrimitives (SIMD). Con vectores unitarios, coseno = producto punto.
/// Los n-gramas de caracteres toleran plurales, tildes y errores de tipeo ("acuarelas", "oleo").
/// </summary>
public sealed class BuscadorProductos
{
    private readonly MLContext _ml = new(seed: 42);
    private readonly ITransformer _featurizador;
    private readonly List<(Producto Producto, string Categoria, float[] Vector)> _indice;

    public BuscadorProductos(BaseMusa m)
    {
        var corpus = Texto.Corpus(m);
        var data = _ml.Data.LoadFromEnumerable(corpus.Select(c => c.Doc));
        _featurizador = Texto.Featurizar(_ml).Fit(data);
        var vectores = _featurizador.Transform(data).GetColumn<float[]>("Features").ToList();
        _indice = corpus.Select((c, i) => (c.Producto, c.Doc.Categoria, vectores[i])).ToList();
    }

    public IReadOnlyList<(Producto Producto, string Categoria, double Similitud)> Buscar(string consulta, int k = 5)
    {
        var q = _featurizador.Transform(_ml.Data.LoadFromEnumerable(new[] { new ProductoTexto { Texto = consulta } }))
                             .GetColumn<float[]>("Features").First();
        return _indice.Select(e => (e.Producto, e.Categoria, Similitud: (double)Coseno(q, e.Vector)))
                      .OrderByDescending(r => r.Similitud).Take(k).ToList();
    }

    public IReadOnlyList<(Producto Producto, string Categoria, double Similitud)> Similares(int productoId, int k = 5)
    {
        var v = _indice.First(e => e.Producto.ProductoID == productoId).Vector;
        return _indice.Where(e => e.Producto.ProductoID != productoId)
                      .Select(e => (e.Producto, e.Categoria, Similitud: (double)Coseno(v, e.Vector)))
                      .OrderByDescending(r => r.Similitud).Take(k).ToList();
    }

    private static float Coseno(float[] a, float[] b)
    {
        float na = TensorPrimitives.Norm(a), nb = TensorPrimitives.Norm(b);
        return na == 0 || nb == 0 ? 0 : TensorPrimitives.Dot(a, b) / (na * nb);
    }
}
