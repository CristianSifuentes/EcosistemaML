using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using Musa.ML.Modelos;

namespace Musa.ML.Ciencia;

/// <summary>K-Means de ML.NET + las métricas para juzgarlo (inercia, silueta, ARI) escritas a mano.</summary>
public static class Clustering
{
    public static SchemaDefinition Esquema(int dimension)
    {
        var s = SchemaDefinition.Create(typeof(FilaVector));
        s["Features"].ColumnType = new VectorDataViewType(NumberDataViewType.Single, dimension);
        return s;
    }

    public static IDataView Cargar(MLContext ml, IReadOnlyList<float[]> x) =>
        ml.Data.LoadFromEnumerable(x.Select(v => new FilaVector { Features = v }), Esquema(x[0].Length));

    /// <summary>
    /// K-Means (k-means|| + Lloyd). NumberOfThreads = 1: con varios hilos la inicialización es paralela y el resultado
    /// cambia entre corridas aunque haya semilla (verificado). Estandarización con fixZero:false (= StandardScaler).
    /// </summary>
    public static (int[] Etiquetas, ITransformer Modelo) KMeans(IReadOnlyList<float[]> x, int k, bool estandarizar, int semilla)
    {
        var ml = new MLContext(seed: semilla);
        var dv = Cargar(ml, x);
        var kmeans = ml.Clustering.Trainers.KMeans(new KMeansTrainer.Options { FeatureColumnName = "Features", NumberOfClusters = k, NumberOfThreads = 1 });
        ITransformer modelo = estandarizar ? ml.Transforms.NormalizeMeanVariance("Features", fixZero: false).Append(kmeans).Fit(dv) : kmeans.Fit(dv);
        return (Etiquetar(ml, modelo, x), modelo);
    }

    /// <summary>Aplica un modelo de clustering ya entrenado; devuelve etiquetas 0..k−1.</summary>
    public static int[] Etiquetar(MLContext ml, ITransformer modelo, IReadOnlyList<float[]> x) =>
        modelo.Transform(Cargar(ml, x)).GetColumn<uint>("PredictedLabel").Select(c => (int)c - 1).ToArray();

    public static double[][] Estandarizar(IReadOnlyList<float[]> x)
    {
        var d = x.Select(r => r.Select(v => (double)v).ToArray()).ToArray();
        var (mu, sd) = Lineal.AjustarEscalador(d);
        return d.Select(r => Lineal.Escalar(r, mu, sd)).ToArray();
    }

    private static double Dist2(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; i++) s += (a[i] - b[i]) * (a[i] - b[i]); return s; }

    /// <summary>J = Σ ‖xᵢ − μ_c(i)‖² (lo que K-Means minimiza).</summary>
    public static double Inercia(double[][] x, int[] et)
    {
        double s = 0;
        foreach (var g in Enumerable.Range(0, x.Length).GroupBy(i => et[i]))
        {
            var c = Enumerable.Range(0, x[0].Length).Select(j => g.Average(i => x[i][j])).ToArray();
            s += g.Sum(i => Dist2(x[i], c));
        }
        return s;
    }

    /// <summary>Silueta media: s(i) = (b−a)/max(a,b); a = distancia media a su cluster, b = al cluster vecino más cercano.</summary>
    public static double Silueta(double[][] x, int[] et)
    {
        var ks = et.Distinct().ToArray();
        if (ks.Length < 2) return 0;
        double tot = 0;
        for (int i = 0; i < x.Length; i++)
        {
            var mismos = Enumerable.Range(0, x.Length).Where(j => j != i && et[j] == et[i]).ToArray();
            if (mismos.Length == 0) continue;
            double a = mismos.Average(j => Math.Sqrt(Dist2(x[i], x[j])));
            double b = ks.Where(k => k != et[i]).Min(k => Enumerable.Range(0, x.Length).Where(j => et[j] == k).Average(j => Math.Sqrt(Dist2(x[i], x[j]))));
            tot += (b - a) / Math.Max(a, b);
        }
        return tot / x.Length;
    }

    /// <summary>Índice de Rand ajustado: 1 = misma partición (aunque los nombres de cluster estén permutados), ≈0 = azar.</summary>
    public static double Ari(int[] a, int[] b)
    {
        static double C2(double n) => n * (n - 1) / 2;
        double sij = a.Zip(b).GroupBy(t => t).Sum(g => C2(g.Count()));
        double sa = a.GroupBy(v => v).Sum(g => C2(g.Count())), sb = b.GroupBy(v => v).Sum(g => C2(g.Count())), n = C2(a.Length);
        double esp = sa * sb / n, max = (sa + sb) / 2;
        return max == esp ? 1 : (sij - esp) / (max - esp);
    }
}
