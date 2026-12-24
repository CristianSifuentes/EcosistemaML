using Musa.ML.Ciencia;
using Xunit;

namespace Musa.ML.Tests;

/// <summary>Cada fórmula escrita a mano se verifica contra un resultado conocido analíticamente o de numpy/scikit-learn.</summary>
public sealed class MatematicaTests
{
    [Fact]
    public void Pearson_es_1_para_relacion_lineal_positiva_y_menos_1_para_negativa()
    {
        double[] x = [1, 2, 3, 4, 5];
        Assert.Equal(1.0, Est.Pearson(x, x.Select(v => 3 * v + 2).ToArray()), 12);
        Assert.Equal(-1.0, Est.Pearson(x, x.Select(v => -0.5 * v).ToArray()), 12);
    }

    [Fact]
    public void FRegresion_coincide_con_la_formula_r2_sobre_1_menos_r2_por_n_menos_2()
    {
        double[] x = [1, 2, 3, 4, 5, 6], y = [2, 1, 4, 3, 6, 5];
        double r = Est.Pearson(x, y);
        Assert.Equal(r * r / (1 - r * r) * 4, Est.FRegresion(x, y), 10);
    }

    [Theory]
    [InlineData(9, 9, 0.70085, 1.0)]
    [InlineData(7, 9, 0.45258, 0.93678)]
    [InlineData(0, 10, 0.0, 0.27753)]
    public void Wilson_reproduce_valores_de_referencia(int k, int n, double lo, double hi)
    {
        var (l, h) = Est.Wilson(k, n);
        Assert.Equal(lo, l, 4);
        Assert.Equal(hi, h, 4);
    }

    [Fact]
    public void Cuantil_tipo7_coincide_con_numpy()
    {
        double[] x = [1, 2, 3, 4];
        Assert.Equal(1.75, Est.Cuantil(x, .25), 12);   // numpy.percentile([1,2,3,4], 25) = 1.75
        Assert.Equal(2.5, Est.Cuantil(x, .5), 12);
    }

    [Fact]
    public void Ridge_con_lambda_cero_recupera_coeficientes_exactos_sin_ruido()
    {
        var rng = new Random(1);
        var x = Enumerable.Range(0, 50).Select(_ => new[] { rng.NextDouble(), rng.NextDouble(), rng.NextDouble() }).ToArray();
        var y = x.Select(r => 1.5 + 2 * r[0] - 3 * r[1] + 0.5 * r[2]).ToArray();
        var beta = Lineal.Ridge(x, y, lambda: 0);
        Assert.Equal(1.5, beta[0], 8); Assert.Equal(2, beta[1], 8); Assert.Equal(-3, beta[2], 8); Assert.Equal(0.5, beta[3], 8);
    }

    [Fact]
    public void Ridge_encoge_los_coeficientes_al_crecer_lambda()
    {
        var rng = new Random(2);
        var x = Enumerable.Range(0, 40).Select(_ => new[] { rng.NextDouble() * 2 - 1 }).ToArray();
        var y = x.Select(r => 4 * r[0] + rng.NextDouble()).ToArray();
        var normas = new[] { 0.0, 10, 100, 1000 }.Select(l => Math.Abs(Lineal.Ridge(x, y, l)[1])).ToArray();
        Assert.True(normas.Zip(normas.Skip(1)).All(t => t.First > t.Second));
    }

    [Fact]
    public void Jacobi_encuentra_autovalores_de_una_matriz_conocida()
    {
        var (vals, vecs) = Lineal.EigenSimetrica(new double[,] { { 2, 1 }, { 1, 2 } });
        Assert.Equal(3, vals[0], 10); Assert.Equal(1, vals[1], 10);
        Assert.Equal(1 / Math.Sqrt(2), Math.Abs(vecs[0][0]), 10);
    }

    [Fact]
    public void Auc_vale_1_si_separa_perfecto_0_si_invierte_y_05_con_empates()
    {
        bool[] y = [false, false, true, true];
        Assert.Equal(1.0, Est.Auc([0.1, 0.2, 0.8, 0.9], y));
        Assert.Equal(0.0, Est.Auc([0.9, 0.8, 0.2, 0.1], y));
        Assert.Equal(0.5, Est.Auc([0.5, 0.5, 0.5, 0.5], y));
    }

    [Fact]
    public void R2_de_la_media_de_train_en_test_es_menos_diferencia_de_medias_al_cuadrado_sobre_varianza()
    {
        double[] yTest = [1, 2, 3, 4];
        double mediaTrain = 3;
        var m = MetricasRegresion.Calcular(yTest, yTest.Select(_ => mediaTrain).ToArray());
        double varTest = yTest.Select(v => (v - 2.5) * (v - 2.5)).Average();
        Assert.Equal(-(mediaTrain - 2.5) * (mediaTrain - 2.5) / varTest, m.R2, 12);
    }

    [Fact]
    public void Ari_es_1_para_la_misma_particion_con_nombres_permutados()
    {
        int[] a = [0, 0, 1, 1, 2, 2], b = [2, 2, 0, 0, 1, 1];
        Assert.Equal(1.0, Clustering.Ari(a, b), 12);
        Assert.True(Clustering.Ari(a, [0, 1, 2, 0, 1, 2]) < 0.1);
    }

    [Fact]
    public void Silueta_es_alta_con_clusters_bien_separados()
    {
        double[][] x = [[0, 0], [0, 0.1], [10, 10], [10, 10.1]];
        Assert.True(Clustering.Silueta(x, [0, 0, 1, 1]) > 0.95);
    }
}
