using Musa.ML.Datos;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace Musa.ML.Ciencia;

/// <summary>Modelos de regresión comparables, todos con la misma preparación y el mismo protocolo.</summary>
public static class Regresores
{
    public const string Etiqueta = nameof(PedidoFila.LogTotal);

    public static readonly string[] Todos = ["LineaBase(media)", "Ridge(SDCA)", "Arbol(1 árbol)", "BosqueAleatorio", "Boosting(FastTree)"];

    /// <summary>One-hot de categóricas + concatenación + estandarización. Se AJUSTA dentro de cada fold (regla anti-fuga).</summary>
    public static IEstimator<ITransformer> Preparacion(MLContext ml, bool normalizar = true)
    {
        var oh = PedidoFila.Categoricas.Select(c => new InputOutputColumnPair(c + "OH", c)).ToArray();
        IEstimator<ITransformer> e = ml.Transforms.Categorical.OneHotEncoding(oh)
            .Append(ml.Transforms.Concatenate("Features", PedidoFila.Numericas.Concat(oh.Select(o => o.OutputColumnName)).ToArray()));
        return normalizar ? e.Append(ml.Transforms.NormalizeMeanVariance("Features", fixZero: false)) : e;
    }

    public static IEstimator<ITransformer> Trainer(MLContext ml, string nombre) => nombre switch
    {
        // Ridge = MSE + λ‖w‖². SDCA lo resuelve por el dual; 1 hilo => determinista.
        "Ridge(SDCA)" => ml.Regression.Trainers.Sdca(new Microsoft.ML.Trainers.SdcaRegressionTrainer.Options
        {
            LabelColumnName = Etiqueta, L2Regularization = 0.01f, // ML.NET penaliza el objetivo promediado por n: λ=0.01 ≈ alpha≈n·λ≈1.6 de scikit-learn (Ridge() del curso usa alpha=1)
            NumberOfThreads = 1, MaximumNumberOfIterations = 200,
        }),
        // "Árbol de decisión": FastTree con 1 árbol, tasa 1 y hojas pequeñas ≈ DecisionTreeRegressor
        "Arbol(1 árbol)" => ml.Regression.Trainers.FastTree(labelColumnName: Etiqueta, numberOfLeaves: 16, numberOfTrees: 1,
                                                            minimumExampleCountPerLeaf: 3, learningRate: 1.0),
        "BosqueAleatorio" => ml.Regression.Trainers.FastForest(labelColumnName: Etiqueta, numberOfLeaves: 8, numberOfTrees: 200,
                                                              minimumExampleCountPerLeaf: 5),
        "Boosting(FastTree)" => ml.Regression.Trainers.FastTree(labelColumnName: Etiqueta, numberOfLeaves: 4, numberOfTrees: 100,
                                                                minimumExampleCountPerLeaf: 8, learningRate: 0.05),
        _ => throw new ArgumentException(nombre),
    };

    /// <summary>Entrena con train y devuelve predicciones para test. La línea base predice la media de train.</summary>
    public static double[] EntrenarPredecir(IReadOnlyList<PedidoFila> filas, int[] train, int[] test, string modelo, int semilla = 42)
    {
        if (modelo.StartsWith("LineaBase"))
        {
            double media = train.Average(i => filas[i].LogTotal);
            return test.Select(_ => media).ToArray();
        }
        var ml = new MLContext(seed: semilla);
        var dtrain = ml.Data.LoadFromEnumerable(train.Select(i => filas[i]));
        var dtest = ml.Data.LoadFromEnumerable(test.Select(i => filas[i]));
        var arboles = !modelo.StartsWith("Ridge");
        var modeloAjustado = Preparacion(ml, normalizar: !arboles).Append(Trainer(ml, modelo)).Fit(dtrain);
        return modeloAjustado.Transform(dtest).GetColumn<float>("Score").Select(v => (double)v).ToArray();
    }

    /// <summary>Validación cruzada repetida: devuelve la métrica por fold para cada modelo (mismos folds para todos = comparación pareada).</summary>
    public static Dictionary<string, List<MetricasRegresion>> ValidacionCruzada(
        IReadOnlyList<PedidoFila> filas, IEnumerable<string> modelos, Func<int, IEnumerable<(int[] Train, int[] Test)>> folds, int repeticiones)
    {
        var res = modelos.ToDictionary(m => m, _ => new List<MetricasRegresion>());
        for (int r = 0; r < repeticiones; r++)
            foreach (var (tr, te) in folds(r))
            {
                var real = te.Select(i => (double)filas[i].LogTotal).ToArray();
                foreach (var m in res.Keys)
                    res[m].Add(MetricasRegresion.Calcular(real, EntrenarPredecir(filas, tr, te, m, 42 + r)));
            }
        return res;
    }

    public static string Resumen(Dictionary<string, List<MetricasRegresion>> cv)
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"  {"modelo",-20} {"MAE (log)",-18} {"RMSE (log)",-18} {"R²",-18}");
        foreach (var (m, l) in cv)
        {
            string F(Func<MetricasRegresion, double> f)
            {
                var v = l.Select(f).ToArray();
                return $"{v.Average(),7:F3} ± {Est.Desv(v),5:F3}";
            }
            sb.AppendLine($"  {m,-20} {F(x => x.Mae),-18} {F(x => x.Rmse),-18} {F(x => x.R2),-18}");
        }
        return sb.ToString();
    }
}
