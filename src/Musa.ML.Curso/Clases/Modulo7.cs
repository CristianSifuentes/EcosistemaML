using Musa.ML.Ciencia;
using Microsoft.ML;
using Microsoft.ML.Data;
using TorchSharp;
using static Musa.ML.Curso.Contexto;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Musa.ML.Curso.Clases;

/// <summary>Módulo 7 · Redes neuronales con TorchSharp (clase 19): mismo bucle que PyTorch, en C#.</summary>
public static class Modulo7
{
    /// <summary>
    /// TorchSharp-cpu 0.107 en macOS arm64: libtorch_cpu.dylib enlaza libomp por ruta absoluta de Homebrew
    /// (/opt/homebrew/opt/libomp/lib/libomp.dylib). El paquete trae su propio libomp con ESE mismo install name,
    /// así que precargarlo hace que dyld lo reutilice — sin instalar nada en el sistema.
    /// </summary>
    static Modulo7()
    {
        const string homebrew = "/opt/homebrew/opt/libomp/lib/libomp.dylib";
        var incluido = Path.Combine(AppContext.BaseDirectory, "runtimes", "osx-arm64", "native", "libomp.dylib");
        if (OperatingSystem.IsMacOS() && !File.Exists(homebrew) && File.Exists(incluido))
            System.Runtime.InteropServices.NativeLibrary.Load(incluido);
    }

    /// <summary>MLP: [Linear → ReLU] × capas → Linear(→1). La sigmoide va DENTRO de la pérdida (BCEWithLogits) por estabilidad numérica.</summary>
    public static Module<Tensor, Tensor> Mlp(int entradas, int ocultas, int capas)
    {
        var mods = new List<(string, Module<Tensor, Tensor>)>();
        int prev = entradas;
        for (int c = 0; c < capas; c++)
        {
            mods.Add(($"lin{c}", Linear(prev, ocultas)));
            mods.Add(($"relu{c}", ReLU()));
            prev = ocultas;
        }
        mods.Add(("salida", Linear(prev, 1)));
        return Sequential(mods);
    }

    /// <summary>Entrena con Adam y mini-lotes; devuelve probabilidades para test.</summary>
    public static double[] EntrenarMlp(double[][] xTr, bool[] yTr, double[][] xTe, int ocultas = 8, int capas = 1, int epocas = 200, int lote = 32, int semilla = 42)
    {
        random.manual_seed(semilla);
        using var scopeExterno = NewDisposeScope();
        var (mu, sd) = Lineal.AjustarEscalador(xTr);
        Tensor T(double[][] x) => tensor(x.SelectMany(r => Lineal.Escalar(r, mu, sd)).Select(v => (float)v).ToArray(), new long[] { x.Length, x[0].Length });
        var X = T(xTr);
        var Y = tensor(yTr.Select(b => b ? 1f : 0f).ToArray(), new long[] { yTr.Length, 1 });
        var modelo = Mlp(xTr[0].Length, ocultas, capas);
        var opt = optim.Adam(modelo.parameters(), lr: 0.01);
        var perdida = BCEWithLogitsLoss();
        var rng = new Random(semilla);
        modelo.train();
        for (int e = 0; e < epocas; e++)
        {
            var orden = Enumerable.Range(0, xTr.Length).ToArray(); rng.Shuffle(orden);
            for (int i = 0; i < orden.Length; i += lote)
            {
                using var s = NewDisposeScope();
                var idx = tensor(orden.Skip(i).Take(lote).Select(v => (long)v).ToArray());
                opt.zero_grad();                                                   // 1. limpiar gradientes del paso anterior
                var l = perdida.forward(modelo.forward(X.index_select(0, idx)), Y.index_select(0, idx)); // 2-3. forward + pérdida
                l.backward();                                                      // 4. autograd: ∂L/∂θ por regla de la cadena
                opt.step();                                                        // 5. θ ← θ − η·m̂/(√v̂+ε)
            }
        }
        modelo.eval();
        using (no_grad())
            return functional.sigmoid(modelo.forward(T(xTe))).data<float>().Select(v => (double)v).ToArray();
    }

    public static long Parametros(Module<Tensor, Tensor> m) => m.parameters().Sum(p => p.numel());

    public sealed class FilaBinaria
    {
        [VectorType] public float[] Features { get; set; } = [];
        public bool Label { get; set; }
    }

    /// <summary>Regresión logística (L-BFGS) de ML.NET como línea base lineal fuerte.</summary>
    public static double[] Logistica(double[][] xTr, bool[] yTr, double[][] xTe)
    {
        var ml = new MLContext(seed: 42);
        var schema = SchemaDefinition.Create(typeof(FilaBinaria));
        schema["Features"].ColumnType = new VectorDataViewType(NumberDataViewType.Single, xTr[0].Length);
        IDataView D(double[][] x, bool[] y) => ml.Data.LoadFromEnumerable(x.Select((r, i) => new FilaBinaria { Features = r.Select(v => (float)v).ToArray(), Label = y[i] }), schema);
        var m = ml.Transforms.NormalizeMeanVariance("Features", fixZero: false).Append(ml.BinaryClassification.Trainers.LbfgsLogisticRegression()).Fit(D(xTr, yTr));
        return m.Transform(D(xTe, new bool[xTe.Length])).GetColumn<float>("Probability").Select(v => (double)v).ToArray();
    }

    private static (double Acc, double Auc) Evaluar(double[] p, bool[] y) =>
        (p.Zip(y).Count(t => (t.First >= .5) == t.Second) / (double)y.Length, Est.Auc(p, y));

    public static void Clase19(Contexto ctx)
    {
        Titulo("Anatomía: Linear(4→8) → ReLU → Linear(8→1) → σ   (la red del curso)");
        var red = Mlp(4, 8, 1);
        Console.WriteLine($"  parámetros entrenables = {Parametros(red)}  (= 4·8+8 + 8·1+1)");
        Nota("BCEWithLogits(z, y) = max(z,0) − z·y + log(1+e^{−|z|}): la misma BCE del curso, sin calcular log(σ(z)) por separado (evita log(0)).");

        // ── Control positivo: señal no lineal conocida ──
        Titulo("Control positivo (sintético, n=400): y = 1[x₁·x₂ + 0.3·x₃ > 0]  — una interacción que una frontera lineal no puede representar");
        var rng = new Random(3);
        var xs = Enumerable.Range(0, 400).Select(_ => Enumerable.Range(0, 4).Select(_ => rng.NextDouble() * 2 - 1).ToArray()).ToArray();
        var ys = xs.Select(r => r[0] * r[1] + 0.3 * r[2] > 0).ToArray();
        var (tr, te) = Particiones.Aleatoria(xs.Length, .25, 42);
        double[][] Sel(double[][] x, int[] i) => i.Select(k => x[k]).ToArray();
        bool[] SelY(bool[] y, int[] i) => i.Select(k => y[k]).ToArray();
        var (aL, uL) = Evaluar(Logistica(Sel(xs, tr), SelY(ys, tr), Sel(xs, te)), SelY(ys, te));
        var (aM, uM) = Evaluar(EntrenarMlp(Sel(xs, tr), SelY(ys, tr), Sel(xs, te), ocultas: 16), SelY(ys, te));
        int nTe = te.Length;
        Console.WriteLine($"  línea base (clase mayoritaria) acc={Math.Max(SelY(ys, te).Count(b => b), nTe - SelY(ys, te).Count(b => b)) / (double)nTe:F3}");
        Console.WriteLine($"  logística   acc={aL:F3} IC95 [{Est.Wilson((int)Math.Round(aL * nTe), nTe).Lo:F3}, {Est.Wilson((int)Math.Round(aL * nTe), nTe).Hi:F3}]  AUC={uL:F3}");
        Console.WriteLine($"  MLP 4→16→1  acc={aM:F3} IC95 [{Est.Wilson((int)Math.Round(aM * nTe), nTe).Lo:F3}, {Est.Wilson((int)Math.Round(aM * nTe), nTe).Hi:F3}]  AUC={uM:F3}");
        Nota("Aquí la red DEBE ganar: si no, el bug está en el código. El 57% del curso venía de etiquetas aleatorias (no hay nada que aprender: el techo es ≈50%).");

        Titulo("El 'slider' de profundidad: 1–5 capas ocultas de 4 neuronas (5-fold CV estratificado, control positivo)");
        for (int capas = 1; capas <= 5; capas++)
        {
            var accs = new List<double>();
            foreach (var (a, b) in Particiones.KFoldEstratificado(ys, 5, 42))
                accs.Add(Evaluar(EntrenarMlp(Sel(xs, a), SelY(ys, a), Sel(xs, b), ocultas: 4, capas: capas, epocas: 150), SelY(ys, b)).Acc);
            Console.WriteLine($"  capas={capas}  parámetros={Parametros(Mlp(4, 4, capas)),3}  acc={accs.Average():F3} ± {Est.Desv(accs):F3}");
        }
        Nota("Más profundidad no es más precisión: con 4 neuronas por capa y ReLU, capas extra pueden 'morir' (ReLU en 0) y dificultar la optimización.");

        // ── Musa: ¿se puede anticipar una cancelación? ──
        Titulo("Datos reales de Musa: ¿predice la historia del cliente que un pedido se cancela? (25/200 = 12.5%)");
        var f = ctx.Pedidos;
        var x = f.Select(p => p.VectorNumerico()).ToArray();
        var y = f.Select(p => p.Estado == "Cancelado").ToArray();
        var oofL = new double[f.Count]; var oofM = new double[f.Count];
        foreach (var (a, b) in Particiones.KFoldEstratificado(y, 5, 42))
        {
            var pl = Logistica(Sel(x, a), SelY(y, a), Sel(x, b));
            var pm = EntrenarMlp(Sel(x, a), SelY(y, a), Sel(x, b), ocultas: 8, epocas: 100);
            for (int k = 0; k < b.Length; k++) { oofL[b[k]] = pl[k]; oofM[b[k]] = pm[k]; }
        }
        foreach (var (n, p) in new[] { ("logística", oofL), ("MLP 9→8→1", oofM) })
        {
            var bs = Est.Bootstrap(f.Count, idx => Est.Auc(idx.Select(i => p[i]).ToArray(), idx.Select(i => y[i]).ToArray()));
            Console.WriteLine($"  {n,-12} AUC out-of-fold = {bs.Est:F3}  IC95 [{bs.Lo:F3}, {bs.Hi:F3}]");
        }
        Nota("AUC=0.5 es azar. Si el IC incluye 0.5, la historia del cliente no anticipa cancelaciones en estos datos — y ninguna red lo va a cambiar.");
        Nota("Accuracy engaña con clases desbalanceadas: predecir 'nunca se cancela' da 87.5% sin aprender nada. Por eso AUC.");
    }
}
