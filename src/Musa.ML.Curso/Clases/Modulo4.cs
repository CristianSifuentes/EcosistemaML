using Musa.ML.Ciencia;
using Musa.ML.Datos;
using Microsoft.ML;
using Microsoft.ML.Data;
using Musa.ML.Modelos;
using static Musa.ML.Curso.Contexto;

namespace Musa.ML.Curso.Clases;

/// <summary>Módulo 4 · Modelado predictivo supervisado (clases 10–14) sobre el ticket de Musa.</summary>
public static class Modulo4
{
    private static double[] Y(IReadOnlyList<PedidoFila> f, int[] idx) => idx.Select(i => (double)f[i].LogTotal).ToArray();

    /// <summary>Ridge en forma cerrada sobre features numéricas estandarizadas (rápido: permite cientos de repeticiones).</summary>
    private static double[] RidgeRapido(IReadOnlyList<PedidoFila> f, int[] tr, int[] te, double lambda = 1)
    {
        var xtr = tr.Select(i => f[i].VectorNumerico()).ToArray();
        var (mu, sd) = Lineal.AjustarEscalador(xtr);
        var beta = Lineal.Ridge(xtr.Select(r => Lineal.Escalar(r, mu, sd)).ToArray(), Y(f, tr), lambda);
        return te.Select(i => Lineal.Predecir(beta, Lineal.Escalar(f[i].VectorNumerico(), mu, sd))).ToArray();
    }

    // ─────────────────────────────── Clase 10 ───────────────────────────────
    public static void Clase10(Contexto ctx)
    {
        var f = ctx.Pedidos;
        var (tr, te) = Particiones.Aleatoria(f.Count, .2, 42);
        Titulo($"train_test_split 80/20 (semilla 42): train={tr.Length}, test={te.Length}");

        Titulo("El 'slider' de test_size, pero midiendo: 50 semillas por tamaño (ridge, MAE en ln)");
        foreach (var frac in new[] { .1, .2, .3, .5 })
        {
            var maes = Enumerable.Range(0, 50).Select(s =>
            {
                var (a, b) = Particiones.Aleatoria(f.Count, frac, s);
                return MetricasRegresion.Calcular(Y(f, b), RidgeRapido(f, a, b)).Mae;
            }).ToArray();
            Console.WriteLine($"  test={frac:P0} (n={(int)Math.Round(f.Count * frac),3})  MAE media={maes.Average():F3}  desv entre semillas={Est.Desv(maes):F3}  rango=[{maes.Min():F3}, {maes.Max():F3}]");
        }
        Nota("Con n=200, UNA partición es una muestra ruidosa: la semilla mueve el MAE tanto como cambiar de modelo. Por eso CV repetida (clase 14).");

        Titulo("¿Qué hipótesis de producción encarna cada partición?");
        var clientesTrain = tr.Select(i => f[i].ClienteKey).ToHashSet();
        Console.WriteLine($"  Aleatoria: {te.Count(i => clientesTrain.Contains(f[i].ClienteKey))}/{te.Length} pedidos de test son de clientes que ya están en train.");
        var fechas = f.Select(x => x.Fecha).ToArray();
        var (tTr, tTe) = Particiones.Temporal(fechas, new DateTime(2024, 7, 1));
        var cvGrupo = Particiones.GrupoKFold(f.Select(x => x.ClienteKey).ToArray(), 5, 42).ToList();
        void Linea(string n, int[] a, int[] b)
        {
            var mr = MetricasRegresion.Calcular(Y(f, b), RidgeRapido(f, a, b));
            var mb = MetricasRegresion.Calcular(Y(f, b), b.Select(_ => Y(f, a).Average()).ToArray());
            Console.WriteLine($"  {n,-44} train={a.Length,3} test={b.Length,3}  ridge MAE={mr.Mae:F3} R²={mr.R2,6:F3} | línea base MAE={mb.Mae:F3}");
        }
        Linea("Aleatoria 80/20", tr, te);
        Linea("Temporal (train < 2024-07-01 ≤ test)", tTr, tTe);
        Linea("Por cliente (fold 1 de GroupKFold-5)", cvGrupo[0].Train, cvGrupo[0].Test);
        Nota("Aleatoria = 'pedidos futuros de clientes conocidos, intercalados en el tiempo'. Temporal = 'el próximo semestre'. Por cliente = 'clientes nuevos'.");
        Nota("La pregunta de negocio decide la partición; la partición decide qué significa el número.");
    }

    // ─────────────────────────────── Clase 11 ───────────────────────────────
    public static void Clase11(Contexto ctx)
    {
        var f = ctx.Pedidos;
        var (tr, te) = Particiones.Aleatoria(f.Count, .2, 42);

        Titulo("OLS a mano: β = (XᵀX)⁻¹Xᵀy sobre features estandarizadas (coeficiente = Δ ln(Total) por +1 desviación estándar)");
        var xtr = tr.Select(i => f[i].VectorNumerico()).ToArray();
        var (mu, sd) = Lineal.AjustarEscalador(xtr);
        var xs = xtr.Select(r => Lineal.Escalar(r, mu, sd)).ToArray();
        var ols = Lineal.Ridge(xs, Y(f, tr), lambda: 0);
        Console.WriteLine($"  intercepto β₀ = {ols[0]:F4}  (= media de ln(Total) en train ≈ {Y(f, tr).Average():F4}, porque X está centrada)");
        Console.Write(Grafico.Barras(PedidoFila.Numericas.Select((n, j) => (n, ols[j + 1])).OrderByDescending(t => Math.Abs(t.Item2)), formato: "+0.000;-0.000"));
        Console.WriteLine("  En escala de dinero: +1 desv. en una feature multiplica el ticket por e^β (p.ej. β=0.10 ⇒ ×1.105, +10.5%).");

        Titulo("Ridge con ML.NET (SDCA, L2=0.01) sobre numéricas + one-hot");
        var ml = new MLContext(seed: 42);
        var modelo = Regresores.Preparacion(ml).Append(Regresores.Trainer(ml, "Ridge(SDCA)")).Fit(ml.Data.LoadFromEnumerable(tr.Select(i => f[i])));
        var pesos = ((ISingleFeaturePredictionTransformer<Microsoft.ML.Trainers.LinearRegressionModelParameters>)modelo.LastTransformer).Model.Weights.ToArray();
        var datosTr = modelo.Transform(ml.Data.LoadFromEnumerable(tr.Select(i => f[i])));
        VBuffer<ReadOnlyMemory<char>> slots = default;
        datosTr.Schema["Features"].GetSlotNames(ref slots);
        var nombres = slots.DenseValues().Select(s => s.ToString()).ToArray();
        Console.Write(Grafico.Barras(nombres.Zip(pesos).OrderByDescending(t => Math.Abs(t.Second)).Take(10).Select(t => (t.First, (double)t.Second)), formato: "+0.000;-0.000"));

        var pred = modelo.Transform(ml.Data.LoadFromEnumerable(te.Select(i => f[i]))).GetColumn<float>("Score").Select(v => (double)v).ToArray();
        var real = Y(f, te);
        Titulo("Predicción vs realidad en test (10 filas) — en dinero con corrección de retransformación");
        // exp(E[ln y]) estima la MEDIANA, no la media: el 'smearing' de Duan corrige multiplicando por media(e^residuo) de train
        var predTr = datosTr.GetColumn<float>("Score").ToArray();
        double smearing = tr.Select((i, k) => Math.Exp(f[i].LogTotal - predTr[k])).Average();
        Console.WriteLine($"  factor de smearing de Duan = {smearing:F3}");
        Console.WriteLine($"  {"real $",10} {"pred $ (mediana)",17} {"pred $ (media)",15}");
        for (int k = 0; k < 10; k++) Console.WriteLine($"  {Math.Exp(real[k]),10:F0} {Math.Exp(pred[k]),17:F0} {Math.Exp(pred[k]) * smearing,15:F0}");

        Titulo("Dispersión predicho vs real (ln) — los puntos deberían seguir la diagonal ·");
        Console.Write(Grafico.Dispersion(real, pred, ejeX: "real ln(Total)", ejeY: "predicho", diagonal: true, alto: 16));
        Nota("Una nube horizontal = el modelo predice casi lo mismo para todos ≈ línea base. Eso es lo que esperábamos desde la clase 6 (|r| pequeños).");

        Titulo("El 'slider' del entrenador: ¿qué ticket esperamos según historia del cliente?");
        var plantilla = f[te[0]];
        foreach (var previos in new[] { 0f, 2f, 5f })
            foreach (var tk in new[] { 6.0f, 7.0f, 8.0f })
            {
                var caso = new PedidoFila
                {
                    TipoCliente = plantilla.TipoCliente, PaisCliente = plantilla.PaisCliente, DiaSemana = plantilla.DiaSemana,
                    MismoPais = 1, MesSin = plantilla.MesSin, MesCos = plantilla.MesCos, Hora = 12, AntiguedadAnios = 1.5f,
                    PedidosPrevios = previos, SinHistoria = previos == 0 ? 1 : 0, LogTicketPrevio = previos == 0 ? 0 : tk,
                    LogDiasDesdeUltimo = previos == 0 ? 0 : (float)Math.Log(91),
                };
                var p = ml.Model.CreatePredictionEngine<PedidoFila, Prediccion>(modelo).Predict(caso).Score;
                Console.WriteLine($"  previos={previos} ticket previo≈${(previos == 0 ? 0 : Math.Exp(tk)),6:F0} → ticket esperado ≈ ${Math.Exp(p) * smearing,7:F0}");
                if (previos == 0) break;
            }
    }


    // ─────────────────────────────── Clase 12 ───────────────────────────────
    public static void Clase12(Contexto ctx)
    {
        var f = ctx.Pedidos;
        var (tr, te) = Particiones.Aleatoria(f.Count, .2, 42);
        var real = Y(f, te);
        var pr = Regresores.EntrenarPredecir(f, tr, te, "Ridge(SDCA)");
        var pb = Regresores.EntrenarPredecir(f, tr, te, "LineaBase(media)");

        Titulo("Las cuatro métricas (test 20%, escala ln)");
        Console.WriteLine($"  Ridge       {MetricasRegresion.Calcular(real, pr)}");
        Console.WriteLine($"  Línea base  {MetricasRegresion.Calcular(real, pb)}");
        Nota("MAE en ln ≈ error relativo típico: MAE=0.8 ⇒ el ticket real suele estar a ×e^0.8 ≈ ×2.2 (o ÷2.2) de lo predicho.");

        Titulo("Intervalos bootstrap (2000 remuestreos del test) — ¿el modelo le gana a la línea base?");
        double Mae(int[] idx, double[] p) => idx.Average(i => Math.Abs(real[i] - p[i]));
        var bMae = Est.Bootstrap(te.Length, idx => Mae(idx, pr));
        var bDif = Est.Bootstrap(te.Length, idx => Mae(idx, pb) - Mae(idx, pr));
        var bR2 = Est.Bootstrap(te.Length, idx => MetricasRegresion.Calcular(idx.Select(i => real[i]).ToArray(), idx.Select(i => pr[i]).ToArray()).R2);
        Console.WriteLine($"  MAE ridge                 = {bMae.Est:F3}  IC95 [{bMae.Lo:F3}, {bMae.Hi:F3}]");
        Console.WriteLine($"  R² ridge                  = {bR2.Est:F3}  IC95 [{bR2.Lo:F3}, {bR2.Hi:F3}]");
        Console.WriteLine($"  MAE(base) − MAE(ridge)    = {bDif.Est:F3}  IC95 [{bDif.Lo:F3}, {bDif.Hi:F3}]  (pareado: mismas filas)");
        Nota(bDif.Lo > 0 ? "El IC de la mejora excluye 0: el modelo supera a la línea base en este test." : "El IC de la mejora incluye 0: con 40 pedidos de test no hay evidencia de que el modelo supere a predecir la media.");

        Titulo("Residuos (real − predicho): ¿centrados y sin patrón?");
        var res = real.Zip(pr, (a, b) => a - b).ToArray();
        Console.Write(Grafico.Histograma(res, 10, formato: "F2"));
        Console.WriteLine($"  media residuo={res.Average():F3}  (≈0 ⇒ sin sesgo sistemático)  corr(residuo, predicho)={Est.Pearson(res, pr):F3}");

        Titulo("Umbral de aceptación del negocio (variable de entorno UMBRAL_MAE, por defecto 0.80 en ln)");
        double umbral = double.TryParse(Environment.GetEnvironmentVariable("UMBRAL_MAE"), System.Globalization.CultureInfo.InvariantCulture, out var u) ? u : 0.80;
        Console.WriteLine($"  umbral={umbral:F2}  MAE={bMae.Est:F3}  peor caso plausible (IC alto)={bMae.Hi:F3} ⇒ " +
                          (bMae.Hi <= umbral ? "ACEPTABLE incluso en el peor caso" : bMae.Est <= umbral ? "aceptable en promedio, NO garantizado" : "NO aceptable"));
        Nota("Decidir con el extremo del intervalo, no con el punto: el slider del curso convertido en una decisión con riesgo explícito.");
    }

    // ─────────────────────────────── Clase 13 ───────────────────────────────
    public static void Clase13(Contexto ctx)
    {
        var f = ctx.Pedidos;
        Titulo("R² = 1 − SSE/SST: 'cuánto mejor que predecir la media DEL CONJUNTO EVALUADO'");
        var (tr, te) = Particiones.Aleatoria(f.Count, .2, 42);
        double mTr = Y(f, tr).Average(), mTe = Y(f, te).Average();
        var yTe = Y(f, te);
        double varTe = yTe.Select(v => (v - mTe) * (v - mTe)).Average();
        Console.WriteLine($"  Línea base que predice la media de TRAIN ({mTr:F3}) evaluada en test (media {mTe:F3}):");
        Console.WriteLine($"  R² = −(ȳ_train − ȳ_test)² / var_test = {-(mTr - mTe) * (mTr - mTe) / varTe:F4}  (calculado: {MetricasRegresion.Calcular(yTe, te.Select(_ => mTr).ToArray()).R2:F4})");
        Nota("Por eso un R² ligeramente negativo en test (el −0.03 del curso) significa 'igual que la media', no 'catástrofe'. Lo grave es negativo y grande.");

        Titulo("R² en train vs test: el sobreajuste tiene firma");
        foreach (var mdl in new[] { "Ridge(SDCA)", "Arbol(1 árbol)", "Boosting(FastTree)" })
        {
            var enTr = MetricasRegresion.Calcular(Y(f, tr), Regresores.EntrenarPredecir(f, tr, tr, mdl)).R2;
            var enTe = MetricasRegresion.Calcular(Y(f, te), Regresores.EntrenarPredecir(f, tr, te, mdl)).R2;
            Console.WriteLine($"  {mdl,-20} R² train={enTr,6:F3}  R² test={enTe,6:F3}  brecha={enTr - enTe,6:F3}");
        }
        Nota("Brecha grande = el modelo aprendió particularidades de train (varianza). Ambos bajos y juntos = no hay señal o el modelo es muy simple (sesgo).");

        Titulo("R² depende de la varianza del objetivo, no solo del modelo");
        var reg = Enumerable.Range(0, f.Count).Where(i => f[i].TipoCliente == f.GroupBy(x => x.TipoCliente).OrderByDescending(g => g.Count()).First().Key).ToArray();
        Console.WriteLine($"  desv ln(Total) todos={Est.Desv(f.Select(x => (double)x.LogTotal).ToArray()):F3}  solo tipo más frecuente={Est.Desv(reg.Select(i => (double)f[i].LogTotal).ToArray()):F3}");
        Nota("El mismo MAE da R² distinto en poblaciones más o menos homogéneas. Reporta MAE/RMSE en unidades del negocio junto al R².");
        Nota("Las 'franjas' (R²<0 malo, 0–0.3 bajo, >0.3 aceptable) son convenciones de dominio, no matemática: en finanzas 0.05 puede valer millones.");

        Titulo("Camino de regularización: R² de CV (5×5) vs λ del ridge (escala scikit-learn: ‖y−Xβ‖² + λ‖β‖²)");
        foreach (var lambda in new[] { 0.0, 1, 10, 100, 1000, 10000 })
        {
            var r2 = new List<double>();
            for (int rep = 0; rep < 5; rep++)
                foreach (var (a, b) in Particiones.KFold(f.Count, 5, rep))
                    r2.Add(MetricasRegresion.Calcular(Y(f, b), RidgeRapido(f, a, b, lambda)).R2);
            Console.WriteLine($"  λ={lambda,6}  R²={r2.Average(),7:F3} ± {Est.Desv(r2):F3}  {new string('█', Math.Max(0, (int)Math.Round((r2.Average() + 0.3) * 100)))}");
        }
        Nota("λ→∞ encoge todos los β a 0 ⇒ el modelo converge a la línea base (R²≈0). Si el mejor λ es 'infinito', los datos están diciendo: no hay señal lineal aprovechable.");
        Nota("Sesgo–varianza en vivo: sin señal, cualquier varianza que el modelo agregue es puro costo; la regularización compra estabilidad con sesgo.");
    }

    // ─────────────────────────────── Clase 14 ───────────────────────────────
    public static void Clase14(Contexto ctx)
    {
        var f = ctx.Pedidos;
        Titulo("Torneo honesto en Musa: 5×5 validación cruzada repetida, mismos folds para todos (pareado)");
        var cv = Regresores.ValidacionCruzada(f, Regresores.Todos, r => Particiones.KFold(f.Count, 5, r), repeticiones: 5);
        Console.Write(Regresores.Resumen(cv));
        var dif = cv["Arbol(1 árbol)"].Zip(cv["Ridge(SDCA)"], (a, b) => a.Mae - b.Mae).ToArray();
        double se = Est.Desv(dif) / Math.Sqrt(dif.Length);
        Console.WriteLine($"  MAE(árbol) − MAE(ridge) por fold: media={dif.Average():F3}, error estándar ingenuo={se:F3} (los folds comparten datos: la incertidumbre real es mayor)");

        Titulo("Controles positivos: ¿el método detecta una diferencia cuando SÍ existe? (n=200, ruido σ=0.5)");
        var rng = new Random(1);
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
        var lin = Enumerable.Range(0, 200).Select(_ => { double a = rng.NextDouble() * 4 - 2, b = rng.NextDouble() * 4 - 2; return (a, b, y: 0.8 * a - 0.5 * b + 0.5 * Normal()); }).ToArray();
        var esc = Enumerable.Range(0, 200).Select(_ => { double a = rng.NextDouble() * 4 - 2, b = rng.NextDouble() * 4 - 2; return (a, b, y: (a > 0 && b > 0 ? 2.0 : a > 0 ? -1.0 : 0.0) + 0.5 * Normal()); }).ToArray();
        foreach (var (nombre, datos) in new[] { ("Verdad LINEAL y = 0.8a − 0.5b + ε", lin), ("Verdad en ESCALONES con interacción a>0 ∧ b>0", esc) })
        {
            var r = new Dictionary<string, List<double>> { ["Ridge"] = [], ["Árbol"] = [] };
            for (int rep = 0; rep < 3; rep++)
                foreach (var (a, b) in Particiones.KFold(datos.Length, 5, rep))
                {
                    var real = b.Select(i => datos[i].y).ToArray();
                    r["Ridge"].Add(MetricasRegresion.Calcular(real, Sintetico(datos, a, b, arbol: false)).Mae);
                    r["Árbol"].Add(MetricasRegresion.Calcular(real, Sintetico(datos, a, b, arbol: true)).Mae);
                }
            Console.WriteLine($"  {nombre,-48} MAE ridge={r["Ridge"].Average():F3}  MAE árbol={r["Árbol"].Average():F3}  (piso teórico σ√(2/π)={0.5 * Math.Sqrt(2 / Math.PI):F3})");
        }
        Nota("El método sí distingue: con verdad lineal gana ridge; con escalones gana el árbol. Si en Musa ninguno se separa de la línea base, la conclusión es sobre los DATOS, no sobre el método.");
        Nota("Lección que corrige al curso: 'R² negativo ⇒ la relación no es lineal ⇒ usa un árbol' es un salto. R² ≈ 0 también ocurre cuando no hay señal; un árbol con un test de 20 filas puede 'ganar' por azar.");
    }

    private sealed class SintFila { public float A { get; set; } public float B { get; set; } public float Label { get; set; } }

    private static double[] Sintetico((double a, double b, double y)[] d, int[] tr, int[] te, bool arbol)
    {
        var ml = new MLContext(seed: 42);
        IDataView Carga(int[] idx) => ml.Data.LoadFromEnumerable(idx.Select(i => new SintFila { A = (float)d[i].a, B = (float)d[i].b, Label = (float)d[i].y }));
        IEstimator<ITransformer> p = ml.Transforms.Concatenate("Features", "A", "B");
        p = arbol
            ? p.Append(ml.Regression.Trainers.FastTree(numberOfLeaves: 16, numberOfTrees: 1, minimumExampleCountPerLeaf: 3, learningRate: 1.0))
            : p.Append(ml.Transforms.NormalizeMeanVariance("Features", fixZero: false)).Append(ml.Regression.Trainers.Sdca(new Microsoft.ML.Trainers.SdcaRegressionTrainer.Options { L2Regularization = 0.01f, NumberOfThreads = 1 }));
        return p.Fit(Carga(tr)).Transform(Carga(te)).GetColumn<float>("Score").Select(v => (double)v).ToArray();
    }
}
