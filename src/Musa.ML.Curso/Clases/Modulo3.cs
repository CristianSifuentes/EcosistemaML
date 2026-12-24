using System.Globalization;
using System.Text;
using Musa.ML.Ciencia;
using Musa.ML.Datos;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers.FastTree;
using static Musa.ML.Curso.Contexto;

namespace Musa.ML.Curso.Clases;

/// <summary>Módulo 3 · Ingeniería y selección de características (clases 8–9).</summary>
public static class Modulo3
{
    // ─────────────────────────────── Clase 8 ───────────────────────────────
    public static void Clase08(Contexto ctx)
    {
        var f = ctx.Pedidos; var m = ctx.Musa;

        Titulo("Features as-of: el pedido visto desde el instante en que ocurre");
        Console.WriteLine($"  {"PedidoID",8} {"Fecha",-17} {"Tipo",-10} {"País",4} {"Mismo",5} {"Prev",4} {"lnTkPrev",8} {"lnDías",6} {"Antig",5} {"ln(Total)",9}");
        foreach (var x in f.Where(x => x.ClienteKey == f.GroupBy(z => z.ClienteKey).OrderByDescending(g => g.Count()).First().Key))
            Console.WriteLine($"  {x.PedidoID,8} {x.Fecha:yyyy-MM-dd HH:mm} {x.TipoCliente,-10} {x.PaisCliente,4} {x.MismoPais,5} {x.PedidosPrevios,4} {x.LogTicketPrevio,8:F3} {x.LogDiasDesdeUltimo,6:F2} {x.AntiguedadAnios,5:F2} {x.LogTotal,9:F3}");
        Nota("Mismo cliente a lo largo del tiempo: PedidosPrevios crece, LogTicketPrevio es la media de lo YA ocurrido. Nada mira al futuro.");
        Nota("Mes como (sin, cos): un círculo — diciembre (12) y enero (1) quedan vecinos; como número 1..12 estarían en extremos opuestos.");

        Titulo("Experimento: ¿cuánto 'mejora' un modelo si dejamos entrar una fuga?");
        var sumaDetalle = m.Detalles.GroupBy(d => d.PedidoID).ToDictionary(g => g.Key, g => Math.Log((double)g.Sum(d => d.Cantidad * d.PrecioUnitario)));
        var ticketTodo = f.GroupBy(x => x.ClienteKey).ToDictionary(g => g.Key, g => g.Average(x => (double)x.LogTotal)); // ¡incluye el propio pedido y el futuro!
        var conteoTodo = f.GroupBy(x => x.ClienteKey).ToDictionary(g => g.Key, g => (double)g.Count());
        var variantes = new (string Nombre, Func<PedidoFila, double[]> X)[]
        {
            ("as-of (honesto)", x => x.VectorNumerico()),
            ("+ nº pedidos del cliente (todo el histórico)", x => [.. x.VectorNumerico(), conteoTodo[x.ClienteKey]]),
            ("+ ticket medio del cliente (incluye este pedido)", x => [.. x.VectorNumerico(), ticketTodo[x.ClienteKey]]),
            ("+ ln Σ líneas del pedido (es el objetivo)", x => [.. x.VectorNumerico(), sumaDetalle[x.PedidoID]]),
        };
        foreach (var (nombre, fx) in variantes)
        {
            var r2 = new List<double>();
            for (int rep = 0; rep < 5; rep++)
                foreach (var (tr, te) in Particiones.KFold(f.Count, 5, rep))
                {
                    var xtr = tr.Select(i => fx(f[i])).ToArray();
                    var (mu, sd) = Lineal.AjustarEscalador(xtr);
                    var beta = Lineal.Ridge(xtr.Select(r => Lineal.Escalar(r, mu, sd)).ToArray(), tr.Select(i => (double)f[i].LogTotal).ToArray(), lambda: 1);
                    var pred = te.Select(i => Lineal.Predecir(beta, Lineal.Escalar(fx(f[i]), mu, sd))).ToArray();
                    r2.Add(MetricasRegresion.Calcular(te.Select(i => (double)f[i].LogTotal).ToArray(), pred).R2);
                }
            Console.WriteLine($"  {nombre,-50} R² CV(5×5) = {r2.Average(),6:F3} ± {Est.Desv(r2),5:F3}");
        }
        Nota("El ticket medio 'de todo el histórico' contiene el propio objetivo (con 30 clientes de 1 pedido, ES el objetivo).");
        Nota("Regla: si una feature mejora 'demasiado', sospecha primero de una fuga y después del genio.");

        var ruta = Path.Combine(Rutas.Artefactos, "features_pedidos.csv");
        var sb = new StringBuilder("PedidoID,Fecha,ClienteKey,TipoCliente,PaisCliente,DiaSemana," + string.Join(',', PedidoFila.Numericas) + ",LogTotal\n");
        foreach (var x in f)
            sb.AppendLine(string.Join(',', new[] { x.PedidoID.ToString(), x.Fecha.ToString("s"), x.ClienteKey, x.TipoCliente, x.PaisCliente, x.DiaSemana }
                .Concat(x.VectorNumerico().Select(v => v.ToString("G6", CultureInfo.InvariantCulture))).Append(x.LogTotal.ToString("G6", CultureInfo.InvariantCulture))));
        File.WriteAllText(ruta, sb.ToString());
        Nota($"Features exportadas a {ruta}. La misma lógica en T-SQL (ventanas) está en sql/features_pedidos.sql.");
    }

    // ─────────────────────────────── Clase 9 ───────────────────────────────
    public static void Clase09(Contexto ctx)
    {
        var f = ctx.Pedidos;
        var y = f.Select(x => (double)x.LogTotal).ToArray();

        Titulo("Univariado: F de f_regression = r²/(1−r²)·(n−2)  (umbral F crítico al 5% con 1 y n−2 g.l. ≈ 3.89)");
        var fscores = PedidoFila.Numericas.Select((n, j) => (n, Est.FRegresion(f.Select(x => x.VectorNumerico()[j]).ToArray(), y))).OrderByDescending(t => t.Item2).ToList();
        Console.Write(Grafico.Barras(fscores.Select(t => (t.n, t.Item2))));

        Titulo("Multivariado: importancia por ganancia (FastTree) y por permutación (PFI, 30 permutaciones)");
        var ml = new MLContext(seed: 42);
        var data = ml.Data.LoadFromEnumerable(f);
        var prep = Regresores.Preparacion(ml, normalizar: false).Fit(data);
        var preparado = prep.Transform(data);
        var arbol = ml.Regression.Trainers.FastTree(labelColumnName: Regresores.Etiqueta, numberOfLeaves: 4, numberOfTrees: 100,
                                                    minimumExampleCountPerLeaf: 8, learningRate: 0.05).Fit(preparado);
        VBuffer<ReadOnlyMemory<char>> slots = default;
        preparado.Schema["Features"].GetSlotNames(ref slots);
        var nombres = slots.DenseValues().Select(s => s.ToString()).ToArray();
        VBuffer<float> ganancia = default;
        arbol.Model.GetFeatureWeights(ref ganancia);
        var g = ganancia.DenseValues().ToArray();
        var pfi = ml.Regression.PermutationFeatureImportance(arbol, preparado, labelColumnName: Regresores.Etiqueta, permutationCount: 30);
        var tabla = nombres.Select((n, i) => (n, Gan: (double)g[i], Pfi: pfi[i].MeanAbsoluteError.Mean, Se: pfi[i].MeanAbsoluteError.StandardError))
                           .OrderByDescending(t => t.Pfi).Take(10).ToList();
        Console.WriteLine($"  {"feature",-30} {"ganancia",10} {"ΔMAE por permutación",22}");
        foreach (var t in tabla) Console.WriteLine($"  {t.n,-30} {t.Gan,10:F2} {t.Pfi,14:F4} ± {t.Se:F4}");
        Nota("PFI se calculó sobre los MISMOS datos de entrenamiento: mide qué usa el modelo, incluso si lo usa para memorizar ruido.");

        Titulo("Estabilidad: ¿el top-3 por F se repite en 200 remuestreos bootstrap?");
        var rng = new Random(42);
        var veces = PedidoFila.Numericas.ToDictionary(n => n, _ => 0);
        for (int b = 0; b < 200; b++)
        {
            var idx = Enumerable.Range(0, f.Count).Select(_ => rng.Next(f.Count)).ToArray();
            var yb = idx.Select(i => y[i]).ToArray();
            foreach (var n in PedidoFila.Numericas.Select((n, j) => (n, Est.FRegresion(idx.Select(i => f[i].VectorNumerico()[j]).ToArray(), yb)))
                                                  .OrderByDescending(t => t.Item2).Take(3).Select(t => t.n))
                veces[n]++;
        }
        Console.Write(Grafico.Barras(veces.OrderByDescending(v => v.Value).Select(v => (v.Key, v.Value / 200.0)), formato: "P0"));
        Nota("Una selección que cambia con cada remuestreo está eligiendo ruido. El curso coincide entre métodos; aquí medimos además si coincide consigo misma.");
        Nota("Si se selecciona, se selecciona DENTRO de cada fold de CV; seleccionar con todo el dataset y luego validar es fuga (04-metodo-cientifico).");
    }
}
