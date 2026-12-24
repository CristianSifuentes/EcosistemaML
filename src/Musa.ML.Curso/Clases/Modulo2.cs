using Musa.ML.Ciencia;
using Musa.ML.Datos;
using Microsoft.Data.SqlClient;
using Microsoft.ML;
using Microsoft.ML.Data;
using static Musa.ML.Curso.Contexto;

namespace Musa.ML.Curso.Clases;

/// <summary>Módulo 2 · Preparación y exploración de datos (clases 5–7).</summary>
public static class Modulo2
{
    // ─────────────────────────────── Clase 5 ───────────────────────────────
    public static void Clase05(Contexto ctx)
    {
        var m = ctx.Musa;

        Titulo("Ficha médica de cada CSV (el .info() de pandas)");
        foreach (var f in BaseMusa.Archivos)
        {
            var filas = Csv.Leer(Path.Combine(m.Directorio, f));
            var cols = filas[0].Keys.ToArray();
            var vacios = cols.Select(c => (c, n: filas.Count(r => string.IsNullOrWhiteSpace(r[c])))).Where(t => t.n > 0).ToList();
            var dupFilas = filas.Count - filas.Select(r => string.Join('|', cols.Skip(1).Select(c => r[c]))).Distinct().Count();
            Console.WriteLine($"  {f,-24} filas={filas.Count,4} cols={cols.Length,2} duplicados(sin ID)={dupFilas,2} " +
                              (vacios.Count == 0 ? "sin vacíos" : "vacíos: " + string.Join(", ", vacios.Select(v => $"{v.c}={v.n} ({100.0 * v.n / filas.Count:F0}%)"))));
        }

        Titulo("Reglas de integridad (lo que pandas no revisa por ti)");
        var ids = (Clientes: m.Clientes.Select(c => c.ClienteID).ToHashSet(), Productos: m.Productos.Select(p => p.ProductoID).ToHashSet(),
                   Pedidos: m.Pedidos.Select(p => p.PedidoID).ToHashSet(), Sucursales: m.Sucursales.Select(s => s.SucursalID).ToHashSet(),
                   Empleados: m.Empleados.Select(e => e.EmpleadoID).ToHashSet());
        void Regla(string nombre, int violaciones) => Console.WriteLine($"  {(violaciones == 0 ? "✓" : "✗")} {nombre,-62} violaciones={violaciones}");
        Regla("Pedidos.ClienteID existe en Clientes", m.Pedidos.Count(p => !ids.Clientes.Contains(p.ClienteID)));
        Regla("Pedidos.SucursalID existe en Sucursales", m.Pedidos.Count(p => !ids.Sucursales.Contains(p.SucursalID)));
        Regla("Pedidos.EmpleadoID existe en Empleados", m.Pedidos.Count(p => !ids.Empleados.Contains(p.EmpleadoID)));
        Regla("DetallePedidos.PedidoID existe", m.Detalles.Count(d => !ids.Pedidos.Contains(d.PedidoID)));
        Regla("DetallePedidos.ProductoID existe", m.Detalles.Count(d => !ids.Productos.Contains(d.ProductoID)));
        Regla("(PedidoID, ProductoID) único en el detalle", m.Detalles.Count - m.Detalles.Select(d => (d.PedidoID, d.ProductoID)).Distinct().Count());
        Regla("Email de cliente único", m.Clientes.Count - m.Clientes.Select(c => c.Email.ToLowerInvariant()).Distinct().Count());
        var suma = m.Detalles.GroupBy(d => d.PedidoID).ToDictionary(g => g.Key, g => g.Sum(d => d.Cantidad * d.PrecioUnitario));
        Regla("Pedidos.Total = Σ Cantidad·PrecioUnitario (±0.01)", m.Pedidos.Count(p => Math.Abs(p.Total - suma.GetValueOrDefault(p.PedidoID)) > 0.01m));
        var clientes = m.Clientes.ToDictionary(c => c.ClienteID);
        Regla("FechaPedido ≥ FechaRegistro del cliente", m.Pedidos.Count(p => p.Fecha.Date < clientes[p.ClienteID].FechaRegistro));
        Regla("Estado ∈ {Completado, Enviado, En proceso, Cancelado}", m.Pedidos.Count(p => p.Estado is not ("Completado" or "Enviado" or "En proceso" or "Cancelado")));
        Nota("Total = Σ detalle EXACTAMENTE ⇒ cualquier feature construida con las líneas del pedido es fuga de objetivo (ver clase 8).");
        Nota("Notas está 100% vacía ⇒ no aporta información: se descarta (imputar una columna sin datos es inventar).");

        Titulo("Imputación: ¿qué le hace la media a la varianza? (experimento con 20% de faltantes inyectados)");
        var totales = m.Pedidos.Select(p => (double)p.Total).ToArray();
        var rng = new Random(7);
        var faltan = Enumerable.Range(0, totales.Length).Where(_ => rng.NextDouble() < .2).ToHashSet();
        var observados = totales.Where((_, i) => !faltan.Contains(i)).ToArray();
        double media = observados.Average(), mediana = Est.Cuantil(observados, .5);
        var conMedia = totales.Select((v, i) => faltan.Contains(i) ? media : v).ToArray();
        var conMediana = totales.Select((v, i) => faltan.Contains(i) ? mediana : v).ToArray();
        Console.WriteLine($"  faltantes={faltan.Count}  desv real={Est.Desv(totales):F1}  con media={Est.Desv(conMedia):F1}  con mediana={Est.Desv(conMediana):F1}");
        double teorico = Est.Desv(observados) * Math.Sqrt((observados.Length - 1.0) / (totales.Length - 1.0));
        Console.WriteLine($"  predicción teórica con media: σ_obs·√((n_obs−1)/(n−1)) = {teorico:F1}");
        Nota("Imputar con la media encoge la varianza y atenúa correlaciones. Con cola larga (Total), la mediana es más robusta; mejor aún: añadir un indicador 'faltaba'.");

        Titulo("One-hot encoding con ML.NET (el get_dummies)");
        var ml = new MLContext(seed: 42);
        var dv = ml.Data.LoadFromEnumerable(m.Pedidos.Select(p => new EstadoFila { Estado = p.Estado }));
        var oh = ml.Transforms.Categorical.OneHotEncoding("EstadoOH", "Estado").Fit(dv).Transform(dv);
        VBuffer<ReadOnlyMemory<char>> slots = default;
        oh.Schema["EstadoOH"].GetSlotNames(ref slots);
        var primeros = oh.GetColumn<float[]>("EstadoOH").Take(3).ToList();
        Console.WriteLine($"  columnas: [{string.Join(", ", slots.DenseValues())}]");
        for (int i = 0; i < 3; i++) Console.WriteLine($"  {m.Pedidos[i].Estado,-12} → [{string.Join(", ", primeros[i])}]");
        Nota("Para regresión lineal con intercepto, K columnas one-hot son colineales (suman 1): ML.NET lo tolera por la regularización; en OLS puro se quita una.");

        CompararConBaseDeDatos(m);
    }

    private sealed class EstadoFila { public string Estado { get; set; } = ""; }

    private static void CompararConBaseDeDatos(BaseMusa m)
    {
        Titulo("CSV vs base de datos en Docker (deriva de datos)");
        var cs = Environment.GetEnvironmentVariable("MUSA_SQL");
        if (string.IsNullOrWhiteSpace(cs))
        {
            Nota("MUSA_SQL no definida: se omite. Ejemplo: export MUSA_SQL='Server=localhost,1433;Database=Musa;User Id=sa;Password=…;TrustServerCertificate=true'");
            return;
        }
        try
        {
            using var cn = new SqlConnection(cs);
            cn.Open();
            var esperado = new Dictionary<string, int>
            {
                ["Paises"] = m.Paises.Count, ["Categorias"] = m.Categorias.Count, ["TiposCliente"] = m.TiposCliente.Count,
                ["Sucursales"] = m.Sucursales.Count, ["Empleados"] = m.Empleados.Count, ["Clientes"] = m.Clientes.Count,
                ["Productos"] = m.Productos.Count, ["Pedidos"] = m.Pedidos.Count, ["DetallePedidos"] = m.Detalles.Count,
            };
            using (var cmd = new SqlCommand("SELECT t.name, SUM(p.rows) FROM sys.tables t JOIN sys.partitions p ON p.object_id = t.object_id AND p.index_id IN (0,1) GROUP BY t.name", cn))
            using (var rd = cmd.ExecuteReader())
                while (rd.Read())
                {
                    var t = rd.GetString(0); var n = Convert.ToInt32(rd.GetValue(1));
                    var estado = esperado.TryGetValue(t, out var e) ? (e == n ? "✓" : $"✗ CSV={e}") : "✗ tabla fuera del esquema";
                    Console.WriteLine($"  {t,-16} BD={n,4}  {estado}");
                }
            using (var cmd = new SqlCommand("SELECT CategoriaID, NombreCategoria FROM Categorias WHERE CategoriaID > @max", cn))
            {
                cmd.Parameters.AddWithValue("@max", m.Categorias.Max(c => c.CategoriaID));
                using var rd = cmd.ExecuteReader();
                while (rd.Read()) Console.WriteLine($"  Categoría extra en BD: {rd.GetInt32(0)} '{rd.GetString(1)}'");
            }
            Nota("Un modelo entrenado contra la BD vería categorías basura ('string'): los CSV versionados son la fuente reproducible.");
        }
        catch (Exception ex) { Nota($"No se pudo consultar la BD: {ex.Message}"); }
    }

    // ─────────────────────────────── Clase 6 ───────────────────────────────
    public static void Clase06(Contexto ctx)
    {
        var m = ctx.Musa; var f = ctx.Pedidos;
        var lineas = m.Detalles.GroupBy(d => d.PedidoID).ToDictionary(g => g.Key, g => (Lineas: g.Count(), Unidades: g.Sum(d => d.Cantidad)));

        Titulo("describe()");
        Console.WriteLine("  " + Est.Describir("Total", f.Select(x => x.Total).ToArray()));
        Console.WriteLine("  " + Est.Describir("ln(Total)", f.Select(x => (double)x.LogTotal).ToArray()));
        Console.WriteLine("  " + Est.Describir("Líneas por pedido", m.Pedidos.Select(p => (double)lineas[p.PedidoID].Lineas).ToArray()));
        Console.WriteLine("  " + Est.Describir("Unidades por pedido", m.Pedidos.Select(p => (double)lineas[p.PedidoID].Unidades).ToArray()));
        var tot = f.Select(x => x.Total).ToArray();
        Console.WriteLine($"  asimetría: media/mediana = {tot.Average() / Est.Cuantil(tot, .5):F2} (≫1 ⇒ cola derecha larga)");

        Titulo("Histograma de Total (cola larga) vs ln(Total)");
        Console.Write(Grafico.Histograma(tot, 10, formato: "F0"));
        Console.Write(Grafico.Histograma(f.Select(x => (double)x.LogTotal).ToArray(), 10, formato: "F2"));
        Nota("El log convierte un efecto multiplicativo (precio × cantidad) en aditivo: por eso modelamos ln(Total).");

        Titulo("Outliers por la regla de Tukey (boxplot): fuera de [Q1 − 1.5·IQR, Q3 + 1.5·IQR]");
        double q1 = Est.Cuantil(tot, .25), q3 = Est.Cuantil(tot, .75), iqr = q3 - q1;
        var atipicos = f.Where(x => x.Total > q3 + 1.5 * iqr || x.Total < q1 - 1.5 * iqr).ToList();
        var logs = f.Select(x => (double)x.LogTotal).ToArray();
        double l1 = Est.Cuantil(logs, .25), l3 = Est.Cuantil(logs, .75), liqr = l3 - l1;
        int atipicosLog = logs.Count(v => v > l3 + 1.5 * liqr || v < l1 - 1.5 * liqr);
        Console.WriteLine($"  Q1={q1:F0} Q3={q3:F0} IQR={iqr:F0} → {atipicos.Count} pedidos atípicos en escala original; {atipicosLog} en escala log");
        Nota("Un 'atípico' en escala lineal suele ser normal en escala log. Antes de borrar, pregunta si es error o es el negocio (obras de arte caras).");

        Titulo("¿'Local' o 'visitante'? Ticket cuando la sucursal está en el país del cliente vs en otro país");
        var local = f.Where(x => x.MismoPais == 1).Select(x => (double)x.LogTotal).ToArray();
        var visita = f.Where(x => x.MismoPais == 0).Select(x => (double)x.LogTotal).ToArray();
        Console.WriteLine($"  mismo país: n={local.Length}, media ln={local.Average():F3} (≈ {Math.Exp(local.Average()):F0})   " +
                          $"otro país: n={visita.Length}, media ln={visita.Average():F3} (≈ {Math.Exp(visita.Average()):F0})");
        var todos = local.Select(v => (v, true)).Concat(visita.Select(v => (v, false))).ToArray();
        var bs = Est.Bootstrap(todos.Length, idx =>
        {
            var a = idx.Where(i => todos[i].Item2).Select(i => todos[i].v).DefaultIfEmpty(0).Average();
            var b = idx.Where(i => !todos[i].Item2).Select(i => todos[i].v).DefaultIfEmpty(0).Average();
            return a - b;
        });
        Console.WriteLine($"  diferencia de medias (ln) = {bs.Est:F3}, IC95% bootstrap [{bs.Lo:F3}, {bs.Hi:F3}]  ⇒ " +
                          (bs.Lo > 0 || bs.Hi < 0 ? "diferencia distinguible del ruido" : "no distinguible de cero con estos datos"));
        Nota("Dos promedios sin intervalo no son una conclusión. El curso compara 2.2 vs 2.6 goles; aquí además medimos si la diferencia es real.");

        Titulo("Ticket medio por tipo de cliente y por país (ln Total)");
        Console.Write(Grafico.Barras(f.GroupBy(x => x.TipoCliente).OrderBy(g => g.Key)
            .Select(g => ($"{g.Key} (n={g.Count()})", g.Average(x => (double)x.LogTotal)))));
        Console.Write(Grafico.Barras(f.GroupBy(x => x.PaisCliente).OrderByDescending(g => g.Count())
            .Select(g => ($"{g.Key} (n={g.Count()})", g.Average(x => (double)x.LogTotal)))));

        Titulo("Correlación de Pearson de cada feature as-of con ln(Total)");
        var y = f.Select(x => (double)x.LogTotal).ToArray();
        var corr = PedidoFila.Numericas.Select((n, j) => (n, Est.Pearson(f.Select(x => x.VectorNumerico()[j]).ToArray(), y))).ToList();
        Console.Write(Grafico.Barras(corr.OrderByDescending(c => Math.Abs(c.Item2)).Select(c => (c.n, c.Item2)), formato: "F3"));
        double umbral = 1.96 / Math.Sqrt(f.Count);
        Console.WriteLine($"  |r| < {umbral:F3} (≈1.96/√n) es indistinguible de 0 al 95% bajo independencia.");
        Nota("Si ninguna feature supera ese umbral, lo honesto es esperar R² ≈ 0 en las clases 11–14. Anótalo como hipótesis ANTES de modelar.");
    }

    // ─────────────────────────────── Clase 7 ───────────────────────────────
    public static void Clase07(Contexto ctx)
    {
        var f = ctx.Pedidos;
        var (train, test) = Particiones.Aleatoria(f.Count, .2, 42);
        var ml = new MLContext(seed: 42);
        var dtrain = ml.Data.LoadFromEnumerable(train.Select(i => f[i]));
        var dtest = ml.Data.LoadFromEnumerable(test.Select(i => f[i]));

        Titulo("MinMax (x−min)/(max−min) y estandarización (x−μ)/σ, AJUSTADOS SOLO EN TRAIN");
        var escaladores = ml.Transforms.NormalizeMinMax("PreviosMinMax", "PedidosPrevios", fixZero: false)
            .Append(ml.Transforms.NormalizeMinMax("AntiguedadMinMax", "AntiguedadAnios", fixZero: false))
            .Append(ml.Transforms.NormalizeMeanVariance("HoraStd", "Hora", fixZero: false))
            .Append(ml.Transforms.NormalizeMeanVariance("HoraFixZero", "Hora"))               // el DEFAULT de ML.NET
            .Append(ml.Transforms.NormalizeMinMax("AntigFixZero", "AntiguedadAnios"))         // el DEFAULT de ML.NET
            .Fit(dtrain);
        double[] Col(IDataView d, string c) => d.GetColumn<float>(c).Select(v => (double)v).ToArray();
        var enTrain = escaladores.Transform(dtrain);
        var enTest = escaladores.Transform(dtest);
        string Resumen(double[] v) => $"min={v.Min(),7:F3} max={v.Max(),7:F3} media={v.Average(),7:F3} desv={Est.Desv(v):F3}";
        Console.WriteLine($"  Antigüedad MinMax(fixZero:false)    train: {Resumen(Col(enTrain, "AntiguedadMinMax"))}");
        Console.WriteLine($"                                      test:  {Resumen(Col(enTest, "AntiguedadMinMax"))}  ← el test puede salir de [0,1]");
        Console.WriteLine($"  Hora MeanVariance(fixZero:false)    train: {Resumen(Col(enTrain, "HoraStd"))}  ← StandardScaler: media 0, desv 1");
        Console.WriteLine($"  Hora MeanVariance (DEFAULT)         train: {Resumen(Col(enTrain, "HoraFixZero"))}  ← ¡NO centra!");
        Console.WriteLine($"  Antigüedad MinMax (DEFAULT)         train: {Resumen(Col(enTrain, "AntigFixZero"))}");
        Nota("Trampa verificada: en ML.NET, NormalizeMeanVariance y NormalizeMinMax usan fixZero: true por defecto — conservan el 0 (para no romper vectores dispersos)");
        Nota("y por tanto NO restan la media/el mínimo: solo multiplican por una escala. El equivalente de StandardScaler/MinMaxScaler es fixZero: false.");
        Nota("Para K-Means la traslación da igual, pero la ESCALA no: con el default, cada variable se divide por algo cercano a su RMS (no a su σ) y los votos ya no son iguales.");

        Titulo("Por qué importa: número de condición κ de XᵀX/n (cuántas veces más 'alargado' es el valle de error)");
        var xs = train.Select(i => f[i].VectorNumerico()).ToArray();
        double Kappa(double[][] x)
        {
            int p = x[0].Length; var a = new double[p, p];
            foreach (var r in x) for (int i = 0; i < p; i++) for (int j = 0; j < p; j++) a[i, j] += r[i] * r[j] / x.Length;
            var (vals, _) = Lineal.EigenSimetrica(a);
            return vals[0] / Math.Max(1e-12, vals[^1]);
        }
        var (mu, sd) = Lineal.AjustarEscalador(xs);
        Console.WriteLine($"  κ sin escalar      = {Kappa(xs):E2}");
        Console.WriteLine($"  κ estandarizado    = {Kappa(xs.Select(r => Lineal.Escalar(r, mu, sd)).ToArray()):E2}");
        Nota("Descenso de gradiente necesita ~κ iteraciones. Escalar no cambia la información: cambia la geometría del problema.");
        Nota("Árboles: invariantes a transformaciones monótonas ⇒ no necesitan escalado. K-Means, SDCA, redes, ridge: sí.");
    }
}
