using Microsoft.ML;
using Microsoft.ML.Data;
using Musa.ML.Ciencia;
using Musa.ML.Datos;
using Musa.ML.Modelos;
using static Musa.ML.Curso.Contexto;

namespace Musa.ML.Curso.Clases;

/// <summary>Módulo 5 · Aprendizaje no supervisado: segmentos de clientes de Musa (clases 15–17).</summary>
public static class Modulo5
{
    private static string[] Cols => PerfilCliente.Columnas;

    // ─────────────────────────────── Clase 15 ───────────────────────────────
    public static void Clase15(Contexto ctx)
    {
        var p = ctx.Perfiles;
        var x = p.Select(c => c.Vector()).ToList();

        Titulo($"{p.Count} clientes con compras × {Cols.Length} rasgos de comportamiento (as of el día siguiente al último pedido, sin cancelados)");
        for (int c = 0; c < Cols.Length; c++) Console.WriteLine("  " + Est.Describir(Cols[c], x.Select(r => (double)r[c]).ToArray()));

        Titulo("Matriz de correlación (el pairplot en números)");
        Console.WriteLine("  " + new string(' ', 24) + string.Join("", Cols.Select(c => $"{c[..Math.Min(9, c.Length)],10}")));
        for (int a = 0; a < Cols.Length; a++)
            Console.WriteLine($"  {Cols[a],-24}" + string.Join("", Enumerable.Range(0, Cols.Length)
                .Select(b => $"{Est.Pearson(x.Select(r => (double)r[a]).ToArray(), x.Select(r => (double)r[b]).ToArray()),10:F2}")));
        Nota("Recencia y frecuencia suelen ir en sentido opuesto (quien compra seguido compró hace poco): la correlación es la primera pista de estructura.");

        Titulo("K-Means k=3 SIN escalar vs CON escalar");
        var varianzas = Enumerable.Range(0, Cols.Length).Select(c => Est.Var(x.Select(r => (double)r[c]).ToArray())).ToArray();
        Console.WriteLine("  Participación en la varianza total sin escalar: " +
                          string.Join(", ", Cols.Select((c, i) => $"{c}={varianzas[i] / varianzas.Sum():P1}")));
        var (sinEsc, _) = Clustering.KMeans(x, 3, estandarizar: false, semilla: 42);
        var (conEsc, _) = Clustering.KMeans(x, 3, estandarizar: true, semilla: 42);
        foreach (var (nombre, et) in new[] { ("sin escalar", sinEsc), ("estandarizado", conEsc) })
        {
            Console.WriteLine($"  {nombre}:");
            foreach (var g in Enumerable.Range(0, x.Count).GroupBy(i => et[i]).OrderBy(g => g.Key))
                Console.WriteLine($"    {(char)('A' + g.Key)} n={g.Count(),2}  " +
                                  string.Join(" ", Cols.Select((c, k) => $"{c[..Math.Min(8, c.Length)]}={g.Average(i => x[i][k]),6:F1}")));
        }
        Console.WriteLine($"  ARI(sin escalar, estandarizado) = {Clustering.Ari(sinEsc, conEsc):F3}");
        Nota("Sin escalar, la recencia (en días, cientos) domina la distancia: los 'segmentos' son tramos de recencia. Escalar = dar el mismo voto a cada rasgo.");

        Titulo("Elegir k: inercia (codo) y silueta, en el espacio estandarizado");
        var xs = Clustering.Estandarizar(x);
        for (int k = 2; k <= 6; k++)
        {
            var (et, _) = Clustering.KMeans(x, k, true, 42);
            Console.WriteLine($"  k={k}  inercia={Clustering.Inercia(xs, et),7:F1}  silueta={Clustering.Silueta(xs, et):F3}");
        }
        Nota("Silueta < 0.25 ⇒ estructura débil; 0.25–0.5 razonable; > 0.5 fuerte. K-Means siempre devuelve k grupos, existan o no.");

        Titulo("Los nombres de los clusters son arbitrarios (label switching)");
        foreach (var s in new[] { 1, 2, 3, 4 })
        {
            var (et, _) = Clustering.KMeans(x, 3, true, s);
            Console.WriteLine($"  semilla {s}: primeros 10 clientes → [{string.Join(",", et.Take(10).Select(e => (char)('A' + e)))}]  ARI vs semilla 42 = {Clustering.Ari(conEsc, et):F3}");
        }
        Nota("ARI≈1 con letras distintas = misma partición, nombres permutados. Nunca guardes 'cluster 0 = VIP': guarda centroides y nómbralos por su perfil.");

        Titulo("Recencia vs frecuencia, coloreado por segmento (estandarizado)");
        Console.Write(Grafico.Dispersion(x.Select(r => (double)r[0]).ToArray(), x.Select(r => (double)r[1]).ToArray(), conEsc, ejeX: "recencia (días)", ejeY: "frecuencia", alto: 14));
    }

    /// <summary>Nombre de un perfil por sus rasgos más extremos en z (solo si |z| > 0.3).</summary>
    public static string NombrarPerfil(double[] z)
    {
        var rasgos = z.Select((v, i) => (v, i)).Where(t => Math.Abs(t.v) > 0.3).OrderByDescending(t => Math.Abs(t.v)).Take(3)
                      .Select(t => $"{(t.v > 0 ? "alto" : "bajo")} {Cols[t.i]}");
        return string.Join(", ", rasgos.DefaultIfEmpty("sin rasgo distintivo"));
    }

    // ─────────────────────────────── Clase 16 ───────────────────────────────
    public static void Clase16(Contexto ctx)
    {
        var p = ctx.Perfiles;
        var x = p.Select(c => c.Vector()).ToList();
        var xs = Clustering.Estandarizar(x);
        var (et, _) = Clustering.KMeans(x, 3, true, 42);

        Titulo("Perfil de cada segmento: media real y z (desviaciones respecto de la base de clientes)");
        var nombres = new Dictionary<int, string>();
        foreach (var g in Enumerable.Range(0, x.Count).GroupBy(i => et[i]).OrderBy(g => g.Key))
        {
            var z = Enumerable.Range(0, Cols.Length).Select(c => g.Average(i => xs[i][c])).ToArray();
            nombres[g.Key] = NombrarPerfil(z);
            Console.WriteLine($"  {(char)('A' + g.Key)} (n={g.Count(),2}) ⇒ {nombres[g.Key]}");
            Console.WriteLine("     " + string.Join("  ", Cols.Select((c, k) => $"{c}={g.Average(i => x[i][k]):F2}(z{z[k]:+0.0;-0.0})")));
        }
        Nota("En dinero: ticket ≈ e^LogTicketMedio. Nombrar por el perfil ('recientes y frecuentes', 'dormidos de ticket alto') y defenderlo con datos.");

        Titulo("Boxplot en texto por segmento: [min | Q1 | mediana | Q3 | max]");
        foreach (var c in new[] { 0, 1, 2, 5 })
        {
            Console.WriteLine($"  {Cols[c]}");
            foreach (var g in Enumerable.Range(0, x.Count).GroupBy(i => et[i]).OrderBy(g => g.Key))
            {
                var v = g.Select(i => (double)x[i][c]).ToArray();
                Console.WriteLine($"    {(char)('A' + g.Key)}  [{v.Min(),7:F2} | {Est.Cuantil(v, .25),7:F2} | {Est.Cuantil(v, .5),7:F2} | {Est.Cuantil(v, .75),7:F2} | {v.Max(),7:F2}]");
            }
        }

        Titulo("Estabilidad: re-entrenar con 100 remuestreos bootstrap y comparar con la partición original (ARI)");
        var rng = new Random(42);
        var aris = new List<double>();
        for (int b = 0; b < 100; b++)
        {
            var idx = Enumerable.Range(0, x.Count).Select(_ => rng.Next(x.Count)).ToArray();
            var (_, modelo) = Clustering.KMeans(idx.Select(i => x[i]).ToList(), 3, true, b);
            aris.Add(Clustering.Ari(et, Clustering.Etiquetar(new MLContext(), modelo, x)));
        }
        Console.WriteLine($"  ARI medio={aris.Average():F3}  p10={Est.Cuantil(aris, .1):F3}  p90={Est.Cuantil(aris, .9):F3}");
        Nota("ARI medio > 0.8 ⇒ segmentos robustos; bajo ⇒ dependen de qué clientes entraron en la muestra: no diseñar campañas sobre ellos.");

        Titulo("Validación EXTERNA: ¿los segmentos de comportamiento coinciden con el TipoCliente del negocio?");
        var tipos = p.Select(c => c.TipoCliente).Distinct().OrderBy(t => t).ToArray();
        Console.WriteLine("  segmento  " + string.Join("", tipos.Select(t => $"{t,13}")));
        foreach (var g in Enumerable.Range(0, x.Count).GroupBy(i => et[i]).OrderBy(g => g.Key))
            Console.WriteLine($"  {(char)('A' + g.Key),-9} " + string.Join("", tipos.Select(t => $"{g.Count(i => p[i].TipoCliente == t),13}")));
        var tipoId = p.Select(c => Array.IndexOf(tipos, c.TipoCliente)).ToArray();
        Console.WriteLine($"  ARI(segmentos, TipoCliente) = {Clustering.Ari(et, tipoId):F3}");
        Nota("ARI≈0 ⇒ el TipoCliente (Regular/Premium/VIP/Corporativo) NO describe cómo compra la gente. Hallazgo de negocio: la etiqueta comercial y el comportamiento divergen.");
    }

    // ─────────────────────────────── Clase 17 ───────────────────────────────
    public static void Clase17(Contexto ctx)
    {
        var p = ctx.Perfiles;
        var x = p.Select(c => c.Vector()).ToList();
        var xs = Clustering.Estandarizar(x);
        int n = xs.Length, d = Cols.Length;

        Titulo("PCA = autovectores de la matriz de correlación (Jacobi, escrito a mano)");
        var cov = new double[d, d];
        foreach (var r in xs) for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) cov[a, b] += r[a] * r[b] / (n - 1);
        var (vals, vecs) = Lineal.EigenSimetrica(cov);
        double total = vals.Sum(), acum = 0;
        for (int k = 0; k < d; k++)
        {
            acum += vals[k];
            var top = vecs[k].Select((v, i) => (v, i)).OrderByDescending(t => Math.Abs(t.v)).Take(3).Select(t => $"{Cols[t.i]}={t.v:+0.00;-0.00}");
            Console.WriteLine($"  PC{k + 1}: λ={vals[k]:F3}  explica={vals[k] / total,6:P1}  acumulada={acum / total,6:P1}   cargas principales: {string.Join("  ", top)}");
        }
        Nota($"Con {d} rasgos independientes cada PC explicaría {1.0 / d:P0}. PC1+PC2 = {(vals[0] + vals[1]) / total:P0}: " +
             ((vals[0] + vals[1]) / total >= .7 ? "el plano 2D es un resumen fiel." : "el plano 2D pierde una parte importante; interpretar con cautela."));
        Nota("Criterio de Kaiser (sobre la matriz de correlación): retener PCs con λ > 1 — cada una explica más que una variable original.");

        Titulo("Verificación cruzada con ML.NET ProjectToPrincipalComponents");
        var ml = new MLContext(seed: 42);
        var dv = Clustering.Cargar(ml, xs.Select(r => r.Select(v => (float)v).ToArray()).ToList());
        var pcaMl = ml.Transforms.ProjectToPrincipalComponents("Pca", "Features", rank: 2).Fit(dv).Transform(dv).GetColumn<float[]>("Pca").ToArray();
        var pc1 = xs.Select(r => r.Zip(vecs[0], (a, b) => a * b).Sum()).ToArray();
        var pc2 = xs.Select(r => r.Zip(vecs[1], (a, b) => a * b).Sum()).ToArray();
        Console.WriteLine($"  |corr(PC1 Jacobi, PC1 ML.NET)| = {Math.Abs(Est.Pearson(pc1, pcaMl.Select(v => (double)v[0]).ToArray())):F4}   " +
                          $"|corr(PC2, PC2)| = {Math.Abs(Est.Pearson(pc2, pcaMl.Select(v => (double)v[1]).ToArray())):F4}");
        Nota("El signo de un autovector es arbitrario (v y −v son igual de válidos): por eso se compara |corr|.");

        Titulo("Plano PC1 × PC2 con los segmentos de K-Means (A, B, C)");
        var (et, _) = Clustering.KMeans(x, 3, true, 42);
        Console.Write(Grafico.Dispersion(pc1, pc2, et, ejeX: "PC1", ejeY: "PC2", alto: 16));
        Nota("Si las letras forman regiones separadas, los segmentos tienen soporte geométrico; si se mezclan, K-Means corta una nube continua.");
        var ruta = Path.Combine(Rutas.Artefactos, "clientes_pca.csv");
        File.WriteAllLines(ruta, new[] { "cliente_id,tipo,pc1,pc2,segmento" }.Concat(p.Select((c, i) =>
            FormattableString.Invariant($"{c.ClienteID},{c.TipoCliente},{pc1[i]:F4},{pc2[i]:F4},{(char)('A' + et[i])}"))));
        Nota($"Coordenadas exportadas a {ruta}.");
    }
}
