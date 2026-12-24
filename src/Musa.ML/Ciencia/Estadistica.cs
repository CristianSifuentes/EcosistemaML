using System.Text;

namespace Musa.ML.Ciencia;

/// <summary>Estadística escrita a mano a propósito: cada fórmula está aquí para leerse, no solo para usarse.</summary>
public static class Est
{
    public static double Media(IReadOnlyList<double> x) => x.Average();

    /// <summary>Varianza muestral (n−1): estimador insesgado de σ².</summary>
    public static double Var(IReadOnlyList<double> x)
    {
        double m = Media(x), s = 0;
        foreach (var v in x) s += (v - m) * (v - m);
        return s / (x.Count - 1);
    }

    public static double Desv(IReadOnlyList<double> x) => Math.Sqrt(Var(x));

    /// <summary>Cuantil con interpolación lineal (tipo 7, el de pandas/numpy por defecto).</summary>
    public static double Cuantil(IReadOnlyList<double> x, double q)
    {
        var s = x.OrderBy(v => v).ToArray();
        double h = (s.Length - 1) * q;
        int lo = (int)Math.Floor(h), hi = (int)Math.Ceiling(h);
        return s[lo] + (h - lo) * (s[hi] - s[lo]);
    }

    /// <summary>Equivalente a pandas.describe() para una columna.</summary>
    public static string Describir(string nombre, IReadOnlyList<double> x) =>
        $"{nombre,-22} n={x.Count,4} media={Media(x),10:F2} desv={Desv(x),10:F2} min={x.Min(),9:F2} " +
        $"p25={Cuantil(x, .25),9:F2} p50={Cuantil(x, .5),9:F2} p75={Cuantil(x, .75),9:F2} max={x.Max(),10:F2}";

    /// <summary>Correlación de Pearson r = cov(x,y)/(σx σy). Mide solo asociación LINEAL.</summary>
    public static double Pearson(IReadOnlyList<double> x, IReadOnlyList<double> y)
    {
        double mx = Media(x), my = Media(y), sxy = 0, sxx = 0, syy = 0;
        for (int i = 0; i < x.Count; i++)
        {
            double dx = x[i] - mx, dy = y[i] - my;
            sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
        }
        return sxx == 0 || syy == 0 ? 0 : sxy / Math.Sqrt(sxx * syy);
    }

    /// <summary>
    /// Estadístico F univariado de f_regression (scikit-learn): F = r²/(1−r²)·(n−2).
    /// Es el test de que la pendiente de y ~ x es cero. Monótono en |r|: ordena igual que |r|.
    /// </summary>
    public static double FRegresion(IReadOnlyList<double> x, IReadOnlyList<double> y)
    {
        double r = Pearson(x, y);
        return r * r / Math.Max(1e-12, 1 - r * r) * (x.Count - 2);
    }

    /// <summary>Intervalo de Wilson para una proporción k/n (95% con z=1.96).</summary>
    public static (double Lo, double Hi) Wilson(int k, int n, double z = 1.96)
    {
        if (n == 0) return (0, 1);
        double p = (double)k / n, d = 1 + z * z / n;
        double c = (p + z * z / (2.0 * n)) / d;
        double h = z / d * Math.Sqrt(p * (1 - p) / n + z * z / (4.0 * n * n));
        return (Math.Max(0, c - h), Math.Min(1, c + h));
    }

    /// <summary>Bootstrap percentil: re-muestrea índices con reemplazo y devuelve (estimación, IC95).</summary>
    public static (double Est, double Lo, double Hi) Bootstrap(int n, Func<int[], double> estadistico, int b = 2000, int semilla = 42)
    {
        var rng = new Random(semilla);
        var todos = Enumerable.Range(0, n).ToArray();
        double est = estadistico(todos);
        var vals = new double[b];
        var idx = new int[n];
        for (int r = 0; r < b; r++)
        {
            for (int i = 0; i < n; i++) idx[i] = rng.Next(n);
            vals[r] = estadistico(idx);
        }
        return (est, Cuantil(vals, .025), Cuantil(vals, .975));
    }

    /// <summary>AUC-ROC = P(score de un positivo > score de un negativo) (Mann–Whitney), empates cuentan ½.</summary>
    public static double Auc(IReadOnlyList<double> score, IReadOnlyList<bool> y)
    {
        var pos = new List<double>(); var neg = new List<double>();
        for (int i = 0; i < y.Count; i++) (y[i] ? pos : neg).Add(score[i]);
        if (pos.Count == 0 || neg.Count == 0) return double.NaN;
        double s = 0;
        foreach (var p in pos) foreach (var q in neg) s += p > q ? 1 : p == q ? .5 : 0;
        return s / (pos.Count * (double)neg.Count);
    }
}

/// <summary>Métricas de regresión exactamente como scikit-learn (R² contra la media del conjunto evaluado).</summary>
public sealed record MetricasRegresion(double Mse, double Rmse, double Mae, double R2)
{
    public static MetricasRegresion Calcular(IReadOnlyList<double> real, IReadOnlyList<double> pred)
    {
        int n = real.Count;
        double my = real.Average(), sse = 0, sae = 0, sst = 0;
        for (int i = 0; i < n; i++)
        {
            double e = real[i] - pred[i];
            sse += e * e; sae += Math.Abs(e); sst += (real[i] - my) * (real[i] - my);
        }
        return new(sse / n, Math.Sqrt(sse / n), sae / n, 1 - sse / sst);
    }

    public override string ToString() => $"MSE={Mse:F4} RMSE={Rmse:F4} MAE={Mae:F4} R²={R2:F4}";
}

/// <summary>Generadores de particiones. Cada uno encarna una hipótesis sobre cómo llegan los datos en producción.</summary>
public static class Particiones
{
    public static int[] Barajar(int n, int semilla)
    {
        var a = Enumerable.Range(0, n).ToArray();
        new Random(semilla).Shuffle(a);
        return a;
    }

    /// <summary>train_test_split aleatorio.</summary>
    public static (int[] Train, int[] Test) Aleatoria(int n, double fraccionTest, int semilla)
    {
        var a = Barajar(n, semilla);
        int nt = (int)Math.Round(n * fraccionTest);
        return (a[nt..], a[..nt]);
    }

    /// <summary>K-fold: devuelve k pares (train, test) que cubren todos los índices una vez en test.</summary>
    public static IEnumerable<(int[] Train, int[] Test)> KFold(int n, int k, int semilla)
    {
        var a = Barajar(n, semilla);
        for (int f = 0; f < k; f++)
        {
            var test = a.Where((_, i) => i % k == f).ToArray();
            var set = test.ToHashSet();
            yield return (a.Where(i => !set.Contains(i)).ToArray(), test);
        }
    }

    /// <summary>K-fold estratificado para clasificación: reparte cada clase por igual entre folds.</summary>
    public static IEnumerable<(int[] Train, int[] Test)> KFoldEstratificado<T>(IReadOnlyList<T> y, int k, int semilla) where T : notnull
    {
        var fold = new int[y.Count];
        var rng = new Random(semilla);
        foreach (var g in Enumerable.Range(0, y.Count).GroupBy(i => y[i]))
        {
            var idx = g.ToArray(); rng.Shuffle(idx);
            for (int j = 0; j < idx.Length; j++) fold[idx[j]] = j % k;
        }
        for (int f = 0; f < k; f++)
            yield return (Enumerable.Range(0, y.Count).Where(i => fold[i] != f).ToArray(),
                          Enumerable.Range(0, y.Count).Where(i => fold[i] == f).ToArray());
    }

    /// <summary>GroupKFold: todas las filas de un grupo (cliente, texto parecido) caen en el mismo fold.</summary>
    public static IEnumerable<(int[] Train, int[] Test)> GrupoKFold<T>(IReadOnlyList<T> grupos, int k, int semilla) where T : notnull
    {
        var distintos = grupos.Distinct().ToArray();
        new Random(semilla).Shuffle(distintos);
        var foldDe = distintos.Select((g, i) => (g, i % k)).ToDictionary(t => t.g, t => t.Item2);
        for (int f = 0; f < k; f++)
            yield return (Enumerable.Range(0, grupos.Count).Where(i => foldDe[grupos[i]] != f).ToArray(),
                          Enumerable.Range(0, grupos.Count).Where(i => foldDe[grupos[i]] == f).ToArray());
    }

    /// <summary>Temporal: entrenar con el pasado, evaluar con el futuro (índices deben venir ordenados por fecha).</summary>
    public static (int[] Train, int[] Test) Temporal(IReadOnlyList<DateTime> fechas, DateTime corte) =>
        (Enumerable.Range(0, fechas.Count).Where(i => fechas[i] < corte).ToArray(),
         Enumerable.Range(0, fechas.Count).Where(i => fechas[i] >= corte).ToArray());
}

/// <summary>Álgebra lineal pequeña: suficiente para OLS/ridge en forma cerrada y PCA por Jacobi.</summary>
public static class Lineal
{
    /// <summary>
    /// Ridge en forma cerrada con intercepto no penalizado: β = (XᵀX + λD)⁻¹ Xᵀy, D = diag(0,1,…,1).
    /// Con λ = 0 es OLS: la proyección ortogonal de y sobre el espacio columna de X.
    /// </summary>
    public static double[] Ridge(double[][] x, double[] y, double lambda = 0)
    {
        int n = x.Length, p = x[0].Length + 1;
        var a = new double[p, p];
        var b = new double[p];
        for (int i = 0; i < n; i++)
        {
            var fila = new double[p];
            fila[0] = 1; Array.Copy(x[i], 0, fila, 1, p - 1);
            for (int r = 0; r < p; r++)
            {
                b[r] += fila[r] * y[i];
                for (int c = 0; c < p; c++) a[r, c] += fila[r] * fila[c];
            }
        }
        for (int j = 1; j < p; j++) a[j, j] += lambda;
        return Resolver(a, b);
    }

    public static double Predecir(double[] beta, double[] x)
    {
        double s = beta[0];
        for (int j = 0; j < x.Length; j++) s += beta[j + 1] * x[j];
        return s;
    }

    /// <summary>Eliminación gaussiana con pivoteo parcial.</summary>
    public static double[] Resolver(double[,] a0, double[] b0)
    {
        int n = b0.Length;
        var a = (double[,])a0.Clone(); var b = (double[])b0.Clone();
        for (int k = 0; k < n; k++)
        {
            int piv = k;
            for (int i = k + 1; i < n; i++) if (Math.Abs(a[i, k]) > Math.Abs(a[piv, k])) piv = i;
            if (Math.Abs(a[piv, k]) < 1e-12) throw new InvalidOperationException("Matriz singular: features colineales (¿one-hot sin quitar una categoría?).");
            if (piv != k)
            {
                for (int c = 0; c < n; c++) (a[k, c], a[piv, c]) = (a[piv, c], a[k, c]);
                (b[k], b[piv]) = (b[piv], b[k]);
            }
            for (int i = k + 1; i < n; i++)
            {
                double f = a[i, k] / a[k, k];
                for (int c = k; c < n; c++) a[i, c] -= f * a[k, c];
                b[i] -= f * b[k];
            }
        }
        var x = new double[n];
        for (int i = n - 1; i >= 0; i--)
        {
            double s = b[i];
            for (int c = i + 1; c < n; c++) s -= a[i, c] * x[c];
            x[i] = s / a[i, i];
        }
        return x;
    }

    /// <summary>Autovalores/autovectores de una matriz simétrica por rotaciones de Jacobi. Devuelve ordenados de mayor a menor.</summary>
    public static (double[] Valores, double[][] Vectores) EigenSimetrica(double[,] m, int iter = 100)
    {
        int n = m.GetLength(0);
        var a = (double[,])m.Clone();
        var v = new double[n, n];
        for (int i = 0; i < n; i++) v[i, i] = 1;
        for (int it = 0; it < iter; it++)
        {
            double off = 0;
            for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) off += a[p, q] * a[p, q];
            if (off < 1e-20) break;
            for (int p = 0; p < n; p++)
                for (int q = p + 1; q < n; q++)
                {
                    if (Math.Abs(a[p, q]) < 1e-15) continue;
                    double theta = (a[q, q] - a[p, p]) / (2 * a[p, q]);
                    double t = Math.Sign(theta == 0 ? 1 : theta) / (Math.Abs(theta) + Math.Sqrt(theta * theta + 1));
                    double c = 1 / Math.Sqrt(t * t + 1), s = t * c;
                    for (int k = 0; k < n; k++)
                    {
                        double akp = a[k, p], akq = a[k, q];
                        a[k, p] = c * akp - s * akq; a[k, q] = s * akp + c * akq;
                    }
                    for (int k = 0; k < n; k++)
                    {
                        double apk = a[p, k], aqk = a[q, k];
                        a[p, k] = c * apk - s * aqk; a[q, k] = s * apk + c * aqk;
                    }
                    for (int k = 0; k < n; k++)
                    {
                        double vkp = v[k, p], vkq = v[k, q];
                        v[k, p] = c * vkp - s * vkq; v[k, q] = s * vkp + c * vkq;
                    }
                }
        }
        var orden = Enumerable.Range(0, n).OrderByDescending(i => a[i, i]).ToArray();
        return (orden.Select(i => a[i, i]).ToArray(),
                orden.Select(i => Enumerable.Range(0, n).Select(k => v[k, i]).ToArray()).ToArray());
    }

    /// <summary>Estandariza columnas con μ y σ dados (aprendidos en train) — regla: nunca con estadísticas del test.</summary>
    public static (double[] Mu, double[] Sigma) AjustarEscalador(IReadOnlyList<double[]> x)
    {
        int p = x[0].Length;
        var mu = new double[p]; var sd = new double[p];
        for (int j = 0; j < p; j++)
        {
            var col = x.Select(r => r[j]).ToArray();
            mu[j] = col.Average();
            sd[j] = col.Length > 1 ? Est.Desv(col) : 1;
            if (sd[j] == 0) sd[j] = 1;
        }
        return (mu, sd);
    }

    public static double[] Escalar(double[] fila, double[] mu, double[] sd) => fila.Select((v, j) => (v - mu[j]) / sd[j]).ToArray();
}

/// <summary>Gráficos en la terminal: el arte de ver los datos sin salir del flujo de trabajo.</summary>
public static class Grafico
{
    public static string Histograma(IReadOnlyList<double> x, int bins = 12, int ancho = 40, string formato = "F1")
    {
        double min = x.Min(), max = x.Max(), w = (max - min) / bins;
        if (w == 0) w = 1;
        var cuentas = new int[bins];
        foreach (var v in x) cuentas[Math.Min(bins - 1, (int)((v - min) / w))]++;
        int top = cuentas.Max();
        var sb = new StringBuilder();
        for (int b = 0; b < bins; b++)
        {
            string etiqueta = $"[{(min + b * w).ToString(formato)}, {(min + (b + 1) * w).ToString(formato)})";
            sb.AppendLine($"  {etiqueta,-22} {new string('█', (int)Math.Round((double)cuentas[b] / top * ancho)),-40} {cuentas[b]}");
        }
        return sb.ToString();
    }

    public static string Barras(IEnumerable<(string Etiqueta, double Valor)> datos, int ancho = 40, string formato = "F2")
    {
        var l = datos.ToList();
        double top = l.Max(d => Math.Abs(d.Valor));
        if (top == 0) top = 1;
        var sb = new StringBuilder();
        foreach (var (e, v) in l)
            sb.AppendLine($"  {e,-26} {new string(v >= 0 ? '█' : '░', (int)Math.Round(Math.Abs(v) / top * ancho)),-40} {v.ToString(formato)}");
        return sb.ToString();
    }

    /// <summary>Dispersión con una letra por grupo (A, B, C…) — superposición marcada con '*'.</summary>
    public static string Dispersion(IReadOnlyList<double> x, IReadOnlyList<double> y, IReadOnlyList<int>? grupo = null,
                                    int ancho = 64, int alto = 20, string ejeX = "x", string ejeY = "y", bool diagonal = false)
    {
        double x0 = x.Min(), x1 = x.Max(), y0 = y.Min(), y1 = y.Max();
        if (diagonal) { x0 = y0 = Math.Min(x0, y0); x1 = y1 = Math.Max(x1, y1); }
        var lienzo = new char[alto, ancho];
        for (int r = 0; r < alto; r++) for (int c = 0; c < ancho; c++) lienzo[r, c] = ' ';
        int Col(double v) => (int)Math.Round((v - x0) / Math.Max(1e-12, x1 - x0) * (ancho - 1));
        int Fil(double v) => alto - 1 - (int)Math.Round((v - y0) / Math.Max(1e-12, y1 - y0) * (alto - 1));
        if (diagonal) for (int c = 0; c < ancho; c++) { double v = x0 + c * (x1 - x0) / (ancho - 1); lienzo[Fil(v), c] = '·'; }
        for (int i = 0; i < x.Count; i++)
        {
            int r = Fil(y[i]), c = Col(x[i]);
            char ch = grupo is null ? 'o' : (char)('A' + grupo[i]);
            lienzo[r, c] = lienzo[r, c] is ' ' or '·' ? ch : lienzo[r, c] == ch ? ch : '*';
        }
        var sb = new StringBuilder();
        sb.AppendLine($"  {ejeY} ↑  [{y0:F2} … {y1:F2}]");
        for (int r = 0; r < alto; r++)
        {
            sb.Append("  │");
            for (int c = 0; c < ancho; c++) sb.Append(lienzo[r, c]);
            sb.AppendLine();
        }
        sb.AppendLine("  └" + new string('─', ancho) + $"→ {ejeX}  [{x0:F2} … {x1:F2}]");
        return sb.ToString();
    }
}
