using Musa.ML.Datos;
using Microsoft.ML;
using static Musa.ML.Curso.Contexto;

namespace Musa.ML.Curso.Clases;

/// <summary>Módulo 1 · Fundamentos. Las clases 1–3 son conceptuales: aquí se aterrizan en preguntas concretas de nuestros datos.</summary>
public static class Modulo1
{
    public static void Clase01(Contexto ctx)
    {
        Titulo("Tres maneras de aprender, aplicadas a nuestros datos");
        var tabla = new (string Tipo, string Señal, string Pregunta, string Clase)[]
        {
            ("Supervisado · regresión", "y numérica conocida", "¿Qué ticket (ln Total) esperamos de un cliente al entrar a Musa?", "11–14"),
            ("Supervisado · clasificación", "y categórica conocida", "¿Este pedido se cancelará? · ¿A qué categoría pertenece este producto (por su texto)?", "19, 20"),
            ("No supervisado · clustering", "sin y", "¿Qué segmentos de clientes existen en Musa?", "15–16"),
            ("No supervisado · reducción", "sin y", "¿Cómo ver 7 rasgos de compra en un plano sin perder lo esencial?", "17"),
            ("Refuerzo", "recompensa por acción", "¿Qué categoría recomendar en la portada para maximizar ventas? (bandido multibrazo)", "—"),
        };
        foreach (var t in tabla) Console.WriteLine($"  {t.Tipo,-30} {t.Señal,-24} {t.Pregunta,-78} clase {t.Clase}");
        Nota("Formalmente: supervisado estima p(y|x); no supervisado estima estructura de p(x); refuerzo maximiza E[Σ γᵗ rₜ] eligiendo acciones.");
        Nota("Elegir el tipo es elegir la pregunta. La pregunta correcta vale más que el algoritmo correcto (docs/curso/01-fundamentos.md).");
    }

    public static void Clase02(Contexto ctx)
    {
        Titulo("Catálogo supervisado en ML.NET: algoritmo ↔ pérdida ↔ supuesto");
        var t = new (string Algoritmo, string MLNet, string Minimiza, string SesgoInductivo)[]
        {
            ("Regresión lineal / ridge", "Regression.Trainers.Sdca", "MSE + λ‖w‖²", "y ≈ combinación lineal; ruido gaussiano"),
            ("Regresión de Poisson", "Regression.Trainers.LbfgsPoissonRegression", "−log-verosimilitud Poisson", "conteos ≥ 0 (goles, unidades)"),
            ("Logística", "BinaryClassification.Trainers.LbfgsLogisticRegression", "log-loss", "frontera lineal; probabilidades vía σ"),
            ("Árbol de decisión", "FastTree(numberOfTrees: 1)", "varianza en hojas (greedy)", "constante a trozos, ejes alineados"),
            ("Random forest", "Regression.Trainers.FastForest", "promedio de árboles decorrelados", "reduce varianza"),
            ("Boosting", "FastTree / LightGbm", "descenso de gradiente funcional", "reduce sesgo paso a paso"),
            ("SVM lineal", "BinaryClassification.Trainers.LinearSvm", "hinge + λ‖w‖²", "margen máximo"),
            ("Red neuronal", "TorchSharp (clase 19)", "cualquier pérdida diferenciable", "composición de no linealidades"),
        };
        foreach (var r in t) Console.WriteLine($"  {r.Algoritmo,-26} {r.MLNet,-55} {r.Minimiza,-34} {r.SesgoInductivo}");
        Nota("Regla del científico: antes de elegir, enuncia qué pérdida minimizas y qué supuesto haces sobre el ruido.");
    }

    public static void Clase03(Contexto ctx)
    {
        Titulo("No supervisado: estructura sin respuestas");
        Console.WriteLine("""
          K-Means      min Σ‖xᵢ − μ_c(i)‖²      esferas de tamaño parecido; necesita escalar; k a elegir
          DBSCAN       densidad (ε, minPts)      formas arbitrarias y ruido; no está en ML.NET: se implementa en C# (~40 líneas)
          Jerárquico   fusiones sucesivas        dendrograma: explora varias resoluciones
          PCA          max varianza proyectada   = autovectores de la matriz de covarianza (ver clase 17)
          t-SNE/UMAP   preserva vecindarios      solo para visualizar: distancias globales no significan nada
        """);
        Nota("Evaluar sin etiquetas: inercia (compacidad), silueta s=(b−a)/max(a,b) (separación), estabilidad entre semillas y, sobre todo, utilidad para decidir.");
    }

    public static void Clase04(Contexto ctx)
    {
        Titulo("Entorno");
        Console.WriteLine($"  .NET runtime            {Environment.Version}  ({System.Runtime.InteropServices.RuntimeInformation.OSDescription}, {System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture})");
        Console.WriteLine($"  Microsoft.ML            {typeof(MLContext).Assembly.GetName().Version}");
        Console.WriteLine($"  TorchSharp              {typeof(TorchSharp.torch).Assembly.GetName().Version}");
        Console.WriteLine($"  Raíz del repo           {Rutas.Raiz}");
        Console.WriteLine($"  CSV de Musa             {Rutas.MusaCsv}  {(BaseMusa.Archivos.All(f => File.Exists(Path.Combine(Rutas.MusaCsv, f))) ? "✓ (9/9)" : "✗ — define MUSA_CSV_DIR")}");
        Console.WriteLine($"  SQL Server (opcional)   {(Environment.GetEnvironmentVariable("MUSA_SQL") is { Length: > 0 } ? "MUSA_SQL definida" : "MUSA_SQL no definida (la clase 5 compara BD vs CSV si existe)")}");
        Console.WriteLine($"  Artefactos              {Rutas.Artefactos}");
        Console.WriteLine($"  Modelos (API)           {Rutas.Modelos}");
        Console.WriteLine($"  ONNX Runtime            {typeof(Microsoft.ML.OnnxRuntime.InferenceSession).Assembly.GetName().Version}");
        Console.WriteLine("\n  Bienvenidos a Musa ML — 100% C# sobre la infraestructura .NET de Microsoft.");
    }
}
