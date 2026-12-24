using Musa.ML.Curso;
using Musa.ML.Curso.Clases;

// Curso "Fundamentos de Machine Learning" (Platzi) replicado en C# y .NET con los datos de la tienda Musa.
// Uso:  dotnet run --project src/Musa.ML.Curso -- <n>|todas|lista
var clases = new SortedDictionary<int, (string Titulo, Action<Contexto> Ejecutar)>
{
    [1] = ("Supervisado, no supervisado o refuerzo", Modulo1.Clase01),
    [2] = ("Modelos supervisados: cuál y por qué", Modulo1.Clase02),
    [3] = ("Clustering y PCA sin etiquetas", Modulo1.Clase03),
    [4] = ("Configuración del entorno .NET", Modulo1.Clase04),
    [5] = ("Limpieza y validación de datos", Modulo2.Clase05),
    [6] = ("Estadística descriptiva", Modulo2.Clase06),
    [7] = ("Escalado: MinMax vs estandarización", Modulo2.Clase07),
    [8] = ("Feature engineering (as-of)", Modulo3.Clase08),
    [9] = ("Selección de características", Modulo3.Clase09),
    [10] = ("División de datos y generalización", Modulo4.Clase10),
    [11] = ("Regresión lineal (a mano y con ML.NET)", Modulo4.Clase11),
    [12] = ("¿Funciona mi regresión? Métricas", Modulo4.Clase12),
    [13] = ("Leer R² con criterio", Modulo4.Clase13),
    [14] = ("Árbol de decisión vs regresión lineal", Modulo4.Clase14),
    [15] = ("K-Means: segmentos de clientes", Modulo5.Clase15),
    [16] = ("Interpretar clusters", Modulo5.Clase16),
    [17] = ("PCA de perfiles de cliente", Modulo5.Clase17),
    [18] = ("Pipeline: ticket + segmentos + ONNX + co-compra", Modulo6.Clase18),
    [19] = ("Redes neuronales con TorchSharp", Modulo7.Clase19),
    [20] = ("NLP del catálogo: categoría y búsqueda", Modulo8.Clase20),
};

var arg = args.FirstOrDefault() ?? "lista";
if (arg == "lista")
{
    Console.WriteLine("Clases disponibles (dotnet run --project src/Musa.ML.Curso -- <n>|todas):");
    foreach (var (n, (t, _)) in clases) Console.WriteLine($"  {n,2}. {t}");
    return 0;
}

var ctx = new Contexto();
var aEjecutar = arg == "todas" ? clases.Keys.ToList() : arg.Split(',').Select(int.Parse).ToList();
foreach (var n in aEjecutar)
{
    if (!clases.TryGetValue(n, out var c)) { Console.Error.WriteLine($"No existe la clase {n}"); return 1; }
    Console.WriteLine();
    Console.WriteLine(new string('═', 100));
    Console.WriteLine($" Clase {n:00} · {c.Titulo}");
    Console.WriteLine(new string('═', 100));
    c.Ejecutar(ctx);
}
return 0;
