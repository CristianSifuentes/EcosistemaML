namespace Musa.ML.Datos;

/// <summary>Resuelve rutas: raíz del repo, CSV de Musa (repo hermano SQLDeep), artefactos y modelos.</summary>
public static class Rutas
{
    public static string Raiz { get; } = BuscarRaiz();

    /// <summary>MUSA_CSV_DIR o, por defecto, el repo hermano SQLDeep: workspace/SQL/SQLDeep/cvs.</summary>
    public static string MusaCsv =>
        Environment.GetEnvironmentVariable("MUSA_CSV_DIR") is { Length: > 0 } d
            ? d
            : Path.GetFullPath(Path.Combine(Raiz, "..", "..", "SQL", "SQLDeep", "cvs"));

    public static string Artefactos => Crear(Path.Combine(Raiz, "artifacts", "curso"));

    /// <summary>MUSA_MODELOS_DIR o artifacts/curso/modelos (lo que escribe la clase 18 y lee la API).</summary>
    public static string Modelos =>
        Environment.GetEnvironmentVariable("MUSA_MODELOS_DIR") is { Length: > 0 } d ? d : Crear(Path.Combine(Artefactos, "modelos"));

    private static string Crear(string d) { Directory.CreateDirectory(d); return d; }

    private static string BuscarRaiz()
    {
        foreach (var inicio in new[] { AppContext.BaseDirectory, Directory.GetCurrentDirectory() })
        {
            var d = new DirectoryInfo(inicio);
            while (d is not null)
            {
                if (Directory.Exists(Path.Combine(d.FullName, "src")) && Directory.Exists(Path.Combine(d.FullName, "sql")))
                    return d.FullName;
                d = d.Parent;
            }
        }
        throw new DirectoryNotFoundException("No encontré la raíz de EcosistemaML (carpetas src/ y sql/).");
    }
}
