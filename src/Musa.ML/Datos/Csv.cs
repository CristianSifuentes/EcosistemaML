using System.Globalization;
using System.Text;

namespace Musa.ML.Datos;

/// <summary>Lector CSV mínimo (RFC 4180: comillas, comas y comillas escapadas). Devuelve filas como diccionarios por encabezado.</summary>
public static class Csv
{
    public static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    public static List<Dictionary<string, string>> Leer(string ruta)
    {
        if (!File.Exists(ruta))
            throw new FileNotFoundException($"No existe el CSV '{ruta}'. Este proyecto nunca cae a datos sintéticos en silencio.", ruta);

        var texto = File.ReadAllText(ruta, Encoding.UTF8).TrimStart('﻿');
        var filas = Parsear(texto);
        if (filas.Count == 0) throw new InvalidDataException($"CSV vacío: {ruta}");
        var enc = filas[0];
        var res = new List<Dictionary<string, string>>(filas.Count - 1);
        for (int i = 1; i < filas.Count; i++)
        {
            var f = filas[i];
            if (f.Count == 1 && f[0].Length == 0) continue; // línea en blanco final
            if (f.Count != enc.Count)
                throw new InvalidDataException($"{Path.GetFileName(ruta)} fila {i + 1}: {f.Count} columnas, se esperaban {enc.Count}");
            var d = new Dictionary<string, string>(enc.Count);
            for (int c = 0; c < enc.Count; c++) d[enc[c]] = f[c];
            res.Add(d);
        }
        return res;
    }

    private static List<List<string>> Parsear(string s)
    {
        var filas = new List<List<string>>();
        var fila = new List<string>();
        var campo = new StringBuilder();
        bool enComillas = false;
        for (int i = 0; i < s.Length; i++)
        {
            char ch = s[i];
            if (enComillas)
            {
                if (ch == '"' && i + 1 < s.Length && s[i + 1] == '"') { campo.Append('"'); i++; }
                else if (ch == '"') enComillas = false;
                else campo.Append(ch);
                continue;
            }
            switch (ch)
            {
                case '"': enComillas = true; break;
                case ',': fila.Add(campo.ToString()); campo.Clear(); break;
                case '\r': break;
                case '\n': fila.Add(campo.ToString()); campo.Clear(); filas.Add(fila); fila = new List<string>(); break;
                default: campo.Append(ch); break;
            }
        }
        if (campo.Length > 0 || fila.Count > 0) { fila.Add(campo.ToString()); filas.Add(fila); }
        return filas;
    }

    public static int I(this Dictionary<string, string> f, string k) => int.Parse(f[k], Inv);
    public static float F(this Dictionary<string, string> f, string k) => float.Parse(f[k], Inv);
    public static decimal M(this Dictionary<string, string> f, string k) => decimal.Parse(f[k], Inv);
    public static DateTime D(this Dictionary<string, string> f, string k) => DateTime.Parse(f[k], Inv);
    public static bool B(this Dictionary<string, string> f, string k) => f[k] is "1" or "true" or "True";
}
