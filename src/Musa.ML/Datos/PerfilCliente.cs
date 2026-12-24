namespace Musa.ML.Datos;

/// <summary>
/// Perfil de comportamiento de un cliente "as of" una fecha de corte (sin pedidos cancelados).
/// Es la materia prima del clustering y del PCA (clases 15–17) y del modelo de segmentos que sirve la API.
/// </summary>
public sealed record PerfilCliente(
    int ClienteID,
    string TipoCliente,
    float RecenciaDias,           // días desde la última compra
    float Frecuencia,             // nº de pedidos
    float LogTicketMedio,         // media de ln(Total)
    float UnidadesPorPedido,      // tamaño de canasta
    float CategoriasDistintas,    // amplitud de gustos
    float ProporcionObraOriginal, // % del gasto en obra original (pintura, escultura, fotografía, cerámica, grabado)
    float AntiguedadAnios)        // corte − registro
{
    public static readonly string[] Columnas =
        ["RecenciaDias", "Frecuencia", "LogTicketMedio", "UnidadesPorPedido", "CategoriasDistintas", "ProporcionObraOriginal", "AntiguedadAnios"];

    public float[] Vector() => [RecenciaDias, Frecuencia, LogTicketMedio, UnidadesPorPedido, CategoriasDistintas, ProporcionObraOriginal, AntiguedadAnios];

    /// <summary>Categorías de obra original (vs materiales, libros, láminas).</summary>
    public static readonly HashSet<string> ObraOriginal = ["Pintura", "Escultura", "Fotografía", "Cerámica", "Grabado y Serigrafía"];

    public static List<PerfilCliente> Construir(BaseMusa m, DateTime? corte = null)
    {
        var c = corte ?? m.Pedidos.Max(p => p.Fecha).Date.AddDays(1);
        var clientes = m.Clientes.ToDictionary(x => x.ClienteID);
        var tipos = m.TiposCliente.ToDictionary(t => t.TipoClienteID, t => t.Nombre);
        var categoriaDe = m.Productos.ToDictionary(p => p.ProductoID, p => m.Categorias.First(k => k.CategoriaID == p.CategoriaID).Nombre);
        var lineas = m.Detalles.ToLookup(d => d.PedidoID);

        return m.Pedidos.Where(p => p.Estado != "Cancelado" && p.Fecha < c)
            .GroupBy(p => p.ClienteID)
            .Select(g =>
            {
                var det = g.SelectMany(p => lineas[p.PedidoID]).ToList();
                decimal gasto = det.Sum(d => d.Cantidad * d.PrecioUnitario);
                decimal original = det.Where(d => ObraOriginal.Contains(categoriaDe[d.ProductoID])).Sum(d => d.Cantidad * d.PrecioUnitario);
                var cli = clientes[g.Key];
                return new PerfilCliente(
                    g.Key, tipos[cli.TipoClienteID],
                    (float)(c - g.Max(p => p.Fecha)).TotalDays,
                    g.Count(),
                    (float)g.Average(p => Math.Log((double)p.Total)),
                    (float)det.Sum(d => d.Cantidad) / g.Count(),
                    det.Select(d => categoriaDe[d.ProductoID]).Distinct().Count(),
                    gasto == 0 ? 0 : (float)(original / gasto),
                    (float)((c - cli.FechaRegistro).TotalDays / 365.25));
            })
            .OrderBy(p => p.ClienteID)
            .ToList();
    }
}
