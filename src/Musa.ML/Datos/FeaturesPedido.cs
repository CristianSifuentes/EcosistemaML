using Microsoft.ML.Data;

namespace Musa.ML.Datos;

/// <summary>
/// Una fila por pedido con features "as of": solo usan información disponible ANTES del instante del pedido.
/// Pregunta de negocio: "cuando un cliente entra a la tienda, ¿qué ticket esperamos?" — por eso NO se usan las líneas
/// del pedido (Total = Σ Cantidad·PrecioUnitario exactamente: sería fuga de objetivo).
/// Equivalente SQL con funciones de ventana: sql/features_pedidos.sql.
/// </summary>
public sealed class PedidoFila
{
    /// <summary>Objetivo: ln(Total). El total tiene cola larga (12.85 … 12 068): en log el error es relativo.</summary>
    public float LogTotal { get; set; }

    // Categóricas (se codifican one-hot en el pipeline)
    public string TipoCliente { get; set; } = "";
    public string PaisCliente { get; set; } = "";
    public string DiaSemana { get; set; } = "";

    // Numéricas
    public float MismoPais { get; set; }          // 1 si la sucursal está en el país del cliente (el "local vs visitante" de Musa)
    public float MesSin { get; set; }             // estacionalidad cíclica: diciembre y enero quedan cerca
    public float MesCos { get; set; }
    public float Hora { get; set; }
    public float AntiguedadAnios { get; set; }    // (fecha pedido − fecha registro) en años
    public float PedidosPrevios { get; set; }     // conteo as-of
    public float LogTicketPrevio { get; set; }    // media de ln(Total) de pedidos previos (0 si no hay)
    public float SinHistoria { get; set; }        // indicador explícito de "no hay pedidos previos"
    public float LogDiasDesdeUltimo { get; set; } // ln(1 + días desde el último pedido); 0 si no hay

    /// <summary>Clave de grupo para particiones por cliente.</summary>
    public string ClienteKey { get; set; } = "";

    [NoColumn] public int PedidoID { get; set; }
    [NoColumn] public DateTime Fecha { get; set; }
    [NoColumn] public string Estado { get; set; } = "";
    [NoColumn] public double Total { get; set; }

    public static readonly string[] Numericas =
        ["MismoPais", "MesSin", "MesCos", "Hora", "AntiguedadAnios", "PedidosPrevios", "LogTicketPrevio", "SinHistoria", "LogDiasDesdeUltimo"];

    public static readonly string[] Categoricas = ["TipoCliente", "PaisCliente", "DiaSemana"];

    public double[] VectorNumerico() =>
        [MismoPais, MesSin, MesCos, Hora, AntiguedadAnios, PedidosPrevios, LogTicketPrevio, SinHistoria, LogDiasDesdeUltimo];
}

public static class FeaturesPedido
{
    public static List<PedidoFila> Construir(BaseMusa m)
    {
        var clientes = m.Clientes.ToDictionary(c => c.ClienteID);
        var sucursales = m.Sucursales.ToDictionary(s => s.SucursalID);
        var paises = m.Paises.ToDictionary(p => p.PaisID);
        var tipos = m.TiposCliente.ToDictionary(t => t.TipoClienteID);

        var filas = new List<PedidoFila>();
        foreach (var grupo in m.Pedidos.GroupBy(p => p.ClienteID))
        {
            var previos = new List<Pedido>();
            foreach (var p in grupo.OrderBy(p => p.Fecha).ThenBy(p => p.PedidoID))
            {
                var c = clientes[p.ClienteID];
                // as-of estricto: solo pedidos con fecha anterior (dos pedidos en el mismo instante no se ven entre sí)
                var antes = previos.Where(q => q.Fecha < p.Fecha).ToList();
                filas.Add(new PedidoFila
                {
                    PedidoID = p.PedidoID,
                    Fecha = p.Fecha,
                    Estado = p.Estado,
                    Total = (double)p.Total,
                    LogTotal = (float)Math.Log((double)p.Total),
                    TipoCliente = tipos[c.TipoClienteID].Nombre,
                    PaisCliente = paises[c.PaisID].Codigo,
                    DiaSemana = p.Fecha.DayOfWeek.ToString(),
                    MismoPais = sucursales[p.SucursalID].PaisID == c.PaisID ? 1 : 0,
                    MesSin = (float)Math.Sin(2 * Math.PI * p.Fecha.Month / 12.0),
                    MesCos = (float)Math.Cos(2 * Math.PI * p.Fecha.Month / 12.0),
                    Hora = p.Fecha.Hour + p.Fecha.Minute / 60f,
                    AntiguedadAnios = (float)((p.Fecha - c.FechaRegistro).TotalDays / 365.25),
                    PedidosPrevios = antes.Count,
                    LogTicketPrevio = antes.Count == 0 ? 0 : (float)antes.Average(q => Math.Log((double)q.Total)),
                    SinHistoria = antes.Count == 0 ? 1 : 0,
                    LogDiasDesdeUltimo = antes.Count == 0 ? 0 : (float)Math.Log(1 + (p.Fecha - antes.Max(q => q.Fecha)).TotalDays),
                    ClienteKey = $"C{p.ClienteID}",
                });
                previos.Add(p);
            }
        }
        return filas.OrderBy(f => f.Fecha).ThenBy(f => f.PedidoID).ToList();
    }
}
