using Musa.ML.Datos;

namespace Musa.ML.Modelos;

/// <summary>
/// Lo que un consumidor (API, célula de Ventas) sabe de un cliente al entrar a la tienda, en unidades de negocio.
/// La conversión a features vive aquí — un solo lugar — para que entrenamiento y servicio no diverjan (training/serving skew).
/// </summary>
public sealed record TicketSolicitud(
    string TipoCliente,
    string PaisCliente,
    DateTime Fecha,
    bool SucursalEnSuPais,
    DateTime FechaRegistro,
    int PedidosPrevios,
    decimal? TicketPrevioPromedioGeometrico,  // e^(media de ln Total) de pedidos previos; null si no hay
    DateTime? FechaUltimoPedido)
{
    public IEnumerable<string> Validar()
    {
        if (string.IsNullOrWhiteSpace(TipoCliente)) yield return "TipoCliente es obligatorio.";
        if (string.IsNullOrWhiteSpace(PaisCliente) || PaisCliente.Length != 2) yield return "PaisCliente debe ser un código ISO de 2 letras.";
        if (PedidosPrevios < 0) yield return "PedidosPrevios no puede ser negativo.";
        if (PedidosPrevios > 0 && (TicketPrevioPromedioGeometrico is null or <= 0)) yield return "Con pedidos previos, TicketPrevioPromedioGeometrico debe ser > 0.";
        if (PedidosPrevios > 0 && FechaUltimoPedido is null) yield return "Con pedidos previos, FechaUltimoPedido es obligatoria.";
        if (FechaUltimoPedido > Fecha) yield return "FechaUltimoPedido no puede ser posterior a Fecha (sería mirar al futuro).";
    }

    /// <summary>Misma transformación que FeaturesPedido.Construir (verificado por test).</summary>
    public PedidoFila APedidoFila() => new()
    {
        TipoCliente = TipoCliente,
        PaisCliente = PaisCliente.ToUpperInvariant(),
        DiaSemana = Fecha.DayOfWeek.ToString(),
        MismoPais = SucursalEnSuPais ? 1 : 0,
        MesSin = (float)Math.Sin(2 * Math.PI * Fecha.Month / 12.0),
        MesCos = (float)Math.Cos(2 * Math.PI * Fecha.Month / 12.0),
        Hora = Fecha.Hour + Fecha.Minute / 60f,
        AntiguedadAnios = (float)((Fecha - FechaRegistro).TotalDays / 365.25),
        PedidosPrevios = PedidosPrevios,
        LogTicketPrevio = PedidosPrevios == 0 ? 0 : (float)Math.Log((double)TicketPrevioPromedioGeometrico!.Value),
        SinHistoria = PedidosPrevios == 0 ? 1 : 0,
        LogDiasDesdeUltimo = PedidosPrevios == 0 ? 0 : (float)Math.Log(1 + (Fecha - FechaUltimoPedido!.Value).TotalDays),
    };
}

/// <summary>Respuesta de ticket: siempre acompañada de la línea base y de una advertencia honesta si el modelo no la supera.</summary>
public sealed record TicketRespuesta(
    string Motor, double LnTotal, decimal TicketMediana, decimal TicketMedia, decimal LineaBase, bool ModeloSuperaLineaBase, string? Advertencia);

public sealed record SegmentoRespuesta(int ClienteID, uint Segmento, string Perfil, float[] Rasgos, string[] NombresRasgos);
