using Musa.ML.Datos;

namespace Musa.ML.Curso;

/// <summary>Carga perezosa y compartida de la base Musa y sus vistas derivadas, para que cada clase pida solo lo que usa.</summary>
public sealed class Contexto
{
    private readonly Lazy<BaseMusa> _musa = new(() => BaseMusa.Cargar(Rutas.MusaCsv));
    private readonly Lazy<List<PedidoFila>> _pedidos;
    private readonly Lazy<List<PerfilCliente>> _perfiles;

    public Contexto()
    {
        _pedidos = new(() => FeaturesPedido.Construir(Musa));
        _perfiles = new(() => PerfilCliente.Construir(Musa));
    }

    public BaseMusa Musa => _musa.Value;
    /// <summary>Una fila por pedido con features as-of (clases 6–14, 18–19).</summary>
    public List<PedidoFila> Pedidos => _pedidos.Value;
    /// <summary>Una fila por cliente con su perfil de compra (clases 15–18).</summary>
    public List<PerfilCliente> Perfiles => _perfiles.Value;

    public static void Titulo(string t) => Console.WriteLine($"\n▸ {t}");
    public static void Nota(string t) => Console.WriteLine($"  ⓘ {t}");
}
