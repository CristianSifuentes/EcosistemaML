using Musa.ML.Datos;

namespace Musa.ML.Ciencia;

/// <summary>
/// "Productos que se compran juntos" (ejercicio 085 de SQLDeep) como reglas de asociación:
///   soporte(A,B) = P(A ∧ B),  confianza(A→B) = P(B | A),  lift(A,B) = P(A ∧ B) / (P(A)·P(B)).
/// lift > 1 ⇒ aparecen juntos más de lo que predice la independencia. Con pocas canastas, un lift alto con
/// 1 co-ocurrencia es anécdota: por eso se exige un mínimo de co-ocurrencias y se reporta el conteo.
/// </summary>
public sealed class CoCompra
{
    private readonly int _canastas;
    private readonly Dictionary<int, int> _conteo;
    private readonly Dictionary<(int, int), int> _pares;
    private readonly Dictionary<int, Producto> _productos;

    public CoCompra(BaseMusa m)
    {
        var canastas = m.Pedidos.Where(p => p.Estado != "Cancelado").Select(p => p.PedidoID).ToHashSet();
        var porPedido = m.Detalles.Where(d => canastas.Contains(d.PedidoID)).GroupBy(d => d.PedidoID)
                         .Select(g => g.Select(d => d.ProductoID).Distinct().OrderBy(x => x).ToArray()).ToList();
        _canastas = porPedido.Count;
        _conteo = porPedido.SelectMany(c => c).GroupBy(x => x).ToDictionary(g => g.Key, g => g.Count());
        _pares = new();
        foreach (var c in porPedido)
            for (int i = 0; i < c.Length; i++)
                for (int j = i + 1; j < c.Length; j++)
                    _pares[(c[i], c[j])] = _pares.GetValueOrDefault((c[i], c[j])) + 1;
        _productos = m.Productos.ToDictionary(p => p.ProductoID);
    }

    public int Canastas => _canastas;

    public IReadOnlyList<(Producto Producto, int Juntos, double Confianza, double Lift)> SeCompranCon(int productoId, int minimoJuntos = 2, int k = 5)
    {
        if (!_conteo.TryGetValue(productoId, out var nA)) return [];
        return _pares.Where(p => (p.Key.Item1 == productoId || p.Key.Item2 == productoId) && p.Value >= minimoJuntos)
            .Select(p =>
            {
                int otro = p.Key.Item1 == productoId ? p.Key.Item2 : p.Key.Item1;
                double pAB = (double)p.Value / _canastas, pA = (double)nA / _canastas, pB = (double)_conteo[otro] / _canastas;
                return (_productos[otro], p.Value, Confianza: (double)p.Value / nA, Lift: pAB / (pA * pB));
            })
            .OrderByDescending(r => r.Lift).ThenByDescending(r => r.Value).Take(k).ToList();
    }

    public IReadOnlyList<(Producto A, Producto B, int Juntos, double Lift)> MejoresPares(int minimoJuntos = 2, int k = 10) =>
        _pares.Where(p => p.Value >= minimoJuntos)
              .Select(p => (_productos[p.Key.Item1], _productos[p.Key.Item2], p.Value,
                            (double)p.Value * _canastas / (_conteo[p.Key.Item1] * (double)_conteo[p.Key.Item2])))
              .OrderByDescending(r => r.Item4).ThenByDescending(r => r.Value).Take(k).ToList();
}
