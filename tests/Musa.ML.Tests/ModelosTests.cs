using Microsoft.ML;
using Microsoft.ML.Data;
using Musa.ML.Ciencia;
using Musa.ML.Datos;
using Musa.ML.Modelos;
using Xunit;

namespace Musa.ML.Tests;

/// <summary>Pruebas de los modelos y servicios. Todas son autocontenidas: generan sus datos y artefactos y FALLAN si algo falta.</summary>
public sealed class ModelosTests
{
    private static List<PedidoFila> PedidosSinteticos(int n, int semilla)
    {
        var rng = new Random(semilla);
        string[] tipos = ["Regular", "Premium", "VIP", "Corporativo"], paises = ["MX", "AR", "CL"], dias = ["Monday", "Saturday", "Sunday"];
        return Enumerable.Range(0, n).Select(i =>
        {
            int previos = rng.Next(0, 5);
            float tk = previos == 0 ? 0 : (float)(5 + rng.NextDouble() * 3);
            return new PedidoFila
            {
                TipoCliente = tipos[rng.Next(tipos.Length)], PaisCliente = paises[rng.Next(paises.Length)], DiaSemana = dias[rng.Next(dias.Length)],
                MismoPais = rng.Next(2), MesSin = (float)Math.Sin(i), MesCos = (float)Math.Cos(i), Hora = rng.Next(8, 21),
                AntiguedadAnios = (float)(rng.NextDouble() * 3), PedidosPrevios = previos, LogTicketPrevio = tk, SinHistoria = previos == 0 ? 1 : 0,
                LogDiasDesdeUltimo = previos == 0 ? 0 : (float)Math.Log(1 + rng.Next(1, 300)),
                LogTotal = (float)(6 + 0.4 * tk / 8 + rng.NextDouble()), ClienteKey = $"C{i % 17}",
            };
        }).ToList();
    }

    [Fact]
    public void Exportar_a_ONNX_y_ejecutar_con_ONNX_Runtime_da_las_mismas_predicciones_que_MLNET()
    {
        var filas = PedidosSinteticos(80, 3);
        var ml = new MLContext(seed: 42);
        var modelo = Entrenamiento.EntrenarTicket(ml, filas);
        var datos = ml.Data.LoadFromEnumerable(filas);
        var esperado = modelo.Transform(datos).GetColumn<float>("Score").ToArray();

        var ruta = Path.Combine(Path.GetTempPath(), $"musa_ticket_{Guid.NewGuid():N}.onnx");
        try
        {
            Entrenamiento.ExportarOnnx(ml, modelo, datos, ruta);
            using var onnx = new TicketOnnx(ruta);
            var obtenido = onnx.Predecir(filas);
            Assert.Equal(esperado.Length, obtenido.Length);
            for (int i = 0; i < esperado.Length; i++)
                Assert.InRange(Math.Abs(esperado[i] - obtenido[i]), 0, 1e-4 + 1e-4 * Math.Abs(esperado[i])); // |a−b| ≤ atol + rtol·|b|
        }
        finally { File.Delete(ruta); }
    }

    [Fact]
    public void TicketOnnx_rechaza_un_grafo_cuyas_entradas_no_cubre_PedidoFila()
    {
        // Un modelo de segmentos tiene entrada 'Features' que PedidoFila no tiene: el contrato debe fallar al construir, no al predecir.
        var ml = new MLContext(seed: 1);
        var perfiles = Enumerable.Range(0, 20).Select(i => new PerfilCliente(i, "Regular", i, 1 + i % 3, 6, 4, 2, 0.5f, 1)).ToList();
        var modelo = Entrenamiento.EntrenarSegmentos(ml, perfiles, 2);
        var ruta = Path.Combine(Path.GetTempPath(), $"musa_seg_{Guid.NewGuid():N}.onnx");
        try
        {
            Entrenamiento.ExportarOnnx(ml, modelo, Entrenamiento.CargarSegmentos(ml, perfiles), ruta);
            Assert.Throws<InvalidDataException>(() => new TicketOnnx(ruta));
        }
        finally { File.Delete(ruta); }
    }

    [Fact]
    public void Solicitud_de_la_API_produce_las_mismas_features_que_el_entrenamiento()
    {
        var m = DatosTests.MiniMusa();
        var f = FeaturesPedido.Construir(m).Single(x => x.PedidoID == 13);
        var cli = m.Clientes.Single(c => c.ClienteID == 1);
        var previos = m.Pedidos.Where(p => p.ClienteID == 1 && p.Fecha < f.Fecha).ToList();
        var s = new TicketSolicitud("Regular", "mx", f.Fecha, SucursalEnSuPais: true, cli.FechaRegistro, previos.Count,
            (decimal)Math.Exp(previos.Average(p => Math.Log((double)p.Total))), previos.Max(p => p.Fecha));
        Assert.Empty(s.Validar());
        var api = s.APedidoFila();
        var esperado = f.VectorNumerico(); var obtenido = api.VectorNumerico();
        for (int i = 0; i < esperado.Length; i++) Assert.Equal(esperado[i], obtenido[i], 4);
        Assert.Equal(f.PaisCliente, api.PaisCliente);
        Assert.Equal(f.DiaSemana, api.DiaSemana);
    }

    [Fact]
    public void Solicitud_que_mira_al_futuro_es_invalida()
    {
        var s = new TicketSolicitud("Regular", "MX", new DateTime(2024, 1, 1), true, new DateTime(2023, 1, 1), 1, 100m, new DateTime(2024, 6, 1));
        Assert.Contains(s.Validar(), e => e.Contains("futuro"));
    }

    [Fact]
    public void CoCompra_calcula_lift_como_PAB_sobre_PA_por_PB()
    {
        var m = DatosTests.MiniMusa();
        var co = new CoCompra(m);
        // canastas no canceladas: {1}, {1,2}, {1} ⇒ P(1)=1, P(2)=1/3, P(1∧2)=1/3 ⇒ lift = (1/3)/(1·1/3) = 1 (el óleo está en todas)
        var r = co.SeCompranCon(1, minimoJuntos: 1);
        Assert.Equal(3, co.Canastas);
        Assert.Equal(1.0, r.Single().Lift, 10);
        Assert.Equal(1, r.Single().Juntos);
        Assert.Equal(1.0 / 3, r.Single().Confianza, 10);
        Assert.Empty(co.SeCompranCon(1, minimoJuntos: 2)); // 1 co-ocurrencia no alcanza el mínimo
    }

    [Fact]
    public void Perfil_de_cliente_excluye_cancelados_y_calcula_proporcion_de_obra_original()
    {
        var p = PerfilCliente.Construir(DatosTests.MiniMusa(), new DateTime(2024, 3, 1)).ToDictionary(x => x.ClienteID);
        Assert.False(p.ContainsKey(2));                 // su único pedido está cancelado
        Assert.Equal(3, p[1].Frecuencia);
        Assert.Equal(2, p[1].CategoriasDistintas);       // Pintura + Materiales de Arte
        // gasto: pedido 10 = 100 (óleo), 11 = 100 (óleo) + 300 (pinceles), 13 = 1000 (óleo) ⇒ original = 1200/1500
        Assert.Equal(0.8f, p[1].ProporcionObraOriginal, 4);
    }

    [Fact]
    public void Buscador_encuentra_el_producto_por_su_nombre_aunque_falte_la_tilde()
    {
        var b = new BuscadorProductos(DatosTests.MiniMusa());
        Assert.Equal("Óleo Atardecer", b.Buscar("oleo atardecer", 1)[0].Producto.Nombre);
    }
}
