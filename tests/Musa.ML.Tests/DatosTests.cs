using Musa.ML.Ciencia;
using Musa.ML.Datos;
using Xunit;

namespace Musa.ML.Tests;

/// <summary>Reglas que protegen contra fugas de datos y errores de lectura. Usan una Musa en miniatura construida en memoria.</summary>
public sealed class DatosTests
{
    /// <summary>Musa en miniatura, coherente: Total = Σ Cantidad·PrecioUnitario en cada pedido.</summary>
    public static BaseMusa MiniMusa()
    {
        var d0 = new DateTime(2024, 1, 10, 10, 0, 0);
        return new BaseMusa
        {
            Directorio = "",
            Paises = [new(1, "MX", "México", "América"), new(2, "AR", "Argentina", "América")],
            Categorias = [new(1, "Pintura"), new(4, "Materiales de Arte")],
            TiposCliente = [new(1, "Regular")],
            Sucursales = [new(1, "CDMX", "CDMX", 1)],
            Empleados = [new(1, 1, new DateTime(2020, 1, 1), "Vendedor")],
            Clientes = [new(1, "a@x.com", 1, "CDMX", 1, new DateTime(2023, 1, 1), true), new(2, "b@x.com", 2, "BA", 1, new DateTime(2023, 6, 1), true)],
            Productos =
            [
                new(1, "PINT-001", "Óleo Atardecer", 1, 100, 5, true, "Óleo sobre lienzo, firmado"),
                new(2, "MAT-001", "Set de Pinceles", 4, 300, 9, true, "Pinceles redondos para acuarela"),
            ],
            Pedidos =
            [
                new(10, 1, 1, 1, d0, "Completado", 100m, ""),
                new(11, 1, 1, 1, d0.AddDays(10), "Completado", 400m, ""),
                new(12, 2, 1, 1, d0.AddDays(5), "Cancelado", 300m, ""),
                new(13, 1, 1, 1, d0.AddDays(30), "Enviado", 1000m, ""),
            ],
            Detalles =
            [
                new(1, 10, 1, 1, 100m),
                new(2, 11, 1, 1, 100m), new(3, 11, 2, 1, 300m),
                new(4, 12, 2, 1, 300m),
                new(5, 13, 1, 10, 100m),
            ],
        };
    }

    [Fact]
    public void Features_as_of_solo_ven_pedidos_anteriores_del_mismo_cliente()
    {
        var f = FeaturesPedido.Construir(MiniMusa()).ToDictionary(x => x.PedidoID);
        Assert.Equal(0, f[10].PedidosPrevios); Assert.Equal(1, f[10].SinHistoria); Assert.Equal(0, f[10].LogTicketPrevio);
        Assert.Equal(1, f[11].PedidosPrevios); Assert.Equal(Math.Log(100), f[11].LogTicketPrevio, 5);
        Assert.Equal(2, f[13].PedidosPrevios); Assert.Equal((Math.Log(100) + Math.Log(400)) / 2, f[13].LogTicketPrevio, 5);
        Assert.Equal(Math.Log(1 + 20), f[13].LogDiasDesdeUltimo, 5);
        Assert.Equal(0, f[12].PedidosPrevios); // el pedido del cliente 2 no ve los del cliente 1
    }

    [Fact]
    public void Features_no_dependen_del_futuro_agregar_un_pedido_posterior_no_cambia_las_filas_previas()
    {
        var m = MiniMusa();
        var antes = FeaturesPedido.Construir(m).ToDictionary(x => x.PedidoID);
        var conFuturo = new BaseMusa
        {
            Directorio = "", Paises = m.Paises, Categorias = m.Categorias, TiposCliente = m.TiposCliente, Sucursales = m.Sucursales,
            Empleados = m.Empleados, Clientes = m.Clientes, Productos = m.Productos, Detalles = m.Detalles,
            Pedidos = [.. m.Pedidos, new Pedido(99, 1, 1, 1, new DateTime(2025, 1, 1), "Completado", 99999m, "")],
        };
        var despues = FeaturesPedido.Construir(conFuturo).ToDictionary(x => x.PedidoID);
        foreach (var id in antes.Keys)
            Assert.Equal(antes[id].VectorNumerico(), despues[id].VectorNumerico());
    }

    [Fact]
    public void Mismo_pais_compara_pais_de_sucursal_con_pais_del_cliente()
    {
        var f = FeaturesPedido.Construir(MiniMusa()).ToDictionary(x => x.PedidoID);
        Assert.Equal(1, f[10].MismoPais); // cliente MX, sucursal MX
        Assert.Equal(0, f[12].MismoPais); // cliente AR, sucursal MX
    }

    [Fact]
    public void GroupKFold_nunca_pone_un_grupo_en_train_y_test_a_la_vez()
    {
        var grupos = Enumerable.Range(0, 60).Select(i => $"C{i % 13}").ToArray();
        foreach (var (tr, te) in Particiones.GrupoKFold(grupos, 5, 42))
            Assert.Empty(tr.Select(i => grupos[i]).Intersect(te.Select(i => grupos[i])));
    }

    [Fact]
    public void KFold_pone_cada_indice_exactamente_una_vez_en_test()
    {
        var enTest = Particiones.KFold(23, 5, 7).SelectMany(s => s.Test).OrderBy(i => i).ToArray();
        Assert.Equal(Enumerable.Range(0, 23), enTest);
    }

    [Fact]
    public void Estratificado_conserva_la_proporcion_de_clases_en_cada_fold()
    {
        var y = Enumerable.Range(0, 100).Select(i => i < 20).ToArray();
        foreach (var (_, te) in Particiones.KFoldEstratificado(y, 5, 1))
            Assert.Equal(4, te.Count(i => y[i]));
    }

    [Fact]
    public void Csv_respeta_comillas_comas_y_comillas_escapadas()
    {
        var ruta = Path.GetTempFileName();
        File.WriteAllText(ruta, "﻿id,texto\n1,\"Hola, mundo\"\n2,\"Dijo \"\"gol\"\"\"\n");
        var filas = Csv.Leer(ruta);
        Assert.Equal("Hola, mundo", filas[0]["texto"]);
        Assert.Equal("Dijo \"gol\"", filas[1]["texto"]);
        File.Delete(ruta);
    }

    [Fact]
    public void Csv_falla_fuerte_si_el_archivo_no_existe_nunca_cae_a_datos_sinteticos()
    {
        Assert.Throws<FileNotFoundException>(() => Csv.Leer("/no/existe.csv"));
    }

    [Fact]
    public void Limpiar_texto_quita_signos_espanoles_y_conserva_tildes_y_enie()
    {
        Assert.Equal("qué golazo de la peña", Texto.Limpiar("¡¿Qué GOLAZO de la Peña?!"));
    }

    [Fact]
    public void Cuasi_duplicados_agrupa_parafrasis_y_separa_frases_distintas()
    {
        var g = Texto.GruposCuasiDuplicados(["Partido equilibrado, resultado justo.", "Encuentro equilibrado y justo.", "El portero fue sobresaliente."], 0.3);
        Assert.Equal(g[0], g[1]);
        Assert.NotEqual(g[0], g[2]);
    }
}
