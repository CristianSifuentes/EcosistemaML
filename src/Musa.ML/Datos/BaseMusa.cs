namespace Musa.ML.Datos;

public sealed record Pais(int PaisID, string Codigo, string Nombre, string Continente);
public sealed record Categoria(int CategoriaID, string Nombre);
public sealed record TipoCliente(int TipoClienteID, string Nombre);
public sealed record Sucursal(int SucursalID, string Nombre, string Ciudad, int PaisID);
public sealed record Empleado(int EmpleadoID, int SucursalID, DateTime FechaIngreso, string Cargo);
public sealed record Cliente(int ClienteID, string Email, int PaisID, string Ciudad, int TipoClienteID, DateTime FechaRegistro, bool Activo);
public sealed record Producto(int ProductoID, string Codigo, string Nombre, int CategoriaID, decimal Precio, int Stock, bool Activo, string Descripcion = "");
public sealed record Pedido(int PedidoID, int ClienteID, int SucursalID, int EmpleadoID, DateTime Fecha, string Estado, decimal Total, string Notas);
public sealed record Detalle(int DetalleID, int PedidoID, int ProductoID, int Cantidad, decimal PrecioUnitario);

/// <summary>
/// La base Musa (tienda de arte) leída desde los 9 CSV con los que se carga SQL Server en SQLDeep.
/// Los CSV son la fuente de verdad reproducible; la BD en Docker puede tener cambios manuales (ver clase 5).
/// </summary>
public sealed class BaseMusa
{
    public required IReadOnlyList<Pais> Paises { get; init; }
    public required IReadOnlyList<Categoria> Categorias { get; init; }
    public required IReadOnlyList<TipoCliente> TiposCliente { get; init; }
    public required IReadOnlyList<Sucursal> Sucursales { get; init; }
    public required IReadOnlyList<Empleado> Empleados { get; init; }
    public required IReadOnlyList<Cliente> Clientes { get; init; }
    public required IReadOnlyList<Producto> Productos { get; init; }
    public required IReadOnlyList<Pedido> Pedidos { get; init; }
    public required IReadOnlyList<Detalle> Detalles { get; init; }
    public required string Directorio { get; init; }

    public static readonly string[] Archivos =
    [
        "01_Paises.csv", "02_Categorias.csv", "03_TiposCliente.csv", "04_Sucursales.csv", "05_Empleados.csv",
        "06_Clientes.csv", "07_Productos.csv", "08_Pedidos.csv", "09_DetallePedidos.csv",
    ];

    public static BaseMusa Cargar(string dir)
    {
        string P(string f) => Path.Combine(dir, f);
        return new BaseMusa
        {
            Directorio = dir,
            Paises = Csv.Leer(P(Archivos[0])).Select(r => new Pais(r.I("PaisID"), r["CodigoPais"], r["NombrePais"], r["Continente"])).ToList(),
            Categorias = Csv.Leer(P(Archivos[1])).Select(r => new Categoria(r.I("CategoriaID"), r["NombreCategoria"])).ToList(),
            TiposCliente = Csv.Leer(P(Archivos[2])).Select(r => new TipoCliente(r.I("TipoClienteID"), r["NombreTipo"])).ToList(),
            Sucursales = Csv.Leer(P(Archivos[3])).Select(r => new Sucursal(r.I("SucursalID"), r["NombreSucursal"], r["Ciudad"], r.I("PaisID"))).ToList(),
            Empleados = Csv.Leer(P(Archivos[4])).Select(r => new Empleado(r.I("EmpleadoID"), r.I("SucursalID"), r.D("FechaIngreso"), r["Cargo"])).ToList(),
            Clientes = Csv.Leer(P(Archivos[5])).Select(r => new Cliente(r.I("ClienteID"), r["Email"], r.I("PaisID"), r["Ciudad"], r.I("TipoClienteID"), r.D("FechaRegistro"), r.B("Activo"))).ToList(),
            Productos = Csv.Leer(P(Archivos[6])).Select(r => new Producto(r.I("ProductoID"), r["CodigoProducto"], r["NombreProducto"], r.I("CategoriaID"), r.M("Precio"), r.I("Stock"), r.B("Activo"), r["Descripcion"])).ToList(),
            Pedidos = Csv.Leer(P(Archivos[7])).Select(r => new Pedido(r.I("PedidoID"), r.I("ClienteID"), r.I("SucursalID"), r.I("EmpleadoID"), r.D("FechaPedido"), r["Estado"], r.M("Total"), r["Notas"])).ToList(),
            Detalles = Csv.Leer(P(Archivos[8])).Select(r => new Detalle(r.I("DetalleID"), r.I("PedidoID"), r.I("ProductoID"), r.I("Cantidad"), r.M("PrecioUnitario"))).ToList(),
        };
    }
}
