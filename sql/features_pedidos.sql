-- Features "as of" por pedido sobre la base Musa (SQL Server) — gemelo de src/Musa.ML/Datos/FeaturesPedido.cs
-- Regla anti-fuga: cada ventana termina en "1 PRECEDING": un pedido solo ve pedidos ANTERIORES del mismo cliente.
-- No se usan DetallePedidos: Pedidos.Total = Σ Cantidad·PrecioUnitario (sería fuga de objetivo).
USE Musa;
GO

WITH base AS (
    SELECT  p.PedidoID,
            p.ClienteID,
            p.FechaPedido,
            p.Estado,
            LOG(CAST(p.Total AS FLOAT))                                   AS LogTotal,
            tc.NombreTipo                                                 AS TipoCliente,
            pa.CodigoPais                                                 AS PaisCliente,
            CASE WHEN s.PaisID = c.PaisID THEN 1 ELSE 0 END               AS MismoPais,
            SIN(2 * PI() * MONTH(p.FechaPedido) / 12.0)                   AS MesSin,
            COS(2 * PI() * MONTH(p.FechaPedido) / 12.0)                   AS MesCos,
            DATEPART(HOUR, p.FechaPedido) + DATEPART(MINUTE, p.FechaPedido) / 60.0 AS Hora,
            DATEDIFF(MINUTE, CAST(c.FechaRegistro AS DATETIME2(0)), p.FechaPedido) / (60.0 * 24 * 365.25) AS AntiguedadAnios
    FROM Pedidos p
    JOIN Clientes     c  ON c.ClienteID      = p.ClienteID
    JOIN TiposCliente tc ON tc.TipoClienteID = c.TipoClienteID
    JOIN Paises       pa ON pa.PaisID        = c.PaisID
    JOIN Sucursales   s  ON s.SucursalID     = p.SucursalID
),
historia AS (
    SELECT  b.*,
            COUNT(*)      OVER w AS PedidosPrevios,
            AVG(LogTotal) OVER w AS LogTicketPrevioNull,
            MAX(FechaPedido) OVER w AS UltimoPedido
    FROM base b
    WINDOW w AS (PARTITION BY ClienteID ORDER BY FechaPedido, PedidoID ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
)
SELECT  PedidoID, ClienteID, FechaPedido, Estado, TipoCliente, PaisCliente,
        MismoPais, MesSin, MesCos, Hora, AntiguedadAnios,
        PedidosPrevios,
        COALESCE(LogTicketPrevioNull, 0)                                   AS LogTicketPrevio,
        CASE WHEN PedidosPrevios = 0 THEN 1 ELSE 0 END                     AS SinHistoria,
        CASE WHEN UltimoPedido IS NULL THEN 0
             ELSE LOG(1 + DATEDIFF(MINUTE, UltimoPedido, FechaPedido) / 1440.0) END AS LogDiasDesdeUltimo,
        LogTotal
FROM historia
ORDER BY FechaPedido, PedidoID;
-- Nota: la cláusula WINDOW requiere SQL Server 2022 (compatibilidad 160). En versiones previas, repetir el OVER(...) en cada columna.
