# Módulo 5 · Aprendizaje no supervisado: segmentos de clientes (clases 15–17)

El curso agrupa jugadores por sus estadísticas. Aquí agrupamos **los 85 clientes de Musa con compras** según su comportamiento, calculado *as of* el día siguiente al último pedido y sin contar cancelados (`Datos/PerfilCliente.cs`):

| Rasgo | Definición | media (desv) |
|---|---|---|
| `RecenciaDias` | días desde la última compra | 290 (201) |
| `Frecuencia` | nº de pedidos | 2.1 (1.2) |
| `LogTicketMedio` | media de ln(Total) | 6.77 (0.90) ≈ $870 |
| `UnidadesPorPedido` | tamaño de la canasta | 7.5 (3.0) |
| `CategoriasDistintas` | amplitud de gustos | 4.2 (2.0) |
| `ProporcionObraOriginal` | % del gasto en pintura, escultura, fotografía, cerámica o grabado | 0.88 (0.20) |
| `AntiguedadAnios` | corte − registro | 2.4 (1.2) |

## Clase 15 · K-Means
**La matemática.** K-Means minimiza `J = Σ ‖xᵢ − μ_c(i)‖²`. El algoritmo de Lloyd alterna asignar y recalcular; J baja de forma monótona y termina en un mínimo **local**. Supone grupos aproximadamente esféricos y de tamaño parecido.

**Lo que encontramos** (`dotnet run -- 15`):
- **Hay estructura real.** Frecuencia y categorías distintas tienen r = 0.77; ticket y unidades, 0.56; ticket y obra original, 0.45; recencia y frecuencia, −0.41.
- **Escalar no es opcional.** Sin escalar, `RecenciaDias` aporta el **100%** de la varianza, porque está en días y vale cientos. Los "segmentos" salen como tramos de recencia (86, 320 y 593 días) y el resto de los rasgos queda idéntico entre grupos. Con estandarización (`fixZero: false`), la partición cambia por completo (ARI = 0.07).
- **Elegir k.** La silueta es máxima en **k = 3** (0.223), aunque por debajo de 0.25, lo que indica estructura moderada: existe, pero los grupos se tocan.
- **Los nombres son arbitrarios.** Con otras semillas, la partición coincide en parte (ARI de 0.34 a 0.73). Guarda centroides y nombra por perfil, nunca por "cluster 0".

**Reproducibilidad.** K-Means de ML.NET usa `NumberOfThreads = 1` (`Ciencia/Clustering.cs`). Con varios hilos, la inicialización paralela cambia el resultado entre corridas aunque haya semilla; esto se verificó en este proyecto.

## Clase 16 · Interpretar los segmentos
| Segmento | n | Perfil (z respecto de la base) | En el negocio |
|---|---|---|---|
| A | 25 | ticket **+1.0** (≈ $2 100), unidades +0.8, antigüedad −0.6, frecuencia −0.6 | **Coleccionistas nuevos de ticket alto**: 1 compra grande, hace ~1 año |
| B | 31 | frecuencia **+1.0** (3.3 pedidos), categorías +1.0, recencia −0.6 (169 d) | **Leales exploradores**: compran seguido y de todo |
| C | 29 | categorías −0.9, unidades −0.9, ticket −0.9 (≈ $400), obra original −0.5 | **Ocasionales de bajo gasto**: canasta chica, más materiales y láminas |

- **Boxplots.** La frecuencia separa de forma limpia: B va de 2 a 6 pedidos, mientras que A y C están en 1–2. El ticket separa A de C sin solaparse en el rango intercuartil.
- **Estabilidad bootstrap.** Reentrenando con 100 remuestreos, el **ARI medio es 0.55** (p10 = 0.29, p90 = 0.83). Es moderada: los segmentos A, B y C se reconocen en la mayoría de las muestras, pero los clientes de la frontera cambian de grupo. Sirven para orientar campañas, no para decisiones individuales delicadas.
- **Validación externa: el hallazgo de negocio.** Cruzamos los segmentos con el `TipoCliente` comercial (Regular, Premium, VIP, Corporativo): **ARI = 0.002**. La etiqueta comercial **no tiene ninguna relación** con cómo compra la gente. Hay "Regulares" en el segmento de ticket alto y "VIP" en el de bajo gasto. O la clasificación comercial se asigna con otro criterio, o está desactualizada; en cualquier caso, los segmentos de comportamiento aportan información que el CRM no tiene.

## Clase 17 · PCA
**La matemática.** PCA calcula los autovectores de la matriz de correlación. Lo implementamos con rotaciones de Jacobi (`Lineal.EigenSimetrica`) y lo verificamos contra `ML.NET ProjectToPrincipalComponents`: |corr| = 1.0000 en PC1 y PC2.

| PC | λ | explica | acumulada | cargas principales | lectura |
|---|---|---|---|---|---|
| 1 | 2.38 | 33.9% | 33.9% | categorías, frecuencia, unidades | **compromiso** (cuánto y cuán variado compra) |
| 2 | 1.67 | 23.9% | 57.8% | ticket (+), antigüedad (−), frecuencia (−) | **ticket del recién llegado** |
| 3 | 1.01 | 14.5% | 72.3% | obra original (+), unidades (−) | **gusto: obra vs materiales** |
| 4–7 | < 1 | 27.7% | 100% | | |

- **Criterio de Kaiser** (λ > 1): se retienen 3 componentes, y las tres tienen una lectura de negocio clara.
- PC1+PC2 explican el 58%; el plano 2D es un resumen útil pero parcial.
- **En el plano PC1×PC2 los tres segmentos ocupan regiones separadas**: A arriba (ticket alto), B a la izquierda (compromiso alto) y C a la derecha. Es soporte geométrico para los segmentos. Coordenadas en `artifacts/curso/clientes_pca.csv`.

**La lección del módulo.** Un método no supervisado siempre produce algo. Aquí lo validamos de tres maneras: estabilidad (bootstrap), geometría (PCA) y contraste externo (TipoCliente). Las tres dicen que la estructura es real y moderada, y que además contradice la clasificación comercial vigente.
