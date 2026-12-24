# Módulo 4 · Modelado predictivo supervisado (clases 10–14)

Objetivo: `ln(Total)` del pedido de Musa con features *as-of*. Línea base: la media de train.

## Clase 10 · Dividir los datos
**La idea del curso.** Separar train y test (80/20, `random_state=42`) para medir la generalización.

**Lo que agregamos** (`dotnet run -- 10`):
- **El "slider" del curso, medido.** Para cada tamaño de test, 50 semillas:

| test | n | MAE medio | desv. entre semillas | rango |
|---|---|---|---|---|
| 10% | 20 | 1.026 | 0.152 | [0.667, 1.415] |
| 20% | 40 | 1.013 | 0.106 | [0.764, 1.254] |
| 50% | 100 | 1.042 | 0.068 | [0.909, 1.208] |

  Con n = 200, **la semilla mueve el MAE tanto como cambiar de modelo**. Una sola partición no basta para decidir.
- **Cada partición encarna una hipótesis de producción.** Aleatoria = "pedidos de clientes conocidos, intercalados en el tiempo" (31 de los 40 pedidos de test son de clientes que ya están en train). Temporal = "el próximo semestre". Por cliente (GroupKFold) = "clientes nuevos". Lo que significa el número depende de esa elección.

## Clase 11 · Regresión lineal
**La matemática.** OLS: `β = (XᵀX)⁻¹Xᵀy`, la proyección ortogonal de y sobre el espacio de las columnas de X. Implementada a mano con eliminación gaussiana con pivoteo (`Lineal.Ridge`, con λ = 0). Con X centrada, el intercepto es exactamente la media de y (6.7192 = 6.7192, verificado).

**Lo que encontramos** (`dotnet run -- 11`):
- Los coeficientes más grandes son `SinHistoria` (−1.23) y `LogTicketPrevio` (−0.76), con signos *contraintuitivos*, igual que el −0.05 de "tiros al arco" en el curso. La causa es **colinealidad**: sin historia ⇒ ticket previo = 0, de modo que las dos columnas se explican mutuamente y OLS reparte el efecto con signos arbitrarios. El κ de la clase 7 ya lo anunciaba. Un coeficiente solo se puede leer "manteniendo lo demás constante" si eso es posible en los datos.
- **Retransformación.** `exp(predicción en ln)` estima la *mediana*, no la media. El estimador *smearing* de Duan multiplica por `media(e^residuo)` (aquí, 1.83).
- **El "slider" del entrenador** muestra el ticket esperado según la historia, pero los escenarios heredan la inestabilidad de los coeficientes (un ticket previo más alto da un ticket esperado *menor*). Con un modelo sin señal, los escenarios son ruido con formato.

## Clase 12 · ¿Funciona el modelo?
**Las métricas.** MSE (en unidades al cuadrado), RMSE (castiga los errores grandes), MAE (el error típico, robusto) y R² (`1 − SSE/SST`, contra la media). En escala ln, un MAE de 1.1 significa que el ticket real suele estar a ×3 (o ÷3) de lo predicho.

**Lo que agregamos** (`dotnet run -- 12`):
- **IC bootstrap** (2000 remuestreos): MAE del ridge = 1.10, IC [0.85, 1.39]; R² con IC que cruza el 0.
- **Comparación pareada contra la línea base** (mismas filas): `MAE(base) − MAE(ridge)` = 0.002, IC [−0.20, 0.20]. **No hay evidencia de que el modelo supere a la media.**
- **El umbral de negocio** (`UMBRAL_MAE`, por defecto 0.80): se decide con el *peor caso plausible* (el extremo del IC), no con el punto.
- Residuos: media −0.11, pero **corr(residuo, predicho) = −0.28**. Cuando el modelo predice alto, el real tiende a quedar por debajo, y al revés: las predicciones están *demasiado dispersas*. Es la firma del sobreajuste y la razón por la que encoger los coeficientes hacia la media mejora el resultado (clase 13).

## Clase 13 · Leer R²
- **Por qué R² puede ser negativo.** Predecir la media de *train* y evaluar en test da `R² = −(ȳ_train − ȳ_test)² / var_test`, verificado numéricamente (−0.0101 = −0.0101). Un R² ligeramente negativo, como el −0.03 del curso, significa "igual que la media"; solo es grave si es muy negativo.
- **La huella del sobreajuste** (R² en train vs test): ridge 0.19 vs −0.04; un solo árbol **0.46 vs −0.46**; boosting 0.42 vs 0.03. Una brecha grande indica varianza.
- **Camino de regularización** (5×5 CV, λ en la escala de scikit-learn): el R² sube de −0.095 (λ = 0) a −0.046 (λ = 1000). **Cuanto más se encogen los coeficientes hacia cero, mejor.** Los datos dicen que no hay señal lineal aprovechable y que cualquier varianza que agrega el modelo es puro costo.
- Las "franjas" de R² (<0 malo, 0–0.3 bajo, >0.3 aceptable) son convenciones del dominio, no matemática.

**Hallazgo verificado: la escala de la L2 en SDCA.** ML.NET penaliza el objetivo *promediado por n*, así que `L2Regularization = 1` equivale a un `alpha ≈ n` de scikit-learn: encoge casi a la mitad. En el control positivo lineal (clase 14), el ridge con λ = 1 dio MAE 0.497; con λ = 0.01 dio **0.413**, frente a un piso teórico de 0.399. El proyecto usa 0.01 (≈ `Ridge(alpha≈1.6)`).

## Clase 14 · Árbol vs lineal
**La afirmación del curso.** R² negativo ⇒ la relación no es lineal ⇒ el árbol es mejor, y el árbol "gana" en un test de 20 filas.

**El torneo honesto** (`dotnet run -- 14`): 5×5 de CV repetida, con los mismos folds para todos.

| modelo | MAE (ln) | R² |
|---|---|---|
| **Línea base (media)** | **1.019 ± 0.081** | −0.051 |
| Bosque aleatorio | 1.039 ± 0.085 | −0.085 |
| Boosting (FastTree) | 1.072 ± 0.098 | −0.156 |
| Ridge (SDCA) | 1.122 ± 0.133 | −0.295 |
| Árbol (1 árbol) | 1.208 ± 0.113 | −0.441 |

**Controles positivos.** ¿El método detecta una diferencia cuando *sí* existe? Con n = 200 y ruido σ = 0.5 (piso MAE = σ√(2/π) = 0.399):

| Verdad | MAE ridge | MAE árbol |
|---|---|---|
| lineal: y = 0.8a − 0.5b + ε | **0.413** | 0.526 |
| escalones con interacción | 0.858 | **0.496** |

**Conclusión.** El método distingue perfectamente: con una verdad lineal gana el ridge y con escalones gana el árbol. En Musa **gana la media**, y el árbol es el *peor*. R² ≈ 0 no prueba que la relación sea no lineal; aquí indica que con estas features **no hay relación**. La siguiente mejora no es un algoritmo: son mejores features (por ejemplo, la categoría que el cliente navega) o más datos.
