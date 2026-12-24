# EcosistemaML

Machine learning **100% en C#** sobre la infraestructura .NET de Microsoft, con los datos de la tienda de arte **Musa** (repo SQLDeep), trabajado con el rigor de un científico, la precisión de un matemático y el criterio de un artista.

## Proyectos (`EcosistemaML.slnx`)

| Proyecto | Qué es |
|---|---|
| `src/Musa.ML` | Biblioteca: carga de Musa (9 CSV), features *as-of*, perfiles de cliente, estadística y álgebra escritas a mano, clustering, texto, buscador, co-compra, entrenamiento, exportación ONNX e inferencia con ONNX Runtime |
| `src/Musa.ML.Curso` | Las 20 clases de *Fundamentos de Machine Learning* (Platzi) replicadas y ejecutables, con TorchSharp para la clase de redes |
| `src/Musa.ML.Api` | ASP.NET Core minimal API: ticket esperado (ML.NET y ONNX), segmento de cliente, búsqueda, similares y co-compra, con health checks y OpenAPI |
| `tests/Musa.ML.Tests` | 30 pruebas xUnit: matemática verificada, reglas anti-fuga, paridad ONNX y contrato de la API |
| `sql/features_pedidos.sql` | Las features *as-of* en T-SQL (funciones de ventana), validadas contra C# |

**Stack:** .NET 11 · ML.NET 6.0 · Microsoft.ML.OnnxConverter · ONNX Runtime 1.32 · TorchSharp 0.107 · ASP.NET Core · Microsoft.Extensions.ML · System.Numerics.Tensors · Microsoft.Data.SqlClient · xUnit.

## Empezar

```bash
dotnet build EcosistemaML.slnx
dotnet run --project src/Musa.ML.Curso -- todas   # el curso completo (~30 s); la clase 18 genera los modelos
dotnet run --project src/Musa.ML.Api              # sirve los modelos → http://localhost:5xxx/openapi/v1.json
dotnet test EcosistemaML.slnx
```

Se necesitan los CSV de Musa en `../../SQL/SQLDeep/cvs`, o en la ruta indicada por la variable `MUSA_CSV_DIR`.

**Documentación:** [docs/curso/README.md](docs/curso/README.md).

---

# Glosario · *Atlas del curso*

> *Un modelo es una hipótesis con forma de función. Una métrica es una pregunta con forma de número.
> Un dato es un testigo: hay que preguntarle **cuándo** vio lo que dice haber visto.*

## La constelación de Musa

Estos son los 85 clientes de Musa proyectados sobre sus dos primeras componentes principales (clase 17). No es una ilustración inventada: cada punto es un cliente real, ubicado con las coordenadas de `artifacts/curso/clientes_pca.csv`.

```text
  PC2 · "ticket del recién llegado"
   ▲
   │                      ▲        ▲▲▲  ▲
   │                    ▲  ▲▲     ▲
   │              ▲ ▲      ▲  ▲                    ▲ A · coleccionistas nuevos de ticket alto
   │                   ▲▲▲         ▲               ● B · leales exploradores
   │                    ▲     ▲                    ○ C · ocasionales de bajo gasto
   │●             ▲      ▲            ▲       ○
   │                                         ○○    ○     ○
   │                  ●           ▲▲ ○        ○
   │             ●  ●       ▲ ●           ○○ ○
   │         ●           ●● ●●  ●○
   │          ●                ●   ○○     ○   ○   ○
   │             ●     ●            ○  ○        ○    ○   ○
   │        ●    ●              ●    ○     ○
   │    ●   ●   ●      ●                ○○    ○
   │        ●          ●                            ○
   │            ●         ●  ●                                     ○
   │                     ●   ●
   │                                                ○
   │
   │      ●
   └────────────────────────────────────────────────────────────────▶ PC1
     ◀── más compromiso (frecuencia, categorías)       menos compromiso ──▶
              (la dirección del eje es arbitraria: el signo de un autovector no tiene significado)
```

Tres regiones, fronteras que se tocan (silueta 0.223) y ninguna relación con la etiqueta comercial del CRM (ARI = 0.002). Todo el curso está en este dibujo: **estructura real, moderada y medida, no imaginada.**

## Mapa del conocimiento

```mermaid
mindmap
  root((ML en .NET con Musa))
    Probabilidad y estadística
      Máxima verosimilitud
      Bootstrap e intervalos
      Correlación y su umbral
      Prueba F
    Álgebra lineal
      Proyección OLS
      Autovectores y PCA
      Número de condición
      Similitud coseno
    Optimización
      Riesgo empírico
      Descenso de gradiente
      SDCA y L-BFGS
      Adam
    Supervisado
      Ridge
      Árboles
      Bosques y boosting
      Logística
    Validación
      Fugas de datos
      Features as-of
      K-Fold y GroupKFold
      Línea base y controles positivos
    No supervisado
      K-Means
      Silueta
      ARI y estabilidad
    Redes
      Retropropagación
      Autograd
      BCE con logits
    Texto
      N-gramas
      TF-IDF
      Jaccard
    Ingeniería .NET
      IDataView
      ONNX y paridad
      PredictionEnginePool
      Training-serving skew
```

## Cómo leer cada entrada

Cada concepto tiene:
- **qué es**, en una frase;
- **su matemática**, cuando la tiene;
- ⟶ **dónde vive** en este repo;
- ✶ **lo que aprendimos en Musa**, cuando hay un hallazgo concreto.

Al final hay una lista de lecturas para profundizar.

---

## I · Probabilidad y estadística: *el arte de no engañarse*

**Esperanza condicional.** Lo mejor que puede predecir un regresor bajo pérdida cuadrática es la media de *y* dado *x*. Todo modelo supervisado es una aproximación a esta función.
```math
f^\star(x) = \mathbb{E}[\,y \mid x\,] = \arg\min_f \; \mathbb{E}\big[(y - f(x))^2\big]
```

**Máxima verosimilitud (MLE).** Consiste en elegir los parámetros que hacen más probables los datos observados. Minimizar una pérdida es, en el fondo, suponer una distribución del ruido: con ruido gaussiano sale el MSE, con ruido de Laplace el MAE, con datos de Bernoulli la log-loss y con conteos la pérdida de Poisson.
```math
\hat\theta = \arg\max_\theta \prod_i p(y_i \mid x_i, \theta) \;\Longleftrightarrow\; \arg\min_\theta \sum_i -\log p(y_i \mid x_i, \theta)
```
⟶ `docs/curso/01-fundamentos.md` (clase 2)

**Media, mediana y asimetría.** La media es sensible a la cola; la mediana no. Una razón media/mediana mucho mayor que 1 delata una cola derecha larga.
✶ El `Total` de Musa tiene media 1597 y mediana 893 (razón 1.79). En `ln(Total)` la distribución es casi simétrica.

**Transformación logarítmica.** Convierte errores absolutos en relativos y colas largas en campanas. Un MAE de 1.1 en escala ln significa "el ticket real suele estar a ×3 o ÷3 de lo predicho".
```math
\text{MAE}_{\ln} = 1.1 \;\Rightarrow\; e^{1.1} \approx 3
```

**Outlier de Tukey.** Es un valor fuera de $`[Q_1 - 1.5\,\mathrm{IQR},\; Q_3 + 1.5\,\mathrm{IQR}]`$. Es una convención, no una verdad: antes de borrar un outlier hay que preguntarse si es un error o es el negocio.
✶ 14 pedidos son "atípicos" en escala lineal y solo 2 en escala log.

**Imputación por la media.** Rellenar los faltantes con la media encoge la varianza exactamente en este factor:
```math
\sigma_{\text{imp}} = \sigma_{\text{obs}}\sqrt{\frac{n_{\text{obs}}-1}{n-1}}
```
✶ Verificado: con 20% de faltantes en `Total`, la desviación pasa de 1999 a 1613.3, tal como predice la fórmula. ⟶ `Modulo2.cs`

**Coeficiente de correlación de Pearson.** Mide la covarianza normalizada, $`r = \operatorname{cov}(x,y)/(\sigma_x\sigma_y)`$. Bajo independencia, $`|r| < 1.96/\sqrt{n}`$ no se distingue de cero.
✶ Con n = 200 el umbral es 0.139, y ninguna feature as-of de Musa lo supera.

**Prueba F (f_regression).** Prueba que la pendiente de *y ~ x* es cero. Ordena las features igual que |r|.
```math
F = \frac{r^2}{1-r^2}\,(n-2), \qquad F_{0.95}(1,198) \approx 3.89
```

**Bootstrap.** Consiste en remuestrear con reemplazo para estimar la variabilidad de cualquier estadístico sin fórmulas cerradas. El intervalo percentil se forma con los cuantiles 2.5% y 97.5% de las réplicas.
✶ El IC de la diferencia "local vs visitante" es [−0.06, 1.01]: contiene el 0, así que la diferencia no es concluyente. ⟶ `Ciencia/Estadistica.cs`

**Comparación pareada.** Compara dos modelos con las *mismas* filas (bootstrap de la diferencia de errores) y así elimina la varianza que comparten.
✶ Para MAE(base) − MAE(ridge) = 0.002, el IC es [−0.20, 0.20]: no hay evidencia de mejora.

**Intervalo de Wilson.** Es un IC para una proporción que se comporta bien con n pequeño o p cerca de 0 o 1, a diferencia del intervalo de Wald.
```math
\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}
```
⟶ `Modulo7.cs`, `Modulo8.cs`

**Hipótesis preregistrada.** Escribir la predicción *antes* del experimento convierte el modelado en una prueba, no en una búsqueda.
✶ La hipótesis registrada en la clase 6 fue "R² ≈ 0", y las clases 11–14 la confirmaron.

**Smearing de Duan.** Corrige el sesgo al deshacer la transformación log: $`\exp(\hat{\mu}_{\ln})`$ estima la *mediana*, no la media.
```math
\hat{\mathbb{E}}[y \mid x] = e^{\hat f(x)} \cdot \frac{1}{n}\sum_i e^{\,r_i}
```
✶ El factor de Musa es 1.833. ⟶ `Modelos/Entrenamiento.cs`

---

## II · Álgebra lineal: *la geometría escondida*

**Mínimos cuadrados ordinarios (OLS).** Es la proyección ortogonal de *y* sobre el espacio columna de *X*. Si *X* está centrada, el intercepto es exactamente la media de *y*.
```math
\hat\beta = (X^\top X)^{-1} X^\top y, \qquad \hat y = \underbrace{X(X^\top X)^{-1}X^\top}_{H\ \text{(matriz sombrero)}}\, y
```
⟶ `Lineal.Ridge` (λ = 0) con eliminación gaussiana con pivoteo, en `Ciencia/Estadistica.cs`

**Colinealidad.** Ocurre cuando unas columnas son (casi) combinación lineal de otras. Los coeficientes dejan de ser interpretables: el efecto se reparte con signos arbitrarios.
✶ `SinHistoria` y `LogTicketPrevio` (sin historia ⇒ ticket previo = 0) dan coeficientes −1.23 y −0.76, con signos contraintuitivos.

**Trampa de las variables ficticias (dummy trap).** Con K columnas one-hot y un intercepto, las columnas suman 1, así que *XᵀX* es singular. OLS necesita quitar una; ridge lo tolera.

**Número de condición κ.** Es la razón entre el autovalor mayor y el menor de *XᵀX/n*. Mide cuánto amplifica la matriz los errores y cuántas iteraciones necesita el descenso de gradiente (del orden de κ).
```math
\kappa(A) = \frac{\lambda_{\max}(A)}{\lambda_{\min}(A)}
```
✶ κ vale 4.1·10³ sin escalar y 1.7·10² estandarizado. El resto se debe a la colinealidad.

**Autovalores y autovectores.** Cumplen $`A v = \lambda v`$: son las direcciones que la matriz solo estira. En una matriz simétrica son reales y ortogonales (teorema espectral).
⟶ `Lineal.EigenSimetrica`, con rotaciones de Jacobi

**Análisis de componentes principales (PCA).** Encuentra los autovectores de la matriz de correlación, que son las direcciones de máxima varianza. La varianza explicada por cada componente es $`\lambda_k / \sum_j \lambda_j`$.
```math
\Sigma = \frac{1}{n-1} Z^\top Z = V \Lambda V^\top, \qquad \text{PC}_k = Z\,v_k
```
✶ Las componentes explican 33.9%, 23.9% y 14.5%; se leen como compromiso, ticket del recién llegado y gusto (obra vs materiales). Verificado contra `ProjectToPrincipalComponents` de ML.NET (|corr| = 1.0000).

**Criterio de Kaiser.** Retener las componentes con λ > 1 sobre la matriz de correlación, es decir, las que explican más que una variable original. En Musa se retienen 3.

**Similitud coseno.** Es el ángulo entre dos vectores, sin importar su longitud. Con vectores normalizados L2 es simplemente el producto punto.
```math
\cos(a,b) = \frac{a \cdot b}{\lVert a\rVert\,\lVert b\rVert}
```
⟶ `BuscadorProductos`, con `TensorPrimitives.Dot` y `TensorPrimitives.Norm` (SIMD)

**Norma L2 y normalización.** $`\lVert x\rVert_2 = \sqrt{\sum x_i^2}`$. Normalizar un vector lo deja en la esfera unitaria, de modo que solo cuenta su dirección.

---

## III · Optimización: *cómo aprende una máquina*

**Riesgo empírico.** Es el promedio de la pérdida sobre los datos de entrenamiento. Aprender es minimizarlo sin que se aleje del riesgo verdadero, que se mide sobre datos no vistos.
```math
\hat R(f) = \frac{1}{n}\sum_{i=1}^{n} \ell\big(f(x_i), y_i\big)
```

**Funciones de pérdida.**
```math
\text{MSE} = \tfrac1n\sum (y-\hat y)^2 \qquad \text{MAE} = \tfrac1n\sum |y-\hat y| \qquad \text{LogLoss} = -\tfrac1n\sum \big[y\log p + (1-y)\log(1-p)\big]
```

**Descenso de gradiente.** Consiste en avanzar en contra del gradiente: $`\theta \leftarrow \theta - \eta\,\nabla_\theta \hat R`$. Su velocidad depende de la geometría (κ), y por eso se escalan las features.

**SDCA (Stochastic Dual Coordinate Ascent).** Optimiza el problema *dual* coordenada a coordenada. Es el entrenador lineal por defecto de ML.NET.
✶ Hallazgo verificado: la `L2Regularization` de SDCA está escalada por n, así que λ = 0.01 equivale aproximadamente a `alpha ≈ 1.6` de scikit-learn. Con más de un hilo no es determinista. ⟶ `Experimentos.cs`

**L-BFGS.** Es un método cuasi-Newton que aproxima la curvatura (el hessiano) con los últimos m gradientes. ML.NET lo usa en `LbfgsLogisticRegression` y `LbfgsPoissonRegression`.

**Adam.** Es un descenso con momento (primer momento *m*) y una escala adaptativa por parámetro (segundo momento *v*), con corrección del sesgo inicial.
```math
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,\quad \theta \leftarrow \theta - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
```
⟶ `Modulo7.cs` (TorchSharp)

**Regularización L2 (ridge).** Penaliza el tamaño de los coeficientes y los encoge hacia cero. Cambia varianza por sesgo, y siempre tiene solución, aunque haya colinealidad.
```math
\hat\beta_\lambda = (X^\top X + \lambda I)^{-1} X^\top y
```

**Camino de regularización.** Es el error de validación en función de λ.
✶ En Musa, el R² sube de −0.095 (λ = 0) a −0.046 (λ = 1000): cuanto más se encoge, mejor. Es la firma matemática de "no hay señal".

**Mínimo local.** Es un punto donde ningún paso pequeño mejora. K-Means y las redes neuronales solo garantizan llegar a uno, por eso importan las semillas y los reinicios.

---

## IV · Aprendizaje supervisado: *apuestas sobre la forma del mundo*

**Sesgo inductivo.** Es la suposición que un algoritmo trae de fábrica: lineal, constante por trozos, suave, local. No hay un algoritmo mejor en abstracto (*no free lunch*).

**Regresión lineal y ridge.** Una apuesta de que la relación es una suma ponderada de las features. Es interpretable solo si "mantener lo demás constante" es posible en los datos.

**Regresión logística.** Modela el logaritmo de las probabilidades (log-odds) como una función lineal de las features. La versión multinomial, *softmax* o *MaxEnt*, generaliza a K clases.
```math
P(y=1 \mid x) = \sigma(w^\top x + b) = \frac{1}{1+e^{-(w^\top x + b)}}, \qquad P(y=k \mid x) = \frac{e^{w_k^\top x}}{\sum_j e^{w_j^\top x}}
```
⟶ `SdcaMaximumEntropy` en `Texto.EntrenarClasificador`

**Árbol de decisión.** Aproxima la función con constantes por trozos alineadas a los ejes. En cada corte elige el umbral que más reduce la impureza (en regresión, la varianza). Es invariante a transformaciones monótonas, así que no necesita escalado.
✶ Un solo árbol en Musa dio R² de 0.46 en train y −0.46 en test: memoriza.

**Bosque aleatorio (bagging).** Promedia árboles entrenados sobre muestras bootstrap y subconjuntos de features. Reduce la **varianza**.

**Gradient boosting.** Suma árboles pequeños, cada uno ajustado a los residuos (el gradiente negativo de la pérdida) de los anteriores. Reduce el **sesgo**.
```math
F_m(x) = F_{m-1}(x) + \nu\, h_m(x), \qquad h_m \approx -\frac{\partial \ell}{\partial F}\Big|_{F_{m-1}}
```
⟶ `FastTree` de ML.NET en `Experimentos.cs`

**Compromiso sesgo-varianza.** El error esperado se descompone en sesgo², varianza y ruido irreducible. Regularizar sube el sesgo y baja la varianza.
```math
\mathbb{E}\big[(y-\hat f)^2\big] = \text{Sesgo}^2 + \text{Var} + \sigma^2
```

**Sobreajuste.** Es la brecha entre la métrica de train y la de test: el modelo aprendió el ruido.
✶ Correlación residuo–predicho = −0.28: las predicciones están demasiado dispersas.

**Bandido multibrazo.** Es el caso mínimo del aprendizaje por refuerzo: elegir entre opciones con recompensa desconocida, equilibrando explorar y explotar (ε-greedy, UCB, muestreo de Thompson). Objetivo: maximizar $`\mathbb{E}[\sum_t \gamma^t r_t]`$.

---

## V · Validación: *la ética del experimento*

**Fuga de datos (data leakage).** Ocurre cuando una feature contiene información que no estaría disponible al momento de predecir. Es el error más caro del ML, porque produce resultados brillantes y falsos.
✶ El experimento de la clase 8 lo muestra: R² = −0.09 (honesto), luego 0.41 (con el ticket medio del cliente, que incluye este pedido) y luego **1.00** (con las líneas del pedido). **Regla: si una feature mejora demasiado, sospecha primero de una fuga y después del genio.**

**Features *as-of*.** Cada fila se calcula desde el instante en que ocurre, viendo solo el pasado. En SQL se usa `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`.
⟶ `Datos/FeaturesPedido.cs` ⇄ `sql/features_pedidos.sql` (200/200 filas coinciden, |Δ| máx. 5·10⁻⁶). Un test prueba que agregar un pedido futuro no cambia ninguna fila pasada.

**Train/test split.** Mide la generalización. Una sola partición es un solo experimento.
✶ Con n = 200, cambiar la semilla mueve el MAE (rango 0.67–1.42) tanto como cambiar de modelo.

**K-Fold y K-Fold repetido.** Cada fila cae en test exactamente una vez; repetirlo con varias semillas promedia el azar de la partición.

**K-Fold estratificado.** Conserva la proporción de clases en cada fold. Es imprescindible con clases desbalanceadas.

**GroupKFold.** Ningún grupo (cliente, cuasi-duplicado) aparece a la vez en train y test. Simula "clientes nuevos".
⟶ `Particiones.GrupoKFold` (con test)

**Partición temporal.** Entrenar con el pasado y evaluar con el futuro. Cada esquema de partición encarna una **hipótesis de producción** distinta.

**Leave-one-out.** Es K-Fold con K = n. Con clases balanceadas puede dar una accuracy *por debajo* del azar: al sacar una fila, su clase queda en minoría en train.

**Línea base.** Es el modelo más tonto que se puede construir: la media o la clase mayoritaria. Ningún resultado tiene sentido sin ella.
✶ En Musa, la media le gana a todos los modelos de ticket (MAE 1.019 frente a 1.039–1.208).

**Control positivo.** Consiste en inyectar una señal conocida y comprobar que el método la detecta. Separa "no hay señal" de "mi código está roto".
✶ Con una verdad lineal gana el ridge (0.413, piso teórico 0.399); con escalones gana el árbol (0.496); en un XOR suave, el MLP llega a 99% frente a 64% de la logística.

**Selección dentro del fold.** Seleccionar features o ajustar escaladores con todo el dataset y después validar es una fuga. El ajuste va *dentro* de cada fold.

**Métricas de regresión.**
```math
R^2 = 1 - \frac{\sum (y-\hat y)^2}{\sum (y-\bar y)^2}
```
R² puede ser negativo: predecir la media de *train* sobre test da $`R^2 = -(\bar y_{tr} - \bar y_{te})^2 / \operatorname{var}_{te}`$ (verificado numéricamente).

**AUC-ROC.** Es la probabilidad de que un positivo al azar reciba más puntaje que un negativo al azar. No depende del umbral ni del desbalance. 0.5 es azar.
✶ Cancelaciones: AUC 0.51. Predecir "nunca se cancela" da 87.5% de accuracy sin aprender nada: con clases desbalanceadas, la accuracy engaña.

**Importancia por permutación (PFI).** Mide cuánto empeora la métrica al barajar una columna. Indica *qué usa* el modelo, no qué *causa* el resultado.
✶ El boosting declara a `Hora` como la feature más importante (F = 0.40, la penúltima): está memorizando ruido.

**Estabilidad de la selección.** Mide con qué frecuencia una feature entra al top-k en remuestreos bootstrap. Si el método no coincide consigo mismo, está eligiendo ruido (en Musa, ninguna supera el 61%).

---

## VI · Aprendizaje no supervisado: *encontrar formas sin que nadie las nombre*

**Clustering.** Consiste en particionar los datos en grupos internamente parecidos. Siempre produce *algo*; la pregunta es si ese algo es real.

**K-Means (algoritmo de Lloyd).** Minimiza la inercia alternando dos pasos: asignar cada punto al centroide más cercano y recalcular cada centroide como la media de sus puntos. Converge de forma monótona a un mínimo local y supone grupos esféricos de tamaño parecido.
```math
J = \sum_{i=1}^{n} \big\lVert x_i - \mu_{c(i)} \big\rVert^2
```
✶ Con varios hilos, ML.NET no es reproducible aunque tenga semilla: se usa `NumberOfThreads = 1`. ⟶ `Ciencia/Clustering.cs`

**Estandarización (z-score) y Min-Max.** Calculan $`z = (x-\mu)/\sigma`$ y $`(x-\min)/(\max-\min)`$. Los parámetros se ajustan **solo con train**.
✶ Trampa de ML.NET: `NormalizeMeanVariance()` usa `fixZero: true` por defecto y **no centra** (da media 0.968). Usa `fixZero: false`.
✶ Sin escalar, `RecenciaDias` aporta el 100% de la varianza y los "segmentos" son tramos de días.

**Silueta.** Compara la distancia media de cada punto a su propio grupo (*a*) con la distancia al grupo vecino más cercano (*b*). Va de −1 a 1.
```math
s_i = \frac{b_i - a_i}{\max(a_i, b_i)}
```
✶ Es máxima en k = 3 (0.223): estructura moderada.

**Índice de Rand ajustado (ARI).** Mide la concordancia entre dos particiones, corregida por azar: 1 es idéntica y 0 es independiente.
✶ Bootstrap: ARI medio 0.55 (estabilidad moderada). Frente al `TipoCliente` del CRM: **0.002**, es decir, ninguna relación. Es el hallazgo de negocio del curso.

**RFM (recencia, frecuencia, monto).** Es el esqueleto clásico de un perfil de cliente. Musa lo extiende con canasta, amplitud de gustos, proporción de obra original y antigüedad.
⟶ `Datos/PerfilCliente.cs`

**DBSCAN, jerárquico, t-SNE y UMAP.** DBSCAN agrupa por densidad (ε, `minPts`) y admite ruido. El jerárquico produce un dendrograma. t-SNE y UMAP preservan vecindarios locales: sirven para *mirar*, no para medir distancias globales.

**Reglas de asociación (co-compra).** Miden qué productos aparecen juntos más de lo que daría el azar.
```math
\text{soporte}(A,B) = P(A \cap B),\quad \text{confianza}(A \Rightarrow B) = P(B \mid A),\quad \text{lift} = \frac{P(A\cap B)}{P(A)\,P(B)}
```
✶ *Acuarela Colibrí* + *Fotografía Patagonia Nocturna* aparecen 6 veces juntas, con lift 6.7. ⟶ `Ciencia/CoCompra.cs`

---

## VII · Redes neuronales: *funciones que se componen*

**Perceptrón multicapa (MLP).** Compone transformaciones afines con no linealidades. Con una capa oculta suficientemente ancha aproxima cualquier función continua (teorema de aproximación universal), pero eso no dice nada de cuántos datos necesita.
```math
\hat y = \sigma\big(W_2\, \text{ReLU}(W_1 x + b_1) + b_2\big)
```
✶ Una red 4→8→1 tiene 4·8 + 8 + 8·1 + 1 = **49 parámetros** (verificado con `parameters()`).

**ReLU y unidades muertas.** $`\text{ReLU}(z) = \max(0, z)`$. Si una neurona queda siempre en la zona negativa, su gradiente es cero para siempre. Por eso las redes profundas y angostas entrenan peor.

**Retropropagación.** Es la regla de la cadena aplicada de la salida hacia la entrada.
```math
\delta_2 = \hat y - y,\quad \frac{\partial L}{\partial W_2} = \delta_2 h^\top,\quad \delta_1 = (W_2^\top \delta_2) \odot \text{ReLU}'(z_1),\quad \frac{\partial L}{\partial W_1} = \delta_1 x^\top
```

**Autograd.** El framework registra el grafo de operaciones y aplica en orden inverso el producto vector-jacobiano de cada una. En TorchSharp es `l.backward()`.

**BCE con logits.** Fusiona sigmoide y entropía cruzada en una forma numéricamente estable, sin calcular `log(0)`.
```math
\ell(z, y) = \max(z, 0) - z\,y + \log\big(1 + e^{-|z|}\big)
```

**Mini-lote y época.** Un mini-lote es la muestra pequeña con la que se estima el gradiente en cada paso; una época es una pasada completa sobre los datos.

**Lección central.** El 57% del curso original venía de etiquetas aleatorias, donde el techo es ≈ 50%: era ruido de muestreo. **Ninguna red crea señal donde no la hay.**

---

## VIII · Texto: *convertir palabras en geometría*

**Normalización de texto.** Pasar a minúsculas, quitar la puntuación (incluidos `¡` y `¿`) y unificar espacios, *conservando* las tildes y la ñ.
⟶ `Texto.Limpiar`

**Palabras vacías (stopwords).** Son las palabras demasiado frecuentes para distinguir documentos: "el", "de", "con".

**Bolsa de palabras y n-gramas.** Un documento se representa como un vector de conteos de secuencias de *n* palabras, o de *n* caracteres. Los n-gramas de caracteres toleran plurales, tildes y errores de tipeo ("oleo" encuentra "Óleo").

**TF-IDF.** Pondera cada término por su frecuencia en el documento y su rareza en el corpus.
```math
\text{tfidf}(t, d) = \text{tf}(t,d)\cdot \log\frac{N}{\text{df}(t)}
```
⟶ `FeaturizeText` de ML.NET (palabras 1–2 + caracteres 1–3, normalizado L2)

**Índice de Jaccard.** Mide el solapamiento entre dos conjuntos de tokens. Se usa para detectar cuasi-duplicados, agrupándolos con union-find.
```math
J(A,B) = \frac{|A\cap B|}{|A\cup B|}
```
✶ El único par cuasi-duplicado *cruza categorías*: una acuarela (Pintura) y un bloc de acuarela (Materiales).

**Ablación.** Consiste en quitar una parte del input y medir cuánto empeora el modelo.
✶ Con nombre + descripción acierta 67%; solo con la descripción, 51%; la línea base, 21%. El nombre a veces "lee la etiqueta".

**Análisis de errores.** Consiste en mirar los fallos uno por uno.
✶ Los 4 libros fallan todos, porque ningún libro comparte vocabulario con otro. El techo lo pone la cantidad de datos, no el algoritmo.

**Límite léxico y embeddings.** Un modelo léxico no sabe que el bronce es un metal. Los *embeddings* densos (`IEmbeddingGenerator` de Microsoft.Extensions.AI) ubican el significado en un espacio continuo. Es el siguiente paso natural.

**Similar vs co-comprado.** "Se parece" (contenido) y "se compra junto" (comportamiento) son preguntas distintas; un recomendador real combina ambas.

---

## IX · Ingeniería de ML en .NET: *del experimento al servicio*

**`MLContext`.** Es el punto de entrada de ML.NET: catálogos de transformaciones y entrenadores, con una semilla para la reproducibilidad.

**`IDataView`.** Es la tabla perezosa, columnar e inmutable de ML.NET. Las transformaciones se encadenan sin copiar datos.

**Estimador y transformador.** `IEstimator.Fit(datos)` produce un `ITransformer`; `Transform` lo aplica. Un *pipeline* encadena estimadores con `Append`.

**One-hot encoding.** Convierte una categórica en K columnas binarias. En ML.NET es `Transforms.Categorical.OneHotEncoding`.

**Codificación cíclica.** El mes se codifica como $`(\sin\frac{2\pi m}{12}, \cos\frac{2\pi m}{12})`$, de modo que diciembre y enero quedan vecinos.

**ONNX.** Es un formato abierto de grafos de cómputo. ML.NET lo exporta con `ml.Model.ConvertToOnnx` y ONNX Runtime lo ejecuta en cualquier plataforma.
✶ Paridad entre ML.NET y ONNX: max |Δ| = **4.8·10⁻⁷** en los 200 pedidos. ⟶ `TicketOnnx` en `Modelos/Entrenamiento.cs`

**`OrtValue` e `InferenceSession`.** Son la API moderna de tensores de ONNX Runtime. `InferenceSession` es thread-safe y cara de crear, así que se registra como singleton.

**Validación del contrato.** Si el grafo ONNX pide una entrada que el tipo C# no tiene, el sistema falla al arrancar, no en producción.

**`PredictionEnginePool`.** `PredictionEngine` no es thread-safe. El pool de Microsoft.Extensions.ML lo resuelve y además recarga el `.zip` si cambia en disco.

**Desfase entre entrenamiento y servicio (training-serving skew).** Ocurre cuando las features se calculan de forma distinta al entrenar y al servir. Se evita con una sola conversión (`TicketSolicitud.APedidoFila`), verificada por un test.

**Manifiesto del modelo.** Registra las métricas de CV, la línea base, `SuperaLineaBase`, la paridad ONNX, los perfiles y los hashes SHA-256 de los datos de entrenamiento. Es la "ficha técnica" que hace auditable un modelo.

**Honestidad en la API.** Si el modelo no supera la línea base, cada respuesta lo dice. Servir un modelo que no le gana a la media sin avisarlo es deuda técnica disfrazada de producto.

**Health checks y ProblemDetails.** `/health/live` indica que el proceso está vivo y `/health/ready` que los artefactos están presentes. Los errores de validación devuelven 400 en el formato RFC 9457.

**SIMD y `TensorPrimitives`.** Operaciones vectoriales (`Dot`, `Norm`) sobre `Span<float>` que usan las instrucciones de la CPU (NEON en Apple Silicon y AVX en x64).

**Determinismo.** Semilla + `NumberOfThreads = 1` + datos versionados con hash. Sin determinismo no hay ciencia: no se puede distinguir un cambio de un azar.

**Interop nativo.** En macOS arm64, `NativeLibrary.Load` precarga el `libomp` que trae TorchSharp, sin instalar nada en el sistema.

**Calidad de datos como resultado.** Las 10 reglas de integridad son llaves foráneas, unicidad, dominios y totales.
✶ 31 pedidos tienen fecha anterior al registro del cliente. Un hallazgo de calidad es un resultado, no un estorbo.

---

## Para profundizar

| Tema | Lectura |
|---|---|
| Fundamentos estadísticos del ML | Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning* |
| Visión probabilística | Bishop, *Pattern Recognition and Machine Learning*; Murphy, *Probabilistic Machine Learning* |
| Álgebra lineal | Strang, *Linear Algebra and Learning from Data* |
| Optimización | Boyd y Vandenberghe, *Convex Optimization*; Nocedal y Wright, *Numerical Optimization* |
| Bootstrap e incertidumbre | Efron y Tibshirani, *An Introduction to the Bootstrap* |
| Redes neuronales | Goodfellow, Bengio, Courville, *Deep Learning*; Prince, *Understanding Deep Learning* |
| Texto | Jurafsky y Martin, *Speech and Language Processing* |
| Validación y fugas | Kaufman et al., *Leakage in Data Mining* (2012) |
| Ingeniería de ML | Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (2015) |
| ML.NET y ONNX | learn.microsoft.com/dotnet/machine-learning · onnxruntime.ai/docs |

```text
   dato ──▶ pregunta ──▶ línea base ──▶ control positivo ──▶ medición honesta ──▶ incertidumbre ──▶ decisión
```

> *La ciencia es la parte del método que no cambia cuando cambian los datos.*
