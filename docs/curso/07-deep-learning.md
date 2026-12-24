# Módulo 7 · Redes neuronales con TorchSharp (clase 19)

**La idea del curso.** Una red `Linear(4→8) → ReLU → Linear(8→1) → Sigmoid`, con BCELoss, Adam y mini-lotes, aplicada a un dataset sintético de 100 muestras **con etiquetas aleatorias**. Accuracy del 57%, más un slider de profundidad.

**El mismo bucle en C#** (`Clases/Modulo7.cs`):

```csharp
opt.zero_grad();                                     // 1. limpiar gradientes
var l = perdida.forward(modelo.forward(Xb), Yb);     // 2-3. forward + pérdida
l.backward();                                        // 4. autograd: regla de la cadena hacia atrás
opt.step();                                          // 5. Adam: θ ← θ − η·m̂/(√v̂ + ε)
```

**La matemática.**
- **Retropropagación.** Con `δ₂ = ŷ − y`, `∂L/∂W₂ = δ₂hᵀ`, `δ₁ = (W₂ᵀδ₂) ⊙ ReLU'(z₁)` y `∂L/∂W₁ = δ₁xᵀ`. Autograd aplica en orden inverso el producto vector-jacobiano de cada operación.
- **BCEWithLogits** en lugar de Sigmoid + BCE: `max(z,0) − z·y + log(1 + e^{−|z|})`. Es la misma pérdida sin calcular `log(σ(z))` por separado, así que evita `log(0)` cuando |z| es grande.
- **Parámetros**: 4·8 + 8 + 8·1 + 1 = 49 (verificado con `parameters().Sum(numel)`).

**Resultados** (`dotnet run -- 19`):

*Control positivo* (n = 400): `y = 1[x₁·x₂ + 0.3·x₃ > 0]`, una interacción que ninguna frontera lineal puede representar.

| modelo | accuracy (IC 95% Wilson) | AUC |
|---|---|---|
| clase mayoritaria | 0.51 | — |
| logística (ML.NET L-BFGS) | 0.64 [0.54, 0.73] | 0.754 |
| **MLP 4→16→1** | **0.99 [0.95, 1.00]** | **1.000** |

Aquí la red *debe* ganar; si no gana, el error está en el código. El 57% del curso venía de etiquetas aleatorias: no hay nada que aprender y el techo es ≈ 50%. Ese 57% es ruido de muestreo, no aprendizaje.

*Profundidad* (5-fold CV estratificado, 4 neuronas por capa): 1 capa da 0.935, 2 capas 0.975, 3 capas 0.960, 4 capas 0.948 y 5 capas 0.950. Más profundidad no significa más precisión: con capas angostas de ReLU, las unidades pueden "morir" y la optimización se complica.

*Datos reales*: ¿la historia del cliente anticipa que un pedido se cancele (25 de 200)? La AUC *out-of-fold* de la logística es **0.51** [0.39, 0.63] y la del MLP 0.40 [0.30, 0.50]. Es azar. **Ninguna red crea señal donde no la hay.** Con clases desbalanceadas, la accuracy engaña: predecir "nunca se cancela" da 87.5% sin aprender nada. Por eso usamos AUC.

**Detalle de plataforma.** En macOS arm64, el `libtorch_cpu.dylib` de TorchSharp-cpu 0.107 enlaza `libomp` por la ruta absoluta de Homebrew. El paquete trae su propio `libomp` con ese mismo nombre de instalación, y el constructor estático de `Modulo7` lo precarga con `NativeLibrary.Load`, de modo que dyld lo reutiliza sin instalar nada.

**Cuándo usar TorchSharp vs ONNX.** TorchSharp para entrenar redes en .NET; ONNX Runtime para *ejecutarlas* donde sea (la clase 18 hace el mismo recorrido con ML.NET → `Microsoft.ML.OnnxConverter` → ONNX Runtime, con paridad verificada). Con datos tabulares pequeños como los de este curso, una red casi nunca es la herramienta adecuada.
