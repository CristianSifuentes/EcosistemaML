using Microsoft.ML;
using Microsoft.ML.Data;
using Musa.ML.Ciencia;
using Musa.ML.Datos;
using Musa.ML.Modelos;
using static Musa.ML.Curso.Contexto;

namespace Musa.ML.Curso.Clases;

/// <summary>Módulo 8 · NLP sobre el catálogo de Musa (clase 20): clasificar la categoría por el texto y buscar productos.</summary>
public static class Modulo8
{
    private static int Aciertos(IReadOnlyList<ProductoTexto> d, int[] tr, int[] te, List<(string Real, string Pred, string Texto)>? errores = null)
    {
        var ml = new MLContext(seed: 42);
        var m = Texto.EntrenarClasificador(ml, tr.Select(i => d[i]));
        var pred = m.Transform(ml.Data.LoadFromEnumerable(te.Select(i => d[i]))).GetColumn<string>("PredictedLabel").ToArray();
        int k = 0;
        for (int j = 0; j < te.Length; j++)
            if (pred[j] == d[te[j]].Categoria) k++;
            else errores?.Add((d[te[j]].Categoria, pred[j], d[te[j]].Texto));
        return k;
    }

    private static void Reporte(string nombre, int k, int n)
    {
        var (lo, hi) = Est.Wilson(k, n);
        Console.WriteLine($"  {nombre,-62} acc={k,2}/{n} = {(double)k / n,4:P0}  IC95 Wilson [{lo:P0}, {hi:P0}]");
    }

    public static void Clase20(Contexto ctx)
    {
        var corpus = Texto.Corpus(ctx.Musa);
        var docs = corpus.Select(c => c.Doc).ToList();

        Titulo($"Corpus: {docs.Count} productos, documento = nombre + descripción");
        foreach (var d in docs.Take(3)) Console.WriteLine($"  «{d.Texto}» → «{Texto.Limpiar(d.Texto)}»  [{d.Categoria}]");
        Console.Write(Grafico.Barras(docs.GroupBy(d => d.Categoria).OrderByDescending(g => g.Count()).Select(g => (g.Key, (double)g.Count())), formato: "F0"));
        Console.WriteLine($"  textos únicos: {docs.Select(d => d.Texto).Distinct().Count()}/{docs.Count}  ·  línea base (clase mayoritaria) = {docs.GroupBy(d => d.Categoria).Max(g => g.Count())}/{docs.Count} = {docs.GroupBy(d => d.Categoria).Max(g => g.Count()) / (double)docs.Count:P0}");

        Titulo("Términos más frecuentes por categoría (la 'nube de palabras' en barras)");
        foreach (var g in docs.GroupBy(d => d.Categoria).OrderBy(g => g.Key))
            Console.WriteLine($"  {g.Key,-22} " + string.Join("  ", g.SelectMany(d => Texto.Tokens(d.Texto)).GroupBy(t => t)
                .OrderByDescending(t => t.Count()).ThenBy(t => t.Key).Take(6).Select(t => $"{t.Key}({t.Count()})")));

        Titulo("Cuasi-duplicados (Jaccard ≥ 0.3 sobre palabras con contenido)");
        var textos = docs.Select(d => d.Texto).ToArray();
        var grupos = Texto.GruposCuasiDuplicados(textos, 0.3);
        foreach (var g in Enumerable.Range(0, textos.Length).GroupBy(i => grupos[i]).Where(g => g.Count() > 1))
            Console.WriteLine("  · " + string.Join("  ≈  ", g.Select(i => $"«{textos[i]}» [{docs[i].Categoria}]")));
        Console.WriteLine($"  {textos.Length} textos → {grupos.Distinct().Count()} grupos");

        Titulo("Clasificador de categoría (FeaturizeText + SDCA MaxEnt): protocolos y ablación");
        var errores = new List<(string Real, string Pred, string Texto)>();
        int n = docs.Count;
        Reporte("A. nombre + descripción, leave-one-out", Enumerable.Range(0, n).Sum(i => Aciertos(docs, Enumerable.Range(0, n).Where(j => j != i).ToArray(), [i], errores)), n);
        Reporte("B. nombre + descripción, GroupKFold por cuasi-duplicados",
                Particiones.GrupoKFold(grupos, 5, 42).Sum(s => Aciertos(docs, s.Train, s.Test)), n);
        var soloDesc = corpus.Select(c => new ProductoTexto { Texto = c.Producto.Descripcion, Categoria = c.Doc.Categoria }).ToList();
        Reporte("C. SOLO descripción (sin el nombre), leave-one-out", Enumerable.Range(0, n).Sum(i => Aciertos(soloDesc, Enumerable.Range(0, n).Where(j => j != i).ToArray(), [i])), n);
        Nota("Ablación: muchos nombres empiezan con la categoría ('Fotografía …', 'Lámina …', 'Serigrafía …'). Si A ≫ C, el modelo lee la etiqueta en el nombre, no 'entiende' el producto.");
        Console.WriteLine("  Errores de A (real → predicho):");
        foreach (var (real, pred, texto) in errores) Console.WriteLine($"    {real,-22} → {pred,-22} «{texto}»");
        Nota("Leer los errores uno por uno es análisis de errores: ¿son ambiguos de verdad (un 'Set de Platos' es cerámica o materiales)? ¿falta vocabulario?");

        Titulo("Búsqueda semántico-léxica del catálogo (vectores FeaturizeText + coseno con TensorPrimitives)");
        var buscador = new BuscadorProductos(ctx.Musa);
        foreach (var q in new[] { "acuarela pequeña enmarcada", "oleo grande firmado", "escultura de metal", "libro de frida", "regalo para un pintor" })
        {
            var r = buscador.Buscar(q, 3);
            Console.WriteLine($"  «{q}» → " + string.Join("  |  ", r.Select(x => $"{x.Producto.Nombre} ({x.Similitud:F2})")));
        }
        Nota("'oleo' sin tilde encuentra 'Óleo': los n-gramas de caracteres toleran variaciones de escritura.");
        Nota("Fronteras del método léxico: 'escultura de metal' no prioriza bronce/hierro (la palabra 'metal' no aparece en el catálogo) y");
        Nota("'regalo para un pintor' acierta con los pinceles por casualidad morfológica (n-grama 'pin'), no porque entienda 'regalo'.");
        Nota("Para significado (sinónimos, intención) hacen falta embeddings: IEmbeddingGenerator de Microsoft.Extensions.AI + modelo ONNX local o Azure OpenAI.");

        Titulo("Productos similares a «Acuarela Colibrí» (para 'te puede interesar')");
        var colibri = ctx.Musa.Productos.First(p => p.Nombre.Contains("Colibrí"));
        foreach (var (prod, cat, sim) in buscador.Similares(colibri.ProductoID, 4)) Console.WriteLine($"  {sim:F2}  {prod.Nombre}  [{cat}]");
        var co = new CoCompra(ctx.Musa).SeCompranCon(colibri.ProductoID, minimoJuntos: 1, k: 4);
        Console.WriteLine("  vs. lo que REALMENTE se compra junto (co-compra, lift):");
        foreach (var (prod, juntos, conf, lift) in co) Console.WriteLine($"  lift={lift,4:F1} juntos={juntos}  {prod.Nombre}");
        Nota("Similitud de contenido ('se parece') y co-compra ('se compra junto') responden preguntas distintas; un recomendador real combina ambas.");
    }
}
