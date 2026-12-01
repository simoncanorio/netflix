# Evaluación Cuantitativa Offline SIN CIRCULARIDAD (Zero-Leakage @ K=10)

* **Protocolo Riguroso Anti-Circularidad:** `200` sesiones orgánicas independientes sobre `19,335` títulos relevantes (`numVotes >= 5,000`), construidas tomando obras de un mismo protagonista pero **borrando al 100% el nombre de ese protagonista del historial entregado a los modelos**.
* **Por qué elimina toda fuga de datos:** No se usó TF-IDF para construir el examen, y el actor que une el *ground-truth* está **oculto**. El modelo híbrido solo logra recuperar la película faltante gracias a la **propagación 2-Hop en el Grafo de Co-Estrellas + País + Época + Embeddings SVD**.

## Resultados Auditados (Sin Fuga de Datos)

| Arquitectura Evaluada | Recall@10 (Hit Rate) | NDCG@10 (Ranking) | Diversidad Intra-Lista | Cobertura de Catálogo |
| :--- | :---: | :---: | :---: | :---: |
| **1. Baseline: Popularidad Global Pura** | 0.0% | 0.0 | 69.1% | 0.06% |
| **2. Baseline: Contenido Simple (Solo Géneros)** | 0.5% | 0.0016 | 8.9% | 4.43% |
| **3. Propuesto: Híbrido Dual TF-IDF + SVD + Grafo 2-Hop** | **3.0%** | **0.0194** | **22.9%** | **7.95%** |
