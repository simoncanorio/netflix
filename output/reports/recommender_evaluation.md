# Evaluación Offline sobre USUARIOS HUMANOS REALES DE MOVIELENS (Zero-Leakage @ K=10)

* **Datos Humanos Independientes:** `400` usuarios reales del dataset público **MovieLens (GroupLens)** cruzados por `imdbId` (`tconst`) sobre `8,042` títulos candidatos.
* **Partición Temporal Estricta Sin Fuga:** Para cada usuario humano se ocultó cronológicamente su última película calificada con $\ge 4.0$ estrellas **antes** de entrenar la factorización matricial colaborativa (`SVD 64d`), garantizando **0% de circularidad**.

## Resultados Auditados sobre Logs Humanos Reales

| Arquitectura Evaluada | Recall@10 (Hit Rate) | NDCG@10 (Ranking) | Diversidad Intra-Lista | Cobertura de Catálogo |
| :--- | :---: | :---: | :---: | :---: |
| **1. Baseline: Popularidad Global Pura** | 2.75% | 0.0163 | 71.9% | 0.16% |
| **2. Baseline: Contenido Simple (Solo Géneros)** | 0.5% | 0.0018 | 6.5% | 12.88% |
| **3. Intermedio: Dual TF-IDF + SVD Contenido + Grafo Actores** | 3.75% | 0.0248 | 24.2% | 19.05% |
| **4. Propuesto v9: Híbrido Colaborativo MovieLens + NLP + Grafo** | **4.75%** | **0.026** | **37.7%** | **19.06%** |
