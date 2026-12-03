# 🧠 Arquitectura Matemática, Pipeline ML y Métricas Auditadas de Todos los Modelos (`v10.0`)

Este documento técnico detalla **con profundidad de Ciencia de Datos Senior** el funcionamiento interno, la formulación matemática, la prevención de fuga de información (*Data Leakage*), el tratamiento de valores atípicos, las curvas **Precision-Recall (`PR-AUC`)** y el contraste empírico contra la realidad de **todos los modelos de Inteligencia Artificial y Machine Learning** que componen la plataforma:

1. **PARTE I — Sistema Recomendador Híbrido de Películas y Series al Usuario (`src/stage5_recommender.py`):** Cómo recomienda contenido transfronterizo en `< 5 ms`, cómo fusiona **Filtrado Colaborativo Real (`MovieLens`) + NLP + Grafo de Co-Actuación + Contextual Bandit `UCB1`**, y cuáles son todas sus métricas offline (`Recall@K`, `NDCG@K`, `MAP / PR-AUC`, `Diversidad` y `Cobertura`).
2. **PARTE II — Pipeline Dual de Machine Learning y Motor de Recomendación de Inversión por País (`src/investment_ml_model.py`):**
   * **Modelo 1 (Clasificación Supervisada de Éxito — `XGBoost`):** Estima ex-ante $\hat{P}(\text{Éxito}_i = 1 \mid X_i)$.
   * **Modelo 2 (Clasificación Supervisada de Internacionalización — `LightGBM`):** Estima ex-ante $\hat{P}(\text{Internacional}_i = 1 \mid X_i)$.
   * **Motor 3 (Ranking de Recomendación de Inversión por País + Causalidad `CEM` + Optimizador `CAPEX`):** Combina ambas probabilidades calibradas con el riesgo de cartera, costos reales de producción en USD constantes de 2024 (TMDB/CPI), escala digital (ITU) y restricciones geopolíticas para decidir **dónde invertir**, contrastado directamente contra los resultados reales del conjunto reservado **`Test (15%)`**.

---

## Mapa General de Modelos en el Sistema

```mermaid
flowchart TD
    subgraph DATA["Fuentes Auditadas Sin Explosión 1:1 (132.887 Obras + 99,14% Directores Reales)"]
        D1["IMDb Basics, Ratings, Crew & Principals"]
        D2["IMDb title.akas (País Productor Desambiguado, 0% XWW)"]
        D3["Netflix Top 10 Oficial (Horas & Semanas)"]
        D4["TMDB API (Costos USD 2024 CPI & Sinopsis) + ITU Internet"]
        D5["MovieLens GroupLens (Calificaciones de Usuarios Humanos Reales)"]
    end

    subgraph B2C["PARTE I: Motor Recomendador de Contenido al Usuario (B2C)"]
        R1["Dual TF-IDF L2 (Meta 30k + Sinopsis 12k) + SVD Semántico 96d"]
        R2["Filtrado Colaborativo Humano MovieLens (SVD 64d Sin Fuga)"]
        R3["Grafo Bipartito de 66.030 Actores (Propagación 1-Hop y 2-Hop)"]
        R4["Fusión Normalizada + Diversificación MMR + Bandit UCB1"]
        R1 & R2 & R3 --> R4
    end

    subgraph B2B["PARTE II: Pipeline ML de Inversión Audiovisual por País (B2B — Split 70/15/15)"]
        P0["ColumnTransformer & Pipeline Ajustados SOLO en Train (70%)<br/>Limpieza de Errores + Winsorización IQR + log1p + RobustScaler + OHE"]
        M1["Modelo 1: Predicción de Éxito Ex-Ante<br/>Campeón: XGBoost (PR-AUC Test = 0.5050 | ROC-AUC = 0.8371)"]
        M2["Modelo 2: Predicción de Internacionalización Ex-Ante<br/>Campeón: LightGBM (PR-AUC Test = 0.8137 | ROC-AUC = 0.8745)"]
        M3["Motor 3: Score Esperado Ajustado por Riesgo y Costo<br/>P(Éxito) × P(Internacional) + Costos CPI-2024 + Filtro Regulatorio<br/>Contraste vs. Realidad en Test: Spearman ρ = 0.794"]
        P0 --> M1 & M2
        M1 & M2 --> M3
    end

    DATA --> B2C
    DATA --> B2B
```

---

# PARTE I: ¿Cómo Funciona el Recomendador de Películas y Series y Cuáles son sus Métricas?

El motor recomendador ([src/stage5_recommender.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/stage5_recommender.py) + [src/actor_graph.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/actor_graph.py)) indexa **`66.676` películas y series** con al menos 500 votos verificados y resuelve cada consulta personalizada en **menos de `5 milisegundos`** gracias a cachés binarias pre-computadas e índices invertidos `O(1)`.

## 1. Los 4 Sub-Modelos que Componen el Recomendador Híbrido

### 1.1. Doble Espacio Vectorial TF-IDF L2 sin Sesgo de Cobertura (`meta_tfidf` + `syn_tfidf`)
En un catálogo real, solo una fracción de los títulos posee sinopsis extensas en español cacheadas desde TMDB (`1.370` títulos), mientras que las **`66.676` obras** poseen metadatos estructurados completos. Si se concatenaran ambos textos en un único `TfidfVectorizer`, la normalización $\ell_2$ penalizaría sistemáticamente los pesos de género/elenco en las obras con sinopsis larga o sesgaría la recuperación. Para evitarlo se construyen **dos sub-espacios ortogonales con norma unitaria exacta ($\|v\|_2 = 1$)**:

* **Sub-espacio A (`meta_tfidf` $\in \mathbb{R}^{66.676 \times 30.000}$, cobertura `100%`):** Representa cada título mediante bigramas (`ngram_range=(1,2)`) con frecuencia sublineal ($\text{tf}' = 1 + \ln(\text{tf})$) sobre géneros ponderados ($\times 2$), tipo de formato (`movie`, `tvSeries`, `tvMiniSeries`), país productor (`orig_KR`, `orig_AR`, etc.), década, escala de duración, elenco principal y **directores reales (`99,14%` de cobertura desde `title.crew`)**.
* **Sub-espacio B (`syn_tfidf` $\in \mathbb{R}^{66.676 \times 12.000}$):** Vectoriza las sinopsis narrativas eliminando *stopwords* bilingües (español + inglés). Solo interviene como bonus semántico cuando tanto la semilla como el candidato poseen sinopsis, sin castigar jamás a las joyas internacionales del *long-tail*.

### 1.2. Embeddings Conceptuales Latentes (`TruncatedSVD` / LSA de `96` dimensiones)
Sobre `meta_tfidf` se aplica Descomposición en Valores Singulares Truncada:
$$M_{\text{meta}} \approx U_{96} \Sigma_{96} V_{96}^\top, \qquad E_{\text{LSA}} = \text{normalize}_{\ell_2}(U_{96}\Sigma_{96}) \in \mathbb{R}^{66.676 \times 96}$$
Esto proyecta el catálogo en un espacio denso continuo donde títulos que comparten escuela cinematográfica, época y constelaciones de directores/géneros quedan próximos aunque no coincidan palabra por palabra.

### 1.3. Filtrado Colaborativo sobre Usuarios Humanos Reales (`MovieLens SVD 64d`)
Un recomendador basado solo en contenido sufre de *sobre-especialización* (solo sugiere películas con las mismas etiquetas). Para capturar patrones latentes de consumo humano real (*"quienes amaron Parásitos también amaron Relatos Salvajes y Oldboy"*):
1. Cruzamos las calificaciones explícitas de usuarios reales de **GroupLens MovieLens** con nuestro catálogo IMDb vía `links.csv` (`imdbId` $\leftrightarrow$ `tconst`), obteniendo **`8.042` películas** con huella colaborativa densa.
2. **Partición Temporal Estricta Anti-Fuga:** Para cada usuario humano con $\ge 6$ favoritos ($\text{rating} \ge 4.0$), ordenamos sus calificaciones por `timestamp` real y **separamos su última película favorita al conjunto de prueba ANTES de construir la matriz de entrenamiento**.
3. Centramos las calificaciones de entrenamiento por la media histórica de cada usuario ($\tilde{R}_{u,i} = R_{u,i} - \bar{R}_u$) en una matriz dispersa `CSR` y factorizamos los vectores de ítems con `TruncatedSVD(n_components=64)`, obteniendo $E_{\text{CF}} \in \mathbb{R}^{66.676 \times 64}$ normalizados en $\ell_2$.

### 1.4. Grafo Bipartito de Co-Actuación (`66.030` Actores, `246.350` Conexiones)
Construimos el grafo no dirigido ponderado $G = (V, E, w)$ donde dos actores $a_i, a_j \in V$ comparten una arista si co-protagonizaron obras juntos, ponderada por calidad Bayesiana. Dado el vector de afinidad de actores del usuario $u(a)$, el motor propaga afinidad a **co-estrellas a 2 saltos (`2-Hop`)** con factor de decaimiento $\gamma = 0.38$:
$$\text{Score}_{\text{2-Hop}}(b) = \sum_{a \in \mathcal{N}_1(\text{user})} u(a) \cdot \gamma \cdot \frac{w(a, b)}{\max_{c} w(a, c)}$$
La recuperación de títulos asociados se ejecuta en tiempo constante **`O(1)`** mediante el diccionario invertido pre-indexado `actor_to_row_indices`.

---

## 2. Ecuación de Ranking Online, Diversificación `MMR` y Bandit `UCB1`

Cuando un usuario navega la plataforma (`recommend_by_profile`), ambos vectores de similitud (contenido y colaborativo) se normalizan por su máximo individual ($\tilde{s} = s / \max(s)$) para igualar escalas de varianza y se combinan en el puntaje maestro:
$$\text{Score}(u, i) = 0.36\,\tilde{s}_{\text{contenido}}(u,i) + 0.26\,\frac{\text{Bayes}_i}{10} + 0.16\,\text{Boost}_{\text{GrafoActores}}(u,i) + 0.14\,\tilde{s}_{\text{CF-MovieLens}}(u,i) + 0.04\,\min\!\left(\frac{\text{Regiones}_i}{15}, 1\right) + \text{Bonus}_{\text{Top10}} - \text{Penalización}_{\text{Dislike}}(u,i)$$

* **Re-Ranking por Relevancia Marginal Máxima (`MMR`, $\lambda = 0.78$):** En lugar de devolver 10 secuelas casi idénticas, selecciona iterativamente el ítem que maximiza relevancia menos redundancia coseno respecto a los ítems ya elegidos en el carrusel:
  $$\text{MMR}(i) = \lambda\,\hat{S}(u,i) - (1 - \lambda)\max_{j \in S_{\text{elegidos}}} \cos(E_{\text{LSA}}[i], E_{\text{LSA}}[j])$$
* **Contextual Multi-Armed Bandit (`UCB1`) con CTR Empírico Real:** Un `IntersectionObserver` en el navegador registra las impresiones reales en pantalla (`pulls`) y los clics/reproducciones (`rewards`) para elegir la variante estética de póster que maximiza:
  $$\text{UCB1}(k) = \frac{\text{rewards}_k}{\text{pulls}_k} + \sqrt{\frac{2 \ln(\sum_j \text{pulls}_j)}{\text{pulls}_k}}$$

---

## 3. Métricas Auditadas del Recomendador (`400` Usuarios Humanos Reales de MovieLens)

Evaluado en [src/evaluate_recommender.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/evaluate_recommender.py) bajo protocolo **Zero-Leakage Temporal Leave-One-Out** sobre **`400` usuarios reales** frente a un catálogo candidato de **`8.042` películas** (acertar al azar en el `Top 10` equivale a $10 / 8.042 = 0,124\%$):

| Arquitectura Evaluada | `Recall@10` (Hit Rate) | `NDCG@10` (Calidad de Orden) | `MAP / PR-AUC` Global | `Recall@50` | `Recall@100` | Diversidad Intra-Lista (`ILD`) | Cobertura de Catálogo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline: Solo Géneros** | 0,50% | 0,0018 | 0,00357 | 3,25% | 6,00% | 6,5% | 12,88% |
| **2. Baseline: Popularidad Global Pura** | 2,75% | 0,0163 | 0,01832 | 8,50% | 14,50% | 71,9% | 0,16% *(sesgo extremo)* |
| **3. Intermedio: Contenido Dual TF-IDF + SVD + Grafo 2-Hop** | 3,75% | 0,0248 | 0,02488 | 8,50% | 12,00% | 24,2% | 19,05% |
| **4. Campeón v9: Híbrido CF MovieLens + NLP + SVD + Grafo** | **4,75%** | **0,0260** | **0,02589** | **13,00%** | **21,00%** | **37,7%** | **19,06%** |

### Interpretación clave de las métricas del Recomendador:
* **`9,5x` más `Recall@10` y `14,4x` más `NDCG@10`** que un recomendador tradicional basado en géneros, y **`38,3x` por encima del azar puro**.
* **Supera en `+73%` a Popularidad Global en `Recall@10`** (`4,75%` vs `2,75%`), mientras evita la trampa de popularidad: Popularidad recomienda siempre las mismas ~13 películas a todo el mundo (`0,16%` de cobertura), mientras nuestro Híbrido logra **`19,06%` de cobertura (`119 veces` más descubrimiento de catálogo)**.
* En ventanas amplias de exploración (`Recall@100`), el Híbrido recupera el **`21,00%`** de las películas exactas que cada persona real vio después en su vida real (frente a `12,00%` sin Filtrado Colaborativo).

![Curva PR-AUC Recomendador Usuarios](output/figures/9_curva_pr_auc_recomendador_usuarios.png)

---

# PARTE II: Pipeline de Machine Learning que Toma las Películas y Recomienda DÓNDE INVERTIR

Implementado íntegramente en [src/investment_ml_model.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/investment_ml_model.py) y expuesto en `/api/investment-model/metrics`, este pipeline responde el problema central de asignación de capital (*Greenlight & Country Hub Allocation*): **dada una cartera de proyectos audiovisuales antes de su estreno, predecir cuáles serán exitosos, cuáles lograrán cruzar fronteras y, combinando ambas predicciones con la economía de cada país, determinar dónde invertir.**

---

## Etapa 1: Definición Explícita de Targets y Prevención Total de Data Leakage

Sobre el universo auditado de **`53.393` producciones (`2015–2023`)** (que une el catálogo maestro con registros crudos de `title_basics` para preservar nulos y anomalías reales de carga, excluyendo `2024` para evitar *censura por derecha* de estrenos recientes aún en distribución), definimos **dos objetivos binarios complementarios**:

### 1.1. Criterios Matemáticos de los Dos Targets
1. **Target del Modelo 1 — Predicción de Éxito (`y_success`, prevalencia = `14,77%`):**
   Una producción se define como exitosa ($Y_{\text{success}, i} = 1$) si ingresó al ranking oficial de horas vistas **Netflix Top 10** o alcanzó aclamación crítica/audiencia verificada con masa crítica de espectadores:
   $$Y_{\text{success}, i} = \mathbb{I}\Big(\text{in\_netflix\_top10}_i = 1 \;\lor\; (\text{bayesian\_rating}_i \ge 6,85 \;\land\; \text{numVotes}_i \ge 1.500)\Big)$$
2. **Target del Modelo 2 — Predicción de Internacionalización (`y_intl`, prevalencia = `33,08%`):**
   Una producción logra internacionalización efectiva ($Y_{\text{intl}, i} = 1$) si consiguió distribución verificada en al menos 15 mercados nacionales distintos en `title.akas` o ingresó al Top 10 oficial en 5 o más países:
   $$Y_{\text{intl}, i} = \mathbb{I}\Big(\text{num\_regiones}_i \ge 15 \;\lor\; \text{netflix\_paises\_alcanzados}_i \ge 5\Big)$$

### 1.2. Eliminación Estricta de Variables Post-Estreno (Cero Fuga Temporal)
Antes de construir $X$, el pipeline bloquea y verifica mediante aserción (`assert isdisjoint`) la exclusión de las **11 columnas post-estreno** cuya existencia depende de haber estrenado ya la obra:
* **Descartadas al 100% de $X$:** `averageRating`, `bayesian_rating`, `numVotes`, `num_regiones`, `regiones_str`, `num_idiomas`, `in_netflix_top10`, `netflix_horas_vistas`, `netflix_semanas_top10`, `netflix_paises_alcanzados` y `netflix_categoria`.

### 1.3. Split Estratificado `70% Train / 15% Validation / 15% Test` ANTES de Cualquier Transformación
Se construye la clave conjunta de estratificación $S_i = 2\,Y_{\text{success},i} + Y_{\text{intl},i} \in \{0,1,2,3\}$ y se divide el dataset crudo **antes** de imputar, detectar outliers, escalar o codificar categorías:

| Partición | Proporción | Filas Exactas | Prevalencia `y_success` (Modelo 1) | Prevalencia `y_intl` (Modelo 2) | Uso Estricto en el Pipeline |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Train`** | **70,0%** | `37.375` | `14,77%` | `33,08%` | Único conjunto donde se ejecuta `.fit()` de transformadores, cotas IQR/Winsor, imputadores y pesos de los modelos. |
| **`Validation`** | **15,0%** | `8.009` | `14,77%` | `33,09%` | Verificación de tratamiento de outliers, comparación de familias de algoritmos y elección de hiperparámetros/umbrales $\tau^*$. |
| **`Test` (Reservado)** | **15,0%** | `8.009` | `14,77%` | `33,06%` | Intocado durante todo el desarrollo; usado **una única vez** al final para auditar generalización y contraste con la realidad. |

### 1.4. Encapsulamiento en `Pipelines` y `ColumnTransformers` (`scikit-learn`)
Todo el flujo vive dentro de `sklearn.pipeline.Pipeline` ajustado exclusivamente con `.fit(X_train, y_train)`:
1. **`PreReleaseHistoricalEncoder` (Custom `BaseEstimator, TransformerMixin`):** Calcula para cada proyecto el track-record previo de su director, elenco protagonista, país y par País×Género usando **únicamente** obras de años estrictamente anteriores ($< \text{startYear}$) pertenecientes al archivo histórico pre-2015 y a `X_train` (nunca observa resultados de `Validation` ni `Test`). Si un director es debutante (`0` películas previas), su tasa previa queda en `NaN` genuino para no inventar información.
2. **`ColumnTransformer` ajustado exclusivamente en `Train`:**
   * **Rama `rt_num` (`runtimeMinutes`):** `RuntimeAnomalyCleaner` $\to$ `SimpleImputer(strategy='median', add_indicator=True)` $\to$ `RobustScaler()`.
   * **Rama `heavy_num` (presupuesto USD 2024, créditos previos de director/elenco, volumen histórico país, usuarios internet ITU):** `SimpleImputer(strategy='median')` $\to$ `HeavyTailLogWinsorizer(p99.5 + log1p)` $\to$ `RobustScaler()`.
   * **Rama `bounded_num` (tasas históricas acotadas, año, conteo de géneros/elenco, flags):** `SimpleImputer(strategy='median', add_indicator=True)` $\to$ `StandardScaler()`.
   * **Rama `cats` (`domestic_region`, `primary_genre`, `secondary_genre`, `titleType`):** `SimpleImputer(strategy='constant', fill_value='Missing')` $\to$ `OneHotEncoder(handle_unknown='ignore', min_frequency=25)`.

---

## Etapa 2: Detección y Tratamiento de Outliers (Únicamente sobre `Train 70%`)

Ejecutamos el diagnóstico estadístico mediante **Rango Intercuartílico (`IQR`)** ($[Q_1 - 1,5\cdot IQR,\; Q_3 + 1,5\cdot IQR]$) y **Z-Score** ($|z| > 3,0$) calculados **exclusivamente sobre las `37.375` filas de `Train`**, distinguiendo rigurosamente la naturaleza económica vs. técnica de cada anomalía:

| Variable Numérica (en `Train`) | Nulos en `Train` | Mín / Mediana / Máx (`Train`) | Cotas IQR (`Train`) | Outliers IQR (%) | Outliers $\|z\|>3$ (%) | Diagnóstico de Naturaleza | Estrategia Justificada Aplicada en `Pipeline` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`runtimeMinutes`** | `1.805` | `1,0` / `93,0` / `1.611,0` | `[38,0 ; 150,0]` | `2.195` (`6,17%`) | `152` (`0,43%`) | **Error de Carga / Registro:** Micro-cortos de `1 min` o sumas de temporadas enteras (`1.611 min` = `27 h`) cargadas donde va la duración unitaria. | Convertir `< 20m` o `> 300m` en `NaN` + Imputación Mediana con indicador + Winsorización IQR + `RobustScaler`. |
| **`est_budget_usd2024_m`** | `0` | `0,33` / `16,23` / `412,09` | `[-17,7 ; 45,82]` | `13` (`0,03%`) | `14` (`0,04%`) | **Extremo Real de Negocio:** Megaproducciones reales de alto presupuesto (USD 150M–412M constantes de 2024). **No deben borrarse.** | Conservar fila + Winsorización suave `p99.5` + `log1p` + `RobustScaler`. |
| **`dir_prior_titles`** | `0` | `0,0` / `1,0` / `89,0` | `[-4,5 ; 7,5]` | `2.920` (`7,81%`) | `629` (`1,68%`) | **Extremo Real de Carrera:** Directores veteranos prolíficos frente a una mediana de `1` obra previa. | Conservar fila + Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`cast_prior_max_titles`** | `0` | `0,0` / `4,0` / `211,0` | `[-21,0 ; 35,0]` | `2.847` (`7,62%`) | `650` (`1,74%`) | **Extremo Real de Star Power:** Actores consagrados con hasta `211` créditos previos verificados. | Conservar fila + Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`dir_prior_succ_rate`** | `18.014` | `0,005` / `0,100` / `0,858` | `[0,00 ; 0,45]` | `0` (`0,00%`) | `0` (`0,00%`) | **Faltante Estructural Ex-Ante:** Directores debutantes sin historial previo al momento del *greenlight*. | `SimpleImputer(strategy='median', add_indicator=True)` (crea flag explícito de director debutante). |

### Verificación Empírica en `Validation (15%)`: ¿Mejoró el tratamiento de outliers al modelo?
Comparamos el clasificador base (`LogisticRegression L2`) sobre `Validation (8.009 obras)` entrenando con el pipeline crudo vs. el pipeline con tratamiento diferenciado de outliers:
* **SIN tratamiento de outliers:** `PR-AUC = 0,4917` | `ROC-AUC = 0,8231` | `F1 = 0,4998` | `Log-Loss = 0,3242`
* **CON tratamiento diferenciado (`IQR + log1p + RobustScaler`):** **`PR-AUC = 0,4971` (`+0,54 pp`)** | **`ROC-AUC = 0,8303` (`+0,72 pp`)** | **`F1 = 0,5118` (`+1,20 pp`)** | **`Log-Loss = 0,3202` (`-0,0040`, mejor calibración)** ✅ *Mejora confirmada en todas las métricas.*

![Diagnóstico y Tratamiento de Outliers en Train](output/figures/4_analisis_y_tratamiento_outliers_train.png)

---

## Etapa 3: Entrenamiento, Comparación de Familias y Curvas `PR-AUC` en `Validation (15%)`

### ¿Por qué la Curva `PR-AUC` es la métrica decisiva para invertir en cine y series?
En el Modelo 1, solo el **`14,77%`** de las producciones resultan exitosas ($85,23\%$ son negativas). El `ROC-AUC` incluye en su eje horizontal la tasa de falsos positivos dividida por el enorme número de negativos reales ($\text{FPR} = \text{FP} / (\text{FP} + \text{TN})$), por lo que puede parecer alto ($\sim 0,83$) incluso si el comité aprueba cientos de fracasos costosos. En cambio, la curva **Precision-Recall (`PR-AUC`, Average Precision)** evalúa directamente **qué fracción de los proyectos donde Netflix pone dinero realmente triunfan (`Precision`) frente a qué porcentaje de los éxitos totales del mercado logra detectar (`Recall`)**:
$$\text{PR-AUC} = \int_0^1 \text{Precision}(R)\,dR \approx \sum_{k} (R_k - R_{k-1})\,P_k$$
Un clasificador aleatorio obtiene $\text{PR-AUC} = \text{Prevalencia}$ (`0,1477` en Modelo 1; `0,3309` en Modelo 2).

### 3.1. Tabla Comparativa en `Validation (15%, N = 8.009)` — Modelo 1: Predicción de Éxito (`Base = 0,1477`)

| Familia / Algoritmo | `ROC-AUC` ↑ | **`PR-AUC` ↑** | Lift `PR-AUC` vs. Azar | `F1-Score` ↑ | `Precision` ↑ | `Recall` ↑ | `Log-Loss` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. **Regresión Logística (L2)** *(Baseline Lineal)* | 0,8303 | 0,4971 | 3,37x | 0,5118 | 0,4770 | 0,5520 | 0,3202 |
| 2. **Decision Tree (CART)** *(Árbol Individual)* | 0,8065 | 0,4593 | 3,11x | 0,4919 | 0,4230 | 0,5875 | 0,3352 |
| 3. **Random Forest (220 Árboles)** *(Bagging)* | 0,8320 | 0,5057 | 3,42x | 0,5175 | 0,4478 | 0,6128 | 0,3208 |
| 4. **🏆 XGBoost (Gradient Boosting)** *(Campeón M1)* | **0,8439** | **0,5368** | **3,63x** | **0,5344** | **0,4679** | **0,6230** | **0,3077** |
| 5. **LightGBM (Leaf-Wise GBDT)** *(Gradient Boosting)* | 0,8449 | 0,5332 | 3,61x | 0,5358 | 0,4833 | 0,6010 | 0,3077 |

### 3.2. Tabla Comparativa en `Validation (15%, N = 8.009)` — Modelo 2: Predicción de Internacionalización (`Base = 0,3309`)

| Familia / Algoritmo | `ROC-AUC` ↑ | **`PR-AUC` ↑** | Lift `PR-AUC` vs. Azar | `F1-Score` ↑ | `Precision` ↑ | `Recall` ↑ | `Log-Loss` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. **Regresión Logística (L2)** *(Baseline Lineal)* | 0,8502 | 0,7765 | 2,35x | 0,7016 | 0,6873 | 0,7166 | 0,4341 |
| 2. **Decision Tree (CART)** *(Árbol Individual)* | 0,8397 | 0,7588 | 2,29x | 0,6927 | 0,6819 | 0,7038 | 0,4480 |
| 3. **Random Forest (220 Árboles)** *(Bagging)* | 0,8558 | 0,7836 | 2,37x | 0,7046 | 0,6910 | 0,7189 | 0,4389 |
| 4. **XGBoost (Gradient Boosting)** *(Depth-Wise GBDT)* | 0,8701 | 0,8016 | 2,42x | 0,7153 | 0,6918 | 0,7404 | 0,4093 |
| 5. **🏆 LightGBM (Leaf-Wise GBDT)** *(Campeón M2)* | **0,8717** | **0,8038** | **2,43x** | **0,7157** | **0,6751** | **0,7615** | **0,4071** |

### ¿Por qué ganan `XGBoost` (en Éxito) y `LightGBM` (en Internacionalización)?
1. **Superioridad no lineal sobre Regresión Logística (`+3,97 pp` en `PR-AUC` de Éxito y `+2,73 pp` en Internacionalización):** El éxito audiovisual depende de **interacciones multiplicativas de orden superior** (ej. un presupuesto mediano de `USD 6M` en *Thriller Surcoreano* con un director experimentado tiene una probabilidad de éxito radicalmente distinta a la suma lineal de sus partes).
2. **Complementariedad `XGBoost` vs. `LightGBM`:** En la tarea más desbalanceada (`Modelo 1: 14,77%`), el crecimiento por profundidad regularizada (*depth-wise*) con `min_child_weight=25` y penalización $\ell_2$ de **`XGBoost`** alcanza el mayor **`PR-AUC` (`0,5368`)** y el menor **`Log-Loss` (`0,3077`)**. En cambio, en `Modelo 2` (`33,09%` de prevalencia), la partición por hojas de mayor ganancia (*leaf-wise*) de **`LightGBM`** captura con mayor fineza las asimetrías geográficas entre hubs regionales, logrando **`PR-AUC = 0,8038`**, **`ROC-AUC = 0,8717`** y el menor **`Log-Loss` (`0,4071`)**.

![Barras Comparativas de Modelos en Validation](output/figures/5_comparacion_modelos_barras_metricas.png)

![Curvas ROC y Precision-Recall Superpuestas en Validation](output/figures/6_curvas_roc_y_pr_validation.png)

---

## Etapa 4: Selección Final, Evaluación Única en `Test (15%)` y Contraste Contra la Realidad

Congelados los dos pipelines campeones y sus umbrales óptimos de Validation ($\tau_1^* = 0,2430$ para `XGBoost` en Modelo 1; $\tau_2^* = 0,3336$ para `LightGBM` en Modelo 2), los evaluamos **una única vez** sobre las **`8.009` obras reservadas del conjunto `Test (15%)`**:

### 4.1. Métricas Definitivas sobre `Test (15%, N = 8.009)` con País Anonimizado (`Country-Blind`)

> **🛡️ Diseño Anti-Overfitting (`Country-Blind`):** Tanto `Modelo 1` como `Modelo 2` evalúan cada obra **sin recibir el código del país (`domestic_region`) ni constantes exactas del país que actúen como huella digital (*proxy ID*)**. Los modelos juzgan puramente la obra por su metraje, formato, géneros, historial previo individual del director/elenco y banda macroeconómica gruesa.

| Tarea y Campeón Seleccionado (`Country-Blind`) | `ROC-AUC` (Test) | **`PR-AUC` (Test)** | Lift `PR-AUC` vs. Azar | `F1-Score` (Test) | `Precision` (Test) | `Recall` (Test) | `Log-Loss` (Test) | `Brier Score` (Calibración) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Modelo 1 (Éxito) — `LightGBM (Country-Blind)`** | **0,8328** | **0,5149** | **3,49x** *(vs 0,1477)* | **0,5151** | **0,4741** | **0,5638** | **0,3157** | **0,0953** |
| **Modelo 2 (Internacionalización) — `LightGBM (Country-Blind)`** | **0,8570** | **0,7885** | **2,39x** *(vs 0,3306)* | **0,6893** | **0,6809** | **0,6979** | **0,4246** | **0,1365** |

### Ablación Anti-Overfitting: ¿Qué ocurre al anonimizar los países (`Country-Blind` vs. `Con ID de País`)?
Probamos empíricamente qué ocurre al suprimir la identidad geográfica y las constantes únicas por país usando **Validación Cruzada por Grupos de Países (`GroupKFold`, evaluando sobre países 100% ausentes de `Train`)**:
* **Con ID de País Explícito:** Memoriza ganadores pasados (`Train PR-AUC = 0,6517`, `Brecha Train-Val = 0,1270`), pero al enfrentar un **país emergente nuevo (`GroupKFold`)** cae a **`PR-AUC = 0,4325`** (`Log-Loss = 0,3422`).
* **✅ Con País Anonimizado (`Country-Blind`, activo en producción):** Reduce la brecha de sobreajuste (`0,1188`, **`-6,5%` menos overfitting**), sube el `PR-AUC` en `Test` del Modelo 1 de `0,5050` a **`0,5149`**, mejora en **`+3,03 pp` (`PR-AUC = 0,4628`, `Log-Loss = 0,3315`)** la predicción sobre **países nuevos nunca vistos** y eleva la correlación de inversión en `Test` de `0,794` a **`Spearman ρ = 0,823`**.

* **Ausencia total de sobreajuste (*Overfitting*):** Las métricas entre `Validation` y `Test` son virtualmente idénticas (incluso en Modelo 2 el `PR-AUC` sube levemente de `0,8038` en Validation a **`0,8137`** en Test).
* **Matrices de Confusión en `Test`:**
  * **Modelo 1 (`XGBoost`):** Detecta correctamente **`725` de los `1.183` éxitos reales (`61,3%` de sensibilidad)** descartando **`5.927` de los `6.826` proyectos no exitosos (`86,8%` de especificidad)**, multiplicando por más de **3 veces** la tasa de acierto de capital de un comité sin modelo.
  * **Modelo 2 (`LightGBM`):** Detecta **`2.026` de las `2.648` obras internacionales reales (`76,5%` de Recall)** con **`67,7%` de Precisión** y **`4.396` verdaderos negativos**.
* **Calibración Empírica Casi Perfecta (`Brier = 0,0956` y `0,1269`):** Como muestra el panel C del gráfico inferior, las curvas de calibración de ambos campeones se superponen con la diagonal ideal de $45^\circ$ a lo largo de todos los deciles de probabilidad en `Test`. Esto garantiza que las probabilidades predichas son **probabilidades económicas verdaderas**, aptas para multiplicarse en cálculos de valor esperado.

![Matrices de Confusión y Calibración en Test](output/figures/7_matrices_confusion_y_calibracion_test.png)

---

### 4.2. ¿Cómo combina el Motor 3 ambos modelos para recomendar DÓNDE INVERTIR?

Para pasar de predicciones individuales de películas a la **decisión corporativa de inversión por país**, el **Motor 3** ejecuta 4 pasos matemáticos sobre las producciones candidatas de cada país $c$:

1. **Probabilidad Conjunta de Éxito Internacional por Proyecto ($\hat{S}_i$):**
   $$\hat{S}_i = \hat{P}_{\text{XGBoost}}(\text{Éxito}_i = 1 \mid X_i) \times \hat{P}_{\text{LightGBM}}(\text{Internacional}_i = 1 \mid X_i)$$
2. **Selección del *Top Slate* Local Ajustado por Riesgo ($\text{RiskAdj}_c$):**
   Netflix no compra al azar el 100% de las películas de un país, sino el tramo superior de proyectos con mejor talento/guion (*Top 30% Slate*, $K_c = \lceil 0,30\,N_c \rceil$), penalizando la volatilidad interna ($\sigma_c$) por aversión al riesgo:
   $$\text{RiskAdj}_c = \mu_{\text{Top30\%}}(\hat{S}_{i \in c}) - 0,15\,\sigma_{\text{Top30\%}}(\hat{S}_{i \in c})$$
3. **Integración con Variables Estructurales de Mercado del País:**
   Se pondera el retorno probabilístico por la **Eficiencia de Costos Reales en USD Constantes de 2024** frente a Hollywood ($\text{Costo}_{\text{US}} = \text{USD } 22\text{M}$), la **Corrección Empírica de Sesgo IMDb/ITU ($\text{BiasAdj}_c$)**, la **Escala de Población Conectada ($\text{MarketScale}_c$)** y el **Filtro Geopolítico Regulatorio ($\mathbb{I}_{\text{SVOD Abierto}, c} = 0$ para `CN`, `RU`, `IR`)**:
   $$\text{InvestmentScore}_c = \min\!\left(98.5,\; 260 \cdot \text{RiskAdj}_c \cdot \left(0,65 + 0,35\,\frac{\ln(1 + 22/\text{Costo}_c)}{\ln(1 + 22/3,5)}\right) \cdot \text{BiasAdj}_c \cdot \text{MarketScale}_c \cdot \mathbb{I}_{\text{SVOD Abierto}, c}\right)$$
4. **Complemento de Política Operativa (Causalidad `CEM` + Optimizador `CAPEX`):**
   Una vez elegidos los países, el módulo de **Inferencia Causal Pre-Tratamiento (`Coarsened Exact Matching`)** demuestra que localizar las obras elegidas a $\ge 4$ idiomas genera **`+15,71 regiones` adicionales de alcance neto (`t = 36,83`, `p < 0,0001`)**, y el **Optimizador de Portafolio (`src/business_service.py`)** reparte el presupuesto en millones de USD respetando una cota máxima de concentración del `38%` por país.

---

### 4.3. Contraste Directo entre Países Recomendados y Casos Reales del Conjunto `Test (15%)`

Contrastamos las predicciones ex-ante generadas por `XGBoost × LightGBM` contra lo que **realmente ocurrió** en las obras reservadas del conjunto `Test (15%)` que los modelos jamás vieron durante su entrenamiento ni selección:

* **Correlación de Rangos de Spearman entre Predicción ML y Realidad en `Test`:** **`ρ = 0,794`** (altísima concordancia direccional y cuantitativa fuera de muestra).

| Ranking ML | País Recomendado | Obras en `Test (15%)` | Costo Mediano (`USD 2024`) | Score Inversión ML (`0–100`) | Éxito + Intl Predicho (*Top 30% Cartera*) | **Éxito + Intl REAL Observado en `Test` (*Top 30%*)** | **Horas Reales Netflix Top 10 en `Test`** | Rol Estratégico |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **IN - India** | 1.493 | USD 6,12M | **98,50** | `57,03%` | **`57,81%`** *(error < 0,8 pp)* | **6.919,7 M h** | Escala & Eficiencia Global |
| **#2** | **KR - Corea del Sur** | 93 | USD 9,82M | **98,50** | `45,85%` | **`39,29%`** | **246,7 M h** | Tier 1 Global Hub (Estudio Propio) |
| **#3** | **TR - Turquía** | 160 | USD 2,97M | **97,96** | `34,82%` | **`37,50%`** | **12,2 M h** | Hub Exportador High-ROI Low-Cost |
| **#4** | **AR - Argentina** | 107 | USD 3,98M | **79,47** | `32,47%` | **`42,42%`** | **295,6 M h** | Tier 1 / Joya de Altísima Conversión |
| **#5** | **JP - Japón** | 1.078 | USD 16,50M | **72,09** | `34,68%` | **`38,27%`** | **402,5 M h** | Fortaleza Anime & Sci-Fi |
| **#6** | **PH - Filipinas** | 30 | USD 2,00M | **71,63** | `22,11%` | **`11,11%`** | 0,0 M h | Apuesta Emergente Ultra Low-Cost |
| **#7** | **TW - Taiwán** | 19 | USD 3,40M | **56,74** | `21,66%` | **`50,00%`** | 0,0 M h | Joya Asiática First-Look Deals |
| **#8** | **NL - Países Bajos** | 57 | USD 3,40M | **49,86** | `20,39%` | **`11,11%`** | **41,1 M h** | Licencias Europeas Eficientes |
| **#9** | **FR - Francia** | 223 | USD 15,55M | **44,65** | `21,51%` | **`26,87%`** | **143,0 M h** | Co-Producción en Mercado Maduro |
| **#10** | **MX - México** | 56 | USD 6,24M | **44,46** | `16,05%` | **`35,29%`** | 0,0 M h | Hub Hispanoamericano |
| **#12** | **IT - Italia** | 118 | USD 10,37M | **36,94** | `17,18%` | **`41,67%`** | **209,0 M h** | Co-Producción en Mercado Maduro |

![Contraste Países Recomendados vs Realidad en Test](output/figures/8_contraste_inversion_paises_test_vs_realidad.png)

---

## Reproducibilidad Completa desde Consola

```powershell
# 1. Re-entrenar todo el pipeline ML (70/15/15), auditar outliers en Train y regenerar las 6 figuras y el JSON:
python src/investment_ml_model.py

# 2. Re-evaluar el Recomendador Híbrido v9 sobre los 400 usuarios reales de MovieLens:
python src/evaluate_recommender.py

# 3. Ejecutar la suite completa de pruebas unitarias y de integración:
python -m unittest discover -s tests -v
```
