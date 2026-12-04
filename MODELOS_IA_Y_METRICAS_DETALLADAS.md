# 🧠 Arquitectura Matemática, Pipeline ML, K-Folds y Métricas Auditadas (`v12.0`)

Este documento técnico detalla **con profundidad de Ciencia de Datos Senior** el funcionamiento interno, la formulación matemática, la validación cruzada estratificada **`5-Fold K-Fold CV`**, la validación temporal **`Walk-Forward`**, la prevención de fuga de información (*Data Leakage*), la anonimización geográfica anti-sobreajuste (**`Country-Blind`**), el tratamiento de valores atípicos, las curvas **Precision-Recall (`PR-AUC`)**, la explicabilidad exacta **`TreeSHAP`** y la arquitectura web minimalista del sistema:

1. **PARTE I — Sistema Recomendador Híbrido de Películas y Series al Usuario (`src/stage5_recommender.py`):** Cómo recomienda contenido transfronterizo en `< 5 ms`, cómo fusiona **Filtrado Colaborativo Real (`MovieLens`) + NLP + Grafo de Co-Actuación + Contextual Bandit `UCB1`**, y cuáles son todas sus métricas offline (`Recall@K`, `NDCG@K`, `MAP / PR-AUC`, `Diversidad` y `Cobertura`).
2. **PARTE II — Pipeline Dual de Machine Learning (`Country-Blind` + `5-Fold CV`) y Motor de Recomendación de Inversión por País (`src/investment_ml_model.py`):**
   * **Modelo 1 (Clasificación Supervisada de Éxito — `XGBoost Cost-Sensitive`):** Estima ex-ante $\hat{P}(\text{Éxito}_i = 1 \mid X_i)$ y la cadena condicional $\hat{P}(\text{Éxito}_i = 1 \mid X_i, \hat{P}_{2,\text{oof}})$.
   * **Modelo 2 (Clasificación Supervisada de Internacionalización — `LightGBM Cost-Sensitive`):** Estima ex-ante $\hat{P}(\text{Internacional}_i = 1 \mid X_i)$.
   * **Motor 3 (Ranking de Recomendación de Inversión por País + Causalidad `CEM` + Optimizador `CAPEX`):** Combina las probabilidades conjuntas de la **Classifier Chain** con el riesgo de cartera, costos reales de producción en USD constantes de 2024 (TMDB/CPI), escala digital (ITU) y restricciones geopolíticas para decidir **dónde invertir**, contrastado directamente contra los resultados reales del conjunto reservado **`Test (15%)`**.
3. **PARTE III — Interfaz Minimalista Centrada en Títulos y Divulgación Progresiva (`web/` & `server.py`):** Cómo la capa visual prioriza tipográficamente las obras y oculta la complejidad analítica secundaria detrás de paneles desplegables bajo demanda.

---

## Mapa General de Modelos en el Sistema (`v12.0`)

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

    subgraph B2B["PARTE II: Pipeline ML Country-Blind (Split 70/15/15 + 5-Fold Stratified CV + Walk-Forward)"]
        P0["Pipelines & ColumnTransformers Ajustados SOLO en cada Fold / Train (70%)<br/>Country-Blind + Grafo Pre-Estreno + Pitch SVD 10d + Outliers IQR/log1p"]
        M2["Modelo 2: Internacionalización Ex-Ante<br/>Campeón: LightGBM Cost-Sensitive (5-Fold = 0.7935±0.0057 | Test PR-AUC = 0.7927)"]
        M1["Modelo 1 + Classifier Chain: Éxito Ex-Ante<br/>Campeón: XGBoost Cost-Sensitive (5-Fold = 0.5228±0.0072 | Test PR-AUC = 0.5126)"]
        M3["Motor 3: Score Esperado Ajustado por Riesgo y Costo + TreeSHAP<br/>Coronación Orgánica #1 KR - Corea del Sur (98.5/100) + Filtro Regulatorio"]
        P0 --> M2 & M1
        M2 -->|P2 Out-of-Fold| M1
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

* **Re-Ranking por Relevancia Marginal Máxima (`MMR`, $\lambda = 0.78$):** Selecciona iterativamente el ítem que maximiza relevancia menos redundancia coseno respecto a los ítems ya elegidos en el carrusel:
  $$\text{MMR}(i) = \lambda\,\hat{S}(u,i) - (1 - \lambda)\max_{j \in S_{\text{elegidos}}} \cos(E_{\text{LSA}}[i], E_{\text{LSA}}[j])$$
* **Contextual Multi-Armed Bandit (`UCB1`) con CTR Empírico Real:** Un `IntersectionObserver` registra las impresiones reales (`pulls`) y los clics/reproducciones (`rewards`) para elegir la variante estética de póster que maximiza:
  $$\text{UCB1}(k) = \frac{\text{rewards}_k}{\text{pulls}_k} + \sqrt{\frac{2 \ln(\sum_j \text{pulls}_j)}{\text{pulls}_k}}$$

---

## 3. Métricas Auditadas del Recomendador (`400` Usuarios Humanos Reales de MovieLens)

Evaluado en [src/evaluate_recommender.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/evaluate_recommender.py) bajo protocolo **Zero-Leakage Temporal Leave-One-Out** sobre **`400` usuarios reales** frente a **`8.042` películas candidatas** (azar en `Top 10` $= 0,124\%$):

| Arquitectura Evaluada | `Recall@10` (Hit Rate) | `NDCG@10` (Calidad de Orden) | `MAP / PR-AUC` Global | `Recall@50` | `Recall@100` | Diversidad Intra-Lista (`ILD`) | Cobertura de Catálogo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline: Solo Géneros** | 0,50% | 0,0018 | 0,00357 | 3,25% | 6,00% | 6,5% | 12,88% |
| **2. Baseline: Popularidad Global Pura** | 2,75% | 0,0163 | 0,01832 | 8,50% | 14,50% | 71,9% | 0,16% *(sesgo extremo)* |
| **3. Intermedio: Contenido Dual TF-IDF + SVD + Grafo 2-Hop** | 3,75% | 0,0248 | 0,02488 | 8,50% | 12,00% | 24,2% | 19,05% |
| **4. Campeón: Híbrido CF MovieLens + NLP + SVD + Grafo** | **4,75%** | **0,0260** | **0,02589** | **13,00%** | **21,00%** | **37,7%** | **19,06%** |

* **`9,5x` más `Recall@10` y `14,4x` más `NDCG@10`** que un recomendador tradicional basado en géneros, y **`38,3x` por encima del azar puro**.
* **Supera en `+73%` a Popularidad Global en `Recall@10`** (`4,75%` vs `2,75%`) logrando **`119 veces` más descubrimiento de catálogo** (`19,06%` vs `0,16%`).

![Curva PR-AUC Recomendador Usuarios](output/figures/9_curva_pr_auc_recomendador_usuarios.png)

---

# PARTE II: Pipeline de Machine Learning `v12.0` que Toma las Películas y Recomienda DÓNDE INVERTIR

Implementado íntegramente en [src/investment_ml_model.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/investment_ml_model.py) y expuesto en `/api/investment-model/metrics` y `/api/investment-model/simulate`, este pipeline resuelve el problema central de asignación de capital (*Greenlight & Country Hub Allocation*).

---

## Etapa 1: Definición Explícita de Targets, Anonimización `Country-Blind` y Prevención de Data Leakage

Sobre el universo auditado de **`53.393` producciones (`2015–2023`)** (excluyendo `2024` para evitar *censura por derecha* de estrenos recientes aún en distribución), definimos **dos objetivos binarios complementarios**:

1. **Target del Modelo 1 — Predicción de Éxito (`y_success`, prevalencia = `14,77%`):**
   $$Y_{\text{success}, i} = \mathbb{I}\Big(\text{in\_netflix\_top10}_i = 1 \;\lor\; (\text{bayesian\_rating}_i \ge 6,85 \;\land\; \text{numVotes}_i \ge 1.500)\Big)$$
2. **Target del Modelo 2 — Predicción de Internacionalización (`y_intl`, prevalencia = `33,08%`):**
   $$Y_{\text{intl}, i} = \mathbb{I}\Big(\text{num\_regiones}_i \ge 15 \;\lor\; \text{netflix\_paises\_alcanzados}_i \ge 5\Big)$$

### Eliminación Estricta de Variables Post-Estreno y Split Estratificado `70% / 15% / 15%`
* **11 columnas post-estreno bloqueadas (`assert isdisjoint`):** `averageRating`, `bayesian_rating`, `numVotes`, `num_regiones`, `regiones_str`, `num_idiomas`, `in_netflix_top10`, `netflix_horas_vistas`, `netflix_semanas_top10`, `netflix_paises_alcanzados` y `netflix_categoria`.
* **Split Estratificado Conjunto ($S_i = 2\,Y_1 + Y_2$) ANTES de cualquier transformación:**

| Partición | Proporción | Filas Exactas | Prevalencia `y_success` (M1) | Prevalencia `y_intl` (M2) | Uso Estricto en el Pipeline |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Train`** | **70,0%** | `37.375` | `14,77%` | `33,08%` | Único conjunto donde se ejecuta `.fit()` de transformadores, `5-Fold CV`, cotas IQR/Winsor y pesos. |
| **`Validation`** | **15,0%** | `8.009` | `14,77%` | `33,09%` | Verificación de outliers, comparación de familias y elección de hiperparámetros/umbrales $\tau^*$. |
| **`Test` (Reservado)** | **15,0%** | `8.009` | `14,77%` | `33,06%` | Intocado durante el desarrollo; usado **una única vez** al final para auditar generalización y contraste real. |

### Encapsulamiento en `Pipelines`, `ColumnTransformers` y Anonimización `Country-Blind`
Todo el preprocesamiento vive dentro de `sklearn.pipeline.Pipeline` ajustado exclusivamente sobre el entrenamiento activo (`.fit(X_train_fold, y_train_fold)`):
1. **`PreReleaseHistoricalEncoder` (`Country-Blind` + Grafo Pre-Estreno):** Calcula para cada proyecto el track-record previo del director, elenco protagonista, centralidad previa en el grafo de co-actuación (`cast_graph_degree_prior`), diversidad transfronteriza previa del reparto (`cast_cross_border_diversity`) y madurez gruesa del ecosistema usando **únicamente** obras de años estrictamente anteriores ($< \text{startYear}$) en el archivo histórico pre-2015 y `Train`. Además, **suprime `domestic_region` de $X$** y cuantiza constantes macroeconómicas en tramos gruesos para impedir que los árboles memoricen países vía decimales exactos (*proxy IDs*).
2. **`ColumnTransformer` ajustado exclusivamente en `Train`:**
   * **Rama `rt_num` (`runtimeMinutes`):** `RuntimeAnomalyCleaner` $\to$ `SimpleImputer(strategy='median', add_indicator=True)` $\to$ `RobustScaler()`.
   * **Rama `heavy_num` (tramo presupuesto USD 2024, créditos previos de director/elenco, grado previo en el grafo, escala gruesa de ecosistema):** `SimpleImputer(strategy='median')` $\to$ `HeavyTailLogWinsorizer(p99.5 + log1p)` $\to$ `RobustScaler()`.
   * **Rama `bounded_num` (tasas históricas acotadas, año, hibridación de géneros, diversidad transfronteriza del reparto, flags):** `SimpleImputer(strategy='median', add_indicator=True)` $\to$ `StandardScaler()`.
   * **Rama `cats` (`primary_genre`, `secondary_genre`, `titleType` — sin `domestic_region`):** `SimpleImputer(strategy='constant', fill_value='Missing')` $\to$ `OneHotEncoder(handle_unknown='ignore', min_frequency=25)`.
   * **Rama `pitch_nlp` (`pitch_text`):** `PitchSemanticsSVDTransformer` (`TfidfVectorizer` bilingüe + `TruncatedSVD(10d)` ajustado solo en `Train`) para respaldar los `17.967` directores debutantes.

---

## Etapa 2: Detección y Tratamiento de Outliers (Únicamente sobre `Train 70%`)

Diagnóstico mediante **Rango Intercuartílico (`IQR`)** y **Z-Score** ($|z| > 3,0$) calculados **exclusivamente sobre las `37.375` filas de `Train`**:

| Variable Numérica (en `Train`) | Nulos en `Train` | Mín / Mediana / Máx (`Train`) | Cotas IQR (`Train`) | Outliers IQR (%) | Outliers $\|z\|>3$ (%) | Diagnóstico de Naturaleza | Estrategia Justificada Aplicada en `Pipeline` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`runtimeMinutes`** | `1.805` | `1,0` / `93,0` / `1.611,0` | `[38,0 ; 150,0]` | `2.173` (`6,11%`) | `144` (`0,40%`) | **Error de Carga / Registro:** Micro-cortos de `1 min` o temporadas enteras (`1.611 min` = `27 h`) mal cargadas. | Convertir `< 20m` o `> 300m` en `NaN` + Imputación Mediana con indicador + Winsorización IQR + `RobustScaler`. |
| **`est_budget_usd2024_m`** | `0` | `0,33` / `16,23` / `412,09` | `[-17,7 ; 45,82]` | `11` (`0,03%`) | `12` (`0,03%`) | **Extremo Real de Negocio:** Megaproducciones reales de estudio (hasta USD 412M constantes de 2024). **No se borran.** | Conservar fila + Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`dir_prior_titles`** | `0` | `0,0` / `1,0` / `88,0` | `[-4,5 ; 7,5]` | `2.929` (`7,84%`) | `651` (`1,74%`) | **Extremo Real de Carrera:** Directores veteranos prolíficos frente a mediana de `1` obra previa. | Conservar fila + Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`cast_prior_max_titles`** | `0` | `0,0` / `3,0` / `207,0` | `[-21,0 ; 35,0]` | `2.823` (`7,55%`) | `669` (`1,79%`) | **Extremo Real de Star Power:** Estrellas consagradas con hasta `207` créditos previos verificados. | Conservar fila + Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`cast_graph_degree_prior`** | `0` | `0,0` / `9,0` / `450,0` | `[-55,5 ; 92,5]` | `2.771` (`7,41%`) | `739` (`1,98%`) | **Extremo Real de Red:** Actores puente altamente conectados en el grafo de co-actuación (`< startYear`). | Conservar fila + Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`dir_prior_succ_rate`** | `17.967` | `0,005` / `0,100` / `0,845` | `[0,00 ; 0,45]` | `0` (`0,00%`) | `0` (`0,00%`) | **Faltante Estructural Ex-Ante:** `17.967` directores debutantes sin obras previas al momento del *greenlight*. | `SimpleImputer(strategy='median', add_indicator=True)` + Respaldo Semántico `Pitch SVD 10d`. |

### Verificación Empírica en `Validation (15%)`:
* **SIN tratamiento de outliers (`LogisticRegression L2`):** `PR-AUC = 0,4425` | `ROC-AUC = 0,7940` | `F1 = 0,4649` | `Log-Loss = 0,3424` | `Brier = 0,1034`
* **CON tratamiento diferenciado (`IQR + log1p + RobustScaler`):** **`PR-AUC = 0,4469` (`+0,44 pp`)** | **`ROC-AUC = 0,8033` (`+0,93 pp`)** | **`F1 = 0,4737` (`+0,88 pp`)** | **`Log-Loss = 0,3388` (`-0,0036`)** ✅ *Mejora confirmada en todas las métricas.*

![Diagnóstico y Tratamiento de Outliers en Train](output/figures/4_analisis_y_tratamiento_outliers_train.png)

---

## Etapa 3: Validación Cruzada Estratificada `5-Fold CV` (`Train 70%`), Comparación de Familias y Curvas `PR-AUC` (`Validation 15%`)

### ¿Cómo funciona el `Stratified 5-Fold Cross-Validation` (`K = 5`) implementado?
Dentro de las **`37.375` obras de `Train (70%)`**, ejecutamos **`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** para las **5 familias algorítmicas** de ambos modelos (`50` entrenamientos completos). En cada fold $k \in \{1,\dots,5\}$:
1. `PreReleaseHistoricalEncoder`, `PitchSemanticsSVDTransformer` y `ColumnTransformer` se ajustan **desde cero únicamente sobre los 4 folds de entrenamiento** (`~29.900` obras) y se evalúan sobre el fold restante (`~7.475` obras), garantizando **cero fuga entre folds**.
2. Los modelos incorporan **pesos sensibles al costo financiero (`Cost-Sensitive Weighting`)**: $w_i = 1 + 0,30 \cdot \ln(1 + \text{Presupuesto}_i / 5)$, penalizando con mayor rigor la aprobación de fracasos de alto presupuesto.

### 3.1. Tabla Comparativa (`5-Fold CV` en `Train` + `Validation 15%`) — Modelo 1: Predicción de Éxito (`Base = 0,1477`)

| Familia / Algoritmo (`Country-Blind`) | **`5-Fold CV PR-AUC` ($\mu \pm \sigma$)** | `ROC-AUC` (Val) ↑ | **`PR-AUC` (Val) ↑** | `Cap-Weighted PR-AUC` ↑ | `F1-Score` ↑ | `Precision` ↑ | `Recall` ↑ | `Log-Loss` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. **Regresión Logística (L2)** *(Baseline Lineal)* | `0,4856 ± 0,0127` | 0,8033 | 0,4469 | 0,4398 | 0,4737 | 0,4032 | 0,5740 | 0,3388 |
| 2. **Decision Tree (CART)** *(Árbol Individual)* | `0,4344 ± 0,0111` | 0,7768 | 0,4134 | 0,4083 | 0,4475 | 0,3438 | 0,6407 | 0,3560 |
| 3. **Random Forest (220 Árboles)** *(Bagging)* | `0,5030 ± 0,0099` | 0,8108 | 0,4741 | 0,4688 | 0,4893 | 0,4292 | 0,5689 | 0,3320 |
| 4. **🏆 XGBoost (Cost-Sensitive GBDT)** *(Campeón Val M1)* | **`0,5228 ± 0,0072`** | **0,8219** | **0,4967** | **0,4913** | 0,4925 | 0,4192 | **0,5968** | **0,3239** |
| 5. **LightGBM (Cost-Sensitive Leaf-Wise)** *(GBDT)* | **`0,5294 ± 0,0107`** | 0,8197 | 0,4934 | 0,4885 | **0,4953** | **0,4295** | 0,5850 | 0,3259 |

### 3.2. Tabla Comparativa (`5-Fold CV` en `Train` + `Validation 15%`) — Modelo 2: Internacionalización (`Base = 0,3309`)

| Familia / Algoritmo (`Country-Blind`) | **`5-Fold CV PR-AUC` ($\mu \pm \sigma$)** | `ROC-AUC` (Val) ↑ | **`PR-AUC` (Val) ↑** | `Cap-Weighted PR-AUC` ↑ | `F1-Score` ↑ | `Precision` ↑ | `Recall` ↑ | `Log-Loss` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. **Regresión Logística (L2)** *(Baseline Lineal)* | `0,7654 ± 0,0067` | 0,8450 | 0,7713 | 0,7631 | 0,6861 | **0,6847** | 0,6875 | 0,4399 |
| 2. **Decision Tree (CART)** *(Árbol Individual)* | `0,7336 ± 0,0088` | 0,8209 | 0,7371 | 0,7290 | 0,6659 | 0,6146 | 0,7264 | 0,4734 |
| 3. **Random Forest (220 Árboles)** *(Bagging)* | `0,7770 ± 0,0069` | 0,8502 | 0,7807 | 0,7730 | 0,6956 | 0,6622 | 0,7325 | 0,4445 |
| 4. **XGBoost (Cost-Sensitive GBDT)** *(Depth-Wise)* | `0,7893 ± 0,0062` | 0,8640 | 0,7970 | 0,7895 | 0,7074 | 0,6757 | 0,7423 | 0,4157 |
| 5. **🏆 LightGBM (Cost-Sensitive Leaf-Wise)** *(Campeón Val M2)* | **`0,7935 ± 0,0057`** | **0,8677** | **0,8008** | **0,7934** | **0,7096** | 0,6769 | **0,7457** | **0,4115** |

![Barras Comparativas de Modelos en Validation](output/figures/5_comparacion_modelos_barras_metricas.png)

![Curvas ROC y Precision-Recall Superpuestas en Validation](output/figures/6_curvas_roc_y_pr_validation.png)

---

## Etapa 4: Selección Final, Evaluación Única en `Test (15%)`, Validación Temporal y Contraste con la Realidad

Congelados los dos pipelines campeones según `Validation` ($\tau_1^* = 0,2287$ para `XGBoost Cost-Sensitive` en Modelo 1; $\tau_2^* = 0,3510$ para `LightGBM Cost-Sensitive` en Modelo 2), los evaluamos **una única vez** sobre las **`8.009` obras reservadas del conjunto `Test (15%)`**:

### 4.1. Métricas Definitivas sobre `Test (15%, N = 8.009)` (`Country-Blind` + `Cost-Sensitive`)

| Tarea y Campeón Seleccionado (`Country-Blind`) | `ROC-AUC` (Test) | **`PR-AUC` (Test)** | `Cap-Weighted PR-AUC` | Lift `PR-AUC` vs. Azar | `F1-Score` | `Precision` | `Recall` | `Log-Loss` | `Brier Score` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Modelo 1 (Éxito) — `XGBoost Cost-Sensitive`** | **0,8348** | **0,5126** | **0,5072** | **3,47x** *(vs 0,1477)* | **0,5175** | **0,4384** | **0,6314** | **0,3149** | **0,0953** |
| **Modelo 2 (Internacionalización) — `LightGBM Cost-Sensitive`** | **0,8602** | **0,7927** | **0,7859** | **2,40x** *(vs 0,3306)* | **0,6956** | **0,6646** | **0,7296** | **0,4211** | **0,1347** |

* **Matrices de Confusión en `Test (8.009 obras)`:**
  * **Modelo 1 (`XGBoost Cost-Sensitive`):** Detecta **`747` de los `1.183` éxitos reales (`63,14%` de Recall)** y descarta **`5.869` de los `6.826` proyectos no exitosos (`85,98%` de especificidad)**.
  * **Modelo 2 (`LightGBM Cost-Sensitive`):** Detecta **`1.932` de las `2.648` obras internacionales reales (`72,96%` de Recall)** con **`66,46%` de Precisión** y **`4.386` verdaderos negativos**.
* **Calibración Empírica Casi Perfecta (`Brier = 0,0953` y `0,1347`):** Las curvas de calibración siguen la diagonal ideal de $45^\circ$ en todos los deciles de probabilidad.

### 4.2. Tres Pruebas Adicionales de Rigor: `GroupKFold` en Países Nuevos, `Walk-Forward` Temporal y `Classifier Chain`

1. **Ablación `Country-Blind` en Países Emergentes Nunca Vistos (`GroupKFold`, `K = 5`):**
   * **Con ID de País Explícito:** Cae a **`PR-AUC = 0,4347`** (`Log-Loss = 0,3429`) cuando evalúa países ausentes de `Train`.
   * **✅ Con País Anonimizado + Topología de Grafo Pre-Estreno (`Country-Blind`):** Salta **`+4,66 pp` en `PR-AUC` hasta `0,4813`** y reduce el **`Log-Loss` a `0,3269`**.
2. **Validación Temporal Expansiva (*Walk-Forward Validation* `2015..t → t+1`):**

| Ventana Histórica de Entrenamiento | Año Futuro Evaluado | Obras `Train` | Obras `Test` | `PR-AUC` Modelo 1 (Éxito) | `ROC-AUC` Modelo 1 | `PR-AUC` Modelo 2 (Intl) | `ROC-AUC` Modelo 2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2015–2019` | **`2020`** | 29.023 | 5.188 | **0,4980** *(base 0,155)* | 0,8290 | **0,7830** *(base 0,359)* | 0,8386 |
| `2015–2020` | **`2021`** | 34.211 | 5.825 | **0,5329** *(base 0,177)* | 0,8164 | **0,8053** *(base 0,398)* | 0,8371 |
| `2015–2021` | **`2022`** | 40.036 | 6.726 | **0,5533** *(base 0,190)* | 0,8203 | **0,8521** *(base 0,466)* | 0,8550 |
| `2015–2022` | **`2023`** | 46.762 | 6.631 | **0,4632** *(base 0,141)* | 0,8128 | **0,7941** *(base 0,359)* | 0,8565 |

3. **Cadena de Clasificadores Out-of-Fold (`Classifier Chain`):**
   Modelar $\hat{P}(Y_1=1 \mid X, \hat{P}_{2,\text{oof}})$ eleva el **`Joint Hit PR-AUC` de `0,5117` a `0,5145`** y reduce el **`Joint Brier Score` de `0,07552` a `0,07517`**.
4. **Explicabilidad Exacta `TreeSHAP` (`mean(|SHAP|)` en *log-odds* sobre `Test`):**
   * **Modelo 1 (Éxito):** `Duración (min)` (`0,3264`), `Afinidad Ecosistema×Género` (`0,3089`), `Tasa Éxito Previa Director` (`0,2709`), `Tasa Éxito Previa Elenco` (`0,2198`), `Hibridación de Géneros` (`0,2163`), `Formato Película` (`0,1963`), `Tramo Presupuesto USD 2024` (`0,1709`).
   * **Modelo 2 (Internacionalización):** `Tasa Exportación Director` (`0,5054`), `Tasa Exportación Elenco` (`0,4892`), `Afinidad Ecosistema×Género (Intl)` (`0,3642`), `Cohorte Temporal` (`0,2970`), `Hibridación de Géneros` (`0,2553`).

![Matrices de Confusión y Calibración en Test](output/figures/7_matrices_confusion_y_calibracion_test.png)

---

### 4.3. Motor 3: Ecuación de Ranking País y Contraste Contra Casos Reales en `Test (15%)`

El **Motor 3** encadena las probabilidades ex-ante $\hat{S}_i = \hat{P}_2(X_i)\cdot\hat{P}_{1,\text{chain}}(X_i, \hat{P}_2)$, calcula el retorno ajustado por volatilidad del *Top 30% Slate* ($\text{RiskAdj}_c = \mu_{\text{Top30\%}} - 0,15\,\sigma_{\text{Top30\%}}$) y lo pondera por eficiencia de costos CPI-2024 vs. Hollywood (`USD 22M`), corrección de sesgo IMDb/ITU, escala de población conectada y filtro regulatorio SVOD (`0` para `CN`, `RU`, `IR`). Contraste empírico fuera de muestra sobre `Test (15%)` (`Spearman ρ = 0,641`):

| Ranking ML | País Recomendado | Obras en `Test (15%)` | Costo Mediano (`USD 2024`) | Score Inversión ML (`0–100`) | Éxito + Intl Predicho (Media País) | **Éxito + Intl REAL en `Test` (Media País)** | **Éxito + Intl REAL en `Test` (*Top 30% Cartera*)** | **Horas Reales Netflix Top 10 en `Test`** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **KR - Corea del Sur** | 68 | USD 9,82M | **98,50** | `27,67%` | **`25,00%`** | **`47,62%`** | **664,8 M h** |
| **#2** | **IN - India** | 1.553 | USD 6,12M | **98,50** | `22,20%` | **`25,11%`** | **`58,80%`** | **6.183,0 M h** |
| **#3** | **PH - Filipinas** | 30 | USD 2,00M | **98,50** | `11,62%` | **`6,67%`** | **`22,22%`** | 0,0 M h |
| **#4** | **TR - Turquía** | 145 | USD 2,97M | **98,50** | `16,66%` | **`18,62%`** | **`40,91%`** | **121,2 M h** |
| **#5** | **AR - Argentina** | 118 | USD 3,98M | **70,14** | `11,35%` | **`16,95%`** | **`50,00%`** | **73,5 M h** |
| **#6** | **JP - Japón** | 1.066 | USD 16,50M | **65,41** | `12,01%` | **`14,54%`** | **`32,50%`** | **477,3 M h** |
| **#7** | **MX - México** | 53 | USD 6,24M | **58,80** | `7,01%` | **`15,09%`** | **`37,50%`** | **2,7 M h** |
| **#8** | **BR - Brasil** | 198 | USD 4,97M | **44,69** | `5,08%` | **`5,56%`** | **`5,00%`** | **46,0 M h** |
| **#9** | **DK - Dinamarca** | 35 | USD 5,58M | **41,45** | `7,74%` | **`5,71%`** | **`18,18%`** | 0,0 M h |
| **#10** | **IT - Italia** | 113 | USD 10,37M | **41,36** | `6,36%` | **`10,62%`** | **`26,47%`** | **23,9 M h** |

![Contraste Países Recomendados vs Realidad en Test](output/figures/8_contraste_inversion_paises_test_vs_realidad.png)

---

# PARTE III: Arquitectura de Interfaz Minimalista Centrada en Títulos (`v12.0`)

Siguiendo el principio de **divulgación progresiva (*Progressive Disclosure*)**, la interfaz web ([web/index.html](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/web/index.html), [web/css/netflix.css](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/web/css/netflix.css), [web/js/app.js](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/web/js/app.js), [web/js/ui_helpers.js](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/web/js/ui_helpers.js) y [server.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/server.py)) prioriza el **protagonismo tipográfico de los títulos** y oculta toda telemetría no vital hasta que el usuario decide desplegarla:

1. **Navegación y Portada Limpias:** Barra superior traslúcida (`backdrop-filter: blur(14px)`) únicamente con `NETFLIX`, `Inicio`, `Mi Lista`, `Inversión Global`, buscador compacto y avatar de perfil (el panel técnico de Grafo & Bandit permanece oculto bajo `Ctrl + D`).
2. **Énfasis Tipográfico en los Títulos:**
   * **Hero Cinematográfico:** Título monumental (`clamp(42px, 5.2vw, 66px)`, `font-weight: 800`, `letter-spacing: -1.2px`), una sola línea sutil de metadatos esenciales y dos botones limpios (`Reproducir` y `Más info`).
   * **Tarjetas con Título Siempre Legible:** Cada póster incorpora un degradado inferior suave (`.card-resting-scrim`) con el **título de la obra visible en reposo**, pósters editoriales oscuros en fallback SVG centrados en el título, y un hover depurado a 2 líneas de título + `★ nota · año` + acciones rápidas.
   * **Carruseles sin Ruido Técnico:** Se eliminaron los subtítulos algorítmicos debajo de cada fila y los emojis/bordes de la barra de filtros rápidos.
3. **Divulgación Progresiva con Acordeones (`<details class="minimal-drawer">`):**
   * En el **Modal de Obra**, quedan a primera vista el título, la sinopsis y el elenco principal; la difusión regional, co-estrellas `2-Hop` y curvas de retención por episodio se despliegan bajo demanda.
   * En **Inversión Global**, la vista principal muestra solo el dictamen ejecutivo (`KR - Corea del Sur`), el Mapa Mundial, la ficha del país con sus títulos emblemáticos y la tabla de ranking; los módulos profundos (**Portafolio CAPEX**, **Laboratorio ML con K-Folds/PR-AUC/Simulador TreeSHAP** y **Causalidad CEM / Evolución Histórica**) viven en paneles colapsados con redimensionamiento automático `Plotly.Plots.resize`.

---

## Reproducibilidad Completa desde Consola

```powershell
# 1. Re-entrenar el pipeline ML v12.0 (70/15/15 + 5-Fold CV + Walk-Forward + Classifier Chain + TreeSHAP):
python src/investment_ml_model.py

# 2. Re-evaluar el Recomendador Híbrido sobre los 400 usuarios reales de MovieLens:
python src/evaluate_recommender.py

# 3. Ejecutar las 11 pruebas unitarias y de integración:
python -m unittest discover -s tests -v
```
