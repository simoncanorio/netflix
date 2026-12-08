# 🧠 Arquitectura Matemática, Pipeline ML, K-Folds y Métricas Auditadas (`v13.0`)

Este documento técnico detalla **con profundidad de Ciencia de Datos Senior** la formulación matemática, la validación cruzada estratificada **`5-Fold K-Fold CV`**, la corrección de sesgo de supervivencia **`IPSW` (Heckman Etapa-0)**, la eliminación total de fuga por cobertura de caché TMDB, la indexación canónica por **`nconst`** con rescate de *cold-start* vía **Guionistas (`writers`)**, la recalibración **`IsotonicRegression` Out-of-Fold + `Stacking`**, la agregación jerárquica **`Empirical Bayes + 90% LCB`** y el recomendador con **`LightGBM LambdaMART` + Proyección Colaborativa al `100%` del catálogo**:

1. **PARTE I — Sistema Recomendador Híbrido `v13.0` (`src/stage5_recommender.py`):** Fusiona **Filtrado Colaborativo Real (`MovieLens 64d`) proyectado al `100%` de películas y series (`66.676` obras)** + **Decaimiento Temporal Exponencial ($e^{-\lambda \Delta t}$)** + **Re-Ranker Supervisado `LightGBM LambdaMART`** + **Dual TF-IDF L2 + SVD 96d + Grafo 2-Hop + Bandit `UCB1`**.
2. **PARTE II — Pipeline Dual de Machine Learning `v13.0` (`src/investment_ml_model.py`):**
   * **Cero Fuga de Cobertura TMDB & Sin `startYear` Crudo:** Presupuestos hedónicos ex-ante y semántica `Pitch SVD 10d` `100%` uniformes sobre las `53.393` obras, targets normalizados por exposición de cohorte (`2015–2023`) y corrección de supervivencia **`IPSW`** sobre **`311.017` obras crudas de `title_basics`**.
   * **Talento Canónico `nconst` + Guionistas (`writers`):** `99,14%` de directores y `93,39%` de guionistas indexados por `nm...` (cero colisión de homónimos, rescatando `4.044` proyectos de directores debutantes).
   * **Campeones Unificados + `Isotonic OOF` + `Stacking` + `Motor 3 (EB-LCB)`:** `XGBoost` (Éxito) y `LightGBM` (Internacionalización) con **`TreeSHAP` C++ nativo** unificado 1:1 con el simulador en vivo, y ranking de países sin empates artificiales (`Spearman ρ = 0,747` en `Test`).
3. **PARTE III — Interfaz Minimalista Centrada en Títulos y Visualización *Storytelling with Data* (`web/`, `src/swd_style.py`, `src/swd_ml_figures.py` & `server.py`).**

> 📊 **¿Buscás el Análisis Exploratorio de Datos (EDA) completo previo al modelado (cascada poblacional, colisiones de homónimos, taxonomía `MCAR/MAR/MNAR`, cuantiles `p1..p99`, leyes de potencia Pareto, deflactación CPI-2024 e inferencia causal `CEM`)?** Consultá **[`DOCUMENTACION_EDA_EXHAUSTIVO.md`](DOCUMENTACION_EDA_EXHAUSTIVO.md)**.

---

## Mapa General de Modelos en el Sistema (`v13.0`)

```mermaid
flowchart TD
    subgraph DATA["Fuentes Auditadas 1:1 (132.887 Obras + nconst Directores 99,1% + Guionistas 93,4% + 311k Basics IPSW)"]
        D1["IMDb Basics, Ratings, Crew (Directors & Writers nconst) & Principals"]
        D2["IMDb title.akas (País Productor Desambiguado, 0% XWW + originalTitle 100%)"]
        D3["Netflix Top 10 Oficial (Horas & Semanas)"]
        D4["Costos Macro USD 2024 CPI + ITU Internet"]
        D5["MovieLens GroupLens (Calificaciones de Usuarios Humanos Reales)"]
    end

    subgraph B2C["PARTE I: Recomendador Híbrido v13.0 al Usuario (B2C)"]
        R1["Dual TF-IDF L2 + SVD Semántico 96d + Grafo 66.030 Actores (2-Hop)"]
        R2["CF MovieLens 64d + Proyección k-NN Cold-Start al 100% (Películas y Series)"]
        R3["Decaimiento Exponencial Temporal exp(-λΔt) + Re-Ranker LightGBM LambdaMART"]
        R4["Diversificación MMR + Contextual Bandit UCB1 (Recall@10 = 5,75%, 11,5x vs Géneros)"]
        R1 & R2 --> R3 --> R4
    end

    subgraph B2B["PARTE II: Pipeline ML Country-Blind v13.0 (Split 70/15/15 + 5-Fold CV + Walk-Forward)"]
        P0["Etapa-0 IPSW (311.017 obras) + PreReleaseHistoricalEncoder (nconst Directores, Guionistas & Elenco)<br/>Presupuesto Hedónico & Pitch SVD 100% Uniformes (0% Fuga TMDB, sin startYear crudo)"]
        M2["Modelo 2: Internacionalización Ex-Ante<br/>Campeón: LightGBM IPSW+Isotonic (5-Fold = 0.8050±0.0074 | Test PR-AUC = 0.8054)"]
        M1["Modelo 1 + Stacking Classifier Chain: Éxito Ex-Ante<br/>Campeón Unificado: XGBoost IPSW+Isotonic (Val PR-AUC = 0.5520 | Test PR-AUC = 0.4891)"]
        M3["Motor 3: Empirical Bayes Shrinkage (m0=45) + 90% LCB + Curva Hill (0-100, Sin Tope 98.5)<br/>TreeSHAP C++ Nativo Unificado + Spearman ρ = 0.747 vs. Realidad en Test"]
        P0 --> M2 & M1
        M2 -->|P2 Out-of-Fold| M1
        M1 & M2 --> M3
    end

    DATA --> B2C
    DATA --> B2B
```

---

# PARTE I: Sistema Recomendador Híbrido `v13.0` (`CF 100%` + `LambdaMART` + Decaimiento Exponencial)

El motor recomendador ([src/stage5_recommender.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/stage5_recommender.py) + [src/actor_graph.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/actor_graph.py)) indexa **`66.676` películas y series** (`>= 500` votos) y resuelve cada consulta en **`< 5 ms`**.

## 1. Arquitectura y Mejoras `v13.0` del Recomendador

1. **Doble Espacio Vectorial TF-IDF L2 Uniforme (`meta_tfidf` 30k + `syn_tfidf` 12k) y `TruncatedSVD` (`96d`):** Separa metadatos universales (`100%` de cobertura) de las sinopsis cacheadas para no penalizar la norma $\ell_2$ del *long-tail* internacional.
2. **Proyección Colaborativa Cold-Start al `100%` de Películas y Series (`cf_projected_matrix` $\in \mathbb{R}^{66.676 \times 64}$):**
   * Los vectores nativos `SVD 64d` de MovieLens cubren `8.042` largometrajes (`12,1%`, sin series de TV).
   * En `v13.0`, las restantes **`58.634` obras (incluyendo el `100%` de las series `tvSeries`/`tvMiniSeries` y el cine regional reciente)** se proyectan al espacio colaborativo humano mediante **k-NN Coseno ponderado ($K=12$, pesos $w_{ij}^2$)** sobre las anclas MovieLens en `LSA 96d`, ponderado por un vector de certeza `cf_confidence` (`1,0` en anclas nativas; `[0,15 ; 0,55]` en ítems proyectados).
3. **Decaimiento Temporal Exponencial Intra-Sesión ($e^{-\lambda \Delta t}$):**
   * Tanto en la secuencia cronológica de títulos vistos ($\lambda = 0,24$, $w_k \propto e^{-0,24(L-1-k)}$) como en el tiempo real entre interacciones en [server.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/server.py) ($e^{-0,08\,\Delta t_{\text{horas}}}$), los últimos favoritos del usuario guían la intención actual y se captura además la similitud máxima ítem-a-ítem contra la obra más reciente (`sim_cf_last`, `sim_cf_max`).
4. **Re-Ranking Supervisado *Learning-to-Rank* (`LightGBM LambdaMART`):**
   * Reemplaza los pesos lineales heurísticos fijos entrenando `LGBMRanker(objective="lambdarank", metric="ndcg", eval_at=[10])` sobre **`12` features candidato-usuario** utilizando **exclusivamente las sesiones humanas de MovieLens disjuntas de los `400` usuarios de prueba (`valid_sessions[400:]`)**, garantizando **0% de fuga de usuarios y 0% de fuga de ítems target**.

## 2. Métricas Auditadas del Recomendador `v13.0` (`400` Usuarios Humanos Reales de MovieLens)

Evaluado en [src/evaluate_recommender.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/evaluate_recommender.py) bajo protocolo **Zero-Leakage Temporal Leave-One-Out** sobre **`400` usuarios reales** frente a **`8.042` películas candidatas** (azar en `Top 10` $= 0,124\%$):

| Arquitectura Evaluada | `Recall@10` (Hit Rate) | `NDCG@10` (Calidad de Orden) | `MAP / PR-AUC` Global | `Recall@50` | `Recall@100` | Diversidad Intra-Lista (`ILD`) | Cobertura CF Catálogo Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline: Solo Géneros** | 0,50% | 0,0018 | 0,00357 | 3,25% | 6,00% | 6,5% | 0,0% |
| **2. Baseline: Popularidad Global Pura** | 2,75% | 0,0163 | 0,01832 | 8,50% | 14,50% | 71,9% | 0,0% *(0,16% cob. catálogo)* |
| **3. Intermedio: Contenido Dual TF-IDF + SVD + Grafo 2-Hop** | 3,75% | 0,0248 | 0,02488 | 8,50% | 12,00% | 24,2% | 0,0% |
| **4. Campeón `v13.0`: CF 100% + LambdaMART + Recency Decay + Grafo** | **5,75%** | **0,0290** | **0,02789** | **17,00%** | **25,75%** | **53,4%** | **100,0% (`66.676` obras)** |

* **`11,5x` más `Recall@10` y `16,1x` más `NDCG@10`** que un recomendador basado en géneros, y **`2,09x` (`+109%`) por encima de Popularidad Global**, con **`101x` más cobertura de catálogo** (`16,20%` vs `0,16%`).
* En exploración amplia (`Recall@100`), recupera el **`25,75%`** (más de **1 de cada 4** películas favoritas futuras reales de las personas evaluadas).

![Curva PR-AUC Recomendador Usuarios](output/figures/9_curva_pr_auc_recomendador_usuarios.png)

---

# PARTE II: Pipeline Dual de Machine Learning `v13.0` y Motor de Inversión por País

Implementado en [src/investment_ml_model.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/investment_ml_model.py), resuelve los 6 desafíos metodológicos clásicos de predicción ex-ante en la industria audiovisual:

## Etapa 1: Targets Ajustados por Exposición, Corrección de Supervivencia `IPSW` y Cero Fuga

1. **Normalización por Exposición de Cohorte (`53.393` obras `2015–2023`):**
   Para evitar la *censura por derecha* sobre estrenos recientes (`2022–2023`, que tuvieron menos meses para acumular votos o mercados que una obra de `2016`), escalamos el umbral de masa crítica por la ventana de exposición $A_t = \max(1,5;\; 2024,5 - \text{startYear}_i)$:
   * $Y_{\text{success}, i} = \mathbb{I}\big(\text{in\_netflix\_top10}_i = 1 \;\lor\; (\text{bayesian\_rating}_i \ge 6,85 \;\land\; \text{numVotes}_i \ge \min(1500, \max(650, 260\,A_t)))\big)$ (`Prevalencia = 16,10%`).
   * $Y_{\text{intl}, i} = \mathbb{I}\big(\text{num\_regiones}_i \ge R_{\min}(t) \;\lor\; \text{netflix\_paises\_alcanzados}_i \ge 5\big)$ (`Prevalencia = 36,56%`).
2. **Eliminación de las 11 Columnas Post-Estreno + Eliminación de `startYear` Crudo + Cero Fuga de Caché TMDB:**
   * Se bloquean las 11 variables post-estreno (`bayesian_rating`, `numVotes`, `num_regiones`, `in_netflix_top10`, etc.).
   * **Se elimina `startYear` crudo de `ColumnTransformer`:** Los árboles ya no memorizan años calendario (`2020`, `2022`) y extrapolan limpiamente a proyectos futuros (`2025+`).
   * **Cero lectura de presupuestos o sinopsis individuales de `tmdb_titles_cache.json` en $X$:** El presupuesto ex-ante se calcula con una **ecuación hedónica 100% uniforme** (`Tramo Macro × Formato × Escala de Género`) y `pitch_text` usa **`primaryTitle + originalTitle + genres + titleType` (`100%` de cobertura)**, eliminando cualquier señal espuria por disponibilidad en caché (*Missingness-as-Signal*).
3. **Corrección de Sesgo de Supervivencia `IPSW` (Heckman Etapa-0 sobre `311.017` Obras Crudas):**
   * Cruzando contra las **`311.017` películas y series no adultas de `title_basics` (`2015–2023`)** (excluyendo los IDs de `Validation` y `Test`), un modelo logístico Etapa-0 estima la propensión de visibilidad $\hat{P}(\text{Seleccionada} \mid X_{\text{stage0}})$ (tasa observada `12,67%`) y pondera `Train` mediante pesos estabilizados $\tilde{w}_i^{\text{IPSW}} \times w_i^{\text{Capital}} \in [0,582 ;\; 3,556]$.
4. **Indexación Canónica por `nconst` (`nm...`) + Rescate de Cold-Start con Guionistas (`writers`) e IP:**
   * Extraídos desde `title.crew.tsv.gz` y `title.principals.tsv.gz`: **`99,14%` de `director_nconsts`**, **`93,39%` de `writer_nconsts`** y **`92,81%` de `actor nconsts`** (cero colisión de homónimos).
   * De los `15.960` proyectos en `Train` con director debutante, **`4.044` (`25,3%`) quedan rescatados directamente por el historial real ex-ante de su Guionista (`wri_prior_succ_rate`, `wri_prior_intl_rate`)**, complementado por `is_writer_director_auteur`, `is_sequel_or_franchise_ip` y `has_distinct_original_title`.

| Partición Estratificada | Proporción | Filas | Prevalencia `y_success` (M1) | Prevalencia `y_intl` (M2) | Rol Estricto |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Train`** | **70,0%** | `37.375` | `16,10%` | `36,56%` | Ajuste de `Pipelines`, `5-Fold CV`, Etapa-0 `IPSW`, `Isotonic OOF` y `Stacking`. |
| **`Validation`** | **15,0%** | `8.009` | `16,11%` | `36,56%` | Verificación de outliers, comparación de familias y umbrales óptimos $\tau^*$. |
| **`Test` (Reservado)** | **15,0%** | `8.009` | `16,09%` | `36,56%` | Evaluación final única y contraste empírico de inversión por país. |

---

## Etapa 2: Diagnóstico y Tratamiento de Outliers (Únicamente sobre `Train 70%`)

| Variable Numérica (en `Train`) | Nulos (`Train`) | Mín / Mediana / Máx | Cotas IQR (`Train`) | Outliers IQR (%) | Diagnóstico de Naturaleza | Estrategia Aplicada en `Pipeline` |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`runtimeMinutes`** | `1.746` | `1,0` / `93,0` / `1.611,0` | `[38,0 ; 150,0]` | `2.226` (`6,25%`) | **Error de Carga / Registro:** Cortos o temporadas completas mal cargadas en IMDb. | `< 20m` o `> 300m` $\to$ `NaN` + Mediana con indicador + Winsorización IQR + `RobustScaler`. |
| **`est_budget_usd2024_m`** | `0` | `1,16` / `12,76` / `41,20` | `[-17,7 ; 45,82]` | `0` (`0,00%`) | **Presupuesto Hedónico Ex-Ante Uniforme:** 100% libre de asimetría de caché TMDB. | Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`dir_prior_titles`** | `0` | `0,0` / `1,0` / `87,0` | `[-4,5 ; 7,5]` | `3.473` (`9,29%`) | **Extremo Real de Carrera (`director nconst`):** Directores veteranos prolíficos. | Conservar fila + Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`wri_prior_titles`** | `0` | `0,0` / `1,0` / `145,0` | `[-4,5 ; 7,5]` | `3.732` (`9,99%`) | **Extremo Real de Guion (`writer nconst`):** Showrunners y guionistas prolíficos. | Conservar fila + Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`cast_graph_degree_prior`** | `0` | `0,0` / `9,0` / `441,0` | `[-55,5 ; 92,5]` | `2.790` (`7,46%`) | **Extremo Real de Red (`actor nconst`):** Actores puente conectados (`< startYear`). | Conservar fila + Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| **`dir + wri prior rates`** | `15.960` | `0,006` / `0,103` / `0,879` | `[0,00 ; 0,45]` | `0` (`0,00%`) | **Cold-Start Parcial:** `4.044` directores debutantes rescatados por historial del Guionista. | Rescate por `wri_prior_succ_rate` + Indicador Debut + `Pitch SVD 10d`. |

* **Ablación en `Validation (15%)` (`LogisticRegression L2`):** El tratamiento diferenciado mejora **`PR-AUC` de `0,5248` a `0,5342` (`+0,94 pp`)**, **`ROC-AUC` de `0,8213` a `0,8293`**, **`F1` de `0,5208` a `0,5314`** y reduce **`Log-Loss` de `0,3394` a `0,3348`**.

![Diagnóstico y Tratamiento de Outliers en Train](output/figures/4_analisis_y_tratamiento_outliers_train.png)

---

## Etapa 3: `Stratified 5-Fold CV` (`Train 70%`), Recalibración `Isotonic OOF` y `Validation (15%)`

Dado que los modelos arbóreos se entrenan con `sample_weight = IPSW × Capital`, las probabilidades crudas se recalibran post-hoc mediante **`IsotonicRegression` ajustada 100% sobre las predicciones Out-of-Fold (`5-Fold`) de `Train`** (cero fuga de `Validation` o `Test`).

### 3.1. Modelo 1: Predicción de Éxito (`Base = 0,1611`)

| Familia / Algoritmo (`Country-Blind` v13) | **`5-Fold CV PR-AUC` ($\mu \pm \sigma$)** | `ROC-AUC` (Val) ↑ | **`PR-AUC` (Val) ↑** | `F1-Score` ↑ | `Precision` ↑ | `Recall` ↑ | `Log-Loss` ↓ | `Brier` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. **Regresión Logística (L2)** *(Baseline Lineal)* | `0,4918 ± 0,0108` | 0,8293 | 0,5342 | 0,5314 | 0,4702 | **0,6109** | 0,3348 | 0,1016 |
| 2. **Decision Tree (CART)** *(Árbol Individual)* | `0,4386 ± 0,0065` | 0,8026 | 0,4613 | 0,5023 | 0,4619 | 0,5504 | 0,3522 | 0,1076 |
| 3. **Random Forest (220 Árboles)** *(Bagging)* | `0,5045 ± 0,0059` | 0,8360 | 0,5344 | 0,5470 | 0,5122 | 0,5868 | 0,3296 | 0,1000 |
| 4. **🏆 XGBoost (IPSW + Cost GBDT)** *(Campeón M1)* | **`0,5174 ± 0,0067`** | **0,8472** | **0,5520** | 0,5556 | **0,5442** | 0,5674 | 0,3234 | **0,0978** |
| 5. **LightGBM (IPSW + Cost Leaf-Wise)** *(GBDT)* | **`0,5203 ± 0,0056`** | 0,8458 | 0,5509 | **0,5568** | 0,5166 | 0,6039 | **0,3223** | 0,0979 |

### 3.2. Modelo 2: Predicción de Internacionalización (`Base = 0,3656`)

| Familia / Algoritmo (`Country-Blind` v13) | **`5-Fold CV PR-AUC` ($\mu \pm \sigma$)** | `ROC-AUC` (Val) ↑ | **`PR-AUC` (Val) ↑** | `F1-Score` ↑ | `Precision` ↑ | `Recall` ↑ | `Log-Loss` ↓ | `Brier` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. **Regresión Logística (L2)** *(Baseline Lineal)* | `0,7784 ± 0,0083` | 0,8456 | 0,7967 | 0,7046 | 0,6665 | 0,7473 | 0,4523 | 0,1467 |
| 2. **Decision Tree (CART)** *(Árbol Individual)* | `0,7480 ± 0,0104` | 0,8313 | 0,7582 | 0,6931 | 0,6936 | 0,6926 | 0,4726 | 0,1540 |
| 3. **Random Forest (220 Árboles)** *(Bagging)* | `0,7892 ± 0,0089` | 0,8498 | 0,7975 | 0,7071 | 0,6722 | 0,7459 | 0,4457 | 0,1441 |
| 4. **XGBoost (IPSW + Cost GBDT)** *(Depth-Wise)* | `0,8010 ± 0,0087` | 0,8650 | 0,8141 | **0,7227** | **0,7045** | 0,7418 | 0,4280 | 0,1375 |
| 5. **🏆 LightGBM (IPSW + Cost Leaf-Wise)** *(Campeón M2)* | **`0,8050 ± 0,0074`** | **0,8668** | **0,8180** | 0,7226 | 0,6878 | **0,7613** | **0,4249** | **0,1366** |

![Barras Comparativas de Modelos en Validation](output/figures/5_comparacion_modelos_barras_metricas.png)

![Curvas ROC y Precision-Recall Superpuestas en Validation](output/figures/6_curvas_roc_y_pr_validation.png)

---

## Etapa 4: Evaluación Única en `Test (15%)`, `Walk-Forward` sin `startYear` y `Motor 3 (EB-LCB)`

### 4.1. Métricas Finales en `Test (15%, N = 8.009)` con Campeones 100% Unificados (`Test == Simulador == TreeSHAP`)

| Tarea y Campeón Unificado (`v13.0`) | `ROC-AUC` (Test) | **`PR-AUC` (Test)** | Lift `PR-AUC` vs. Azar | `F1-Score` | `Precision` | `Recall` | `Log-Loss` | `Brier Score` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Modelo 1 (Éxito) — `XGBoost IPSW + Isotonic`** | **0,8239** | **0,4891** | **3,04x** *(vs 0,1609)* | **0,4962** | **0,4841** *(+4,6 pp vs v12)* | **0,5089** | **0,3420** | **0,1051** |
| **Modelo 2 (Internacional) — `LightGBM IPSW + Isotonic`** | **0,8663** | **0,8054** | **2,20x** *(vs 0,3656)* | **0,7270** | **0,6830** *(+1,8 pp vs v12)* | **0,7770** | **0,4295** | **0,1394** |

* **Mayor Precisión de Capital (`48,41%` en M1, `+4,57 pp` respecto a `v12`):** Al eliminar la fuga de caché TMDB, sumar guionistas canónicos (`writers`) y recalibrar isotónicamente, los falsos positivos en `Test` caen de `957` a **`699`** (`-27%` menos falsos positivos financiados), mientras que en Modelo 2 el `PR-AUC` en `Test` sube a **`0,8054`** y el `F1` sube a **`0,7270`**.
* **Impulsores Exactos `TreeSHAP` C++ Nativos en `Test`:**
  * **Modelo 1 (`XGBoost` nativo):** `Afinidad Ecosistema×Género` (`0,3112`), `Duración (min)` (`0,3098`), `Tasa Éxito Previa Director` (`0,2690`), `Tasa Éxito Previa Elenco` (`0,1996`), **`Tasa Éxito Previa Guionista` (`0,1718`, #5 global)**, `Hibridación de Géneros` (`0,1676`), `Formato Película` (`0,1332`), `Presupuesto Hedónico Ex-Ante` (`0,1318`), **`Título Original en Idioma Nativo` (`0,1313`)**.
  * **Modelo 2 (`LightGBM` nativo):** `Afinidad Ecosistema×Género (Intl)` (`0,5130`), `Tasa Exportación Director` (`0,4184`), `Tasa Exportación Elenco` (`0,4167`), **`Tasa Exportación Guionista` (`0,2824`, #4 global)**, **`Título Original en Idioma Nativo` (`0,2272`, #5 global)**.

### 4.2. Validación Temporal `Walk-Forward` (Sin `startYear` Crudo) y `GroupKFold` en Países Nuevos

Al eliminar `startYear` crudo de $X$ y corregir la censura por derecha, **las 4 ventanas temporales `Walk-Forward` mejoran simultáneamente** (destacando el salto de **`+7,54 pp` en `2023`** para Internacionalización y **`+2,22 pp`** para Éxito):

| Ventana de Entrenamiento | Año Futuro Evaluado | Obras `Train` | Obras `Test` | `PR-AUC` Modelo 1 (Éxito) | `ROC-AUC` M1 | `PR-AUC` Modelo 2 (Intl) | `ROC-AUC` M2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2015–2019` | **`2020`** | 29.023 | 5.188 | **0,5049** | 0,8321 | **0,7994** | 0,8569 |
| `2015–2020` | **`2021`** | 34.211 | 5.825 | **0,5481** | 0,8085 | **0,8125** | 0,8446 |
| `2015–2021` | **`2022`** | 40.036 | 6.726 | **0,5662** | 0,8058 | **0,8873** | 0,8347 |
| `2015–2022` | **`2023`** | 46.762 | 6.631 | **0,4854** | 0,7927 | **0,8695** | 0,8568 |

* **Ablación `Country-Blind` en Países Nunca Vistos (`GroupKFold`, `K=5`):** Reduce la brecha de sobreajuste un **`-10,3%`** (`0,1230 → 0,1103`), mejora el **`PR-AUC` en países nuevos de `0,4544` a `0,4820` (`+2,76 pp`)** y reduce el `Log-Loss` de `0,3600` a **`0,3497`**.
* **Stacking Classifier Chain + Isotonic OOF:** Reduce el `Joint Brier Score` en `Validation` de `0,07476` a **`0,07415`**.

![Matrices de Confusión y Calibración en Test](output/figures/7_matrices_confusion_y_calibracion_test.png)

---

### 4.3. Motor 3 (`v13.0`): Contracción Jerárquica `Empirical Bayes + 90% LCB` sin Tope `98,5`

En lugar de truncar scores en `98,5` o inflar muestras pequeñas, para cada país abierto $c$ con $N_c$ obras en `Test` aplicamos **Contracción Jerárquica Empirical Bayes ($m_0 = 45$)** hacia el prior global $\mu_0$ y tomamos la **Cota Inferior de Confianza al 90% (`LCB`)**:
$$\hat{\mu}_{c,\text{EB}} = \frac{N_c\,\bar{S}_{c,\text{Top30\%}} + m_0\,\mu_{0,\text{Top30\%}}}{N_c + m_0}, \qquad \text{LCB}_c = \hat{\mu}_{c,\text{EB}} - 1,28\,\sqrt{\frac{\hat{\sigma}_{c}^2 + 0,015}{N_c + m_0}}$$
Luego ponderamos la utilidad $U_c$ por eficiencia de costos CPI-2024, corrección de sesgo IMDb/ITU, escala conectada y filtro regulatorio SVOD (`0` para `CN`, `RU`, `IR`), proyectándola con una **curva monótona suave de Hill** $\text{Score}_c = 100 \cdot \frac{U_c^{1,35}}{U_c^{1,35} + 0,175^{1,35}} \in (0, 100)$ sin empates artificiales.

* **Salto en Correlación Fuera de Muestra con la Realidad en `Test`:** **`Spearman ρ = 0,747`** (`+10,6 pp` frente al `0,641` de `v12.0`).

| Ranking ML | País Recomendado | Obras en `Test (15%)` | Costo Mediano (`USD 2024`) | Score Hill EB-LCB (`0–100`) | Éxito + Intl Predicho (`EB` Media) | **Éxito + Intl REAL en `Test` (Media)** | **Éxito + Intl REAL en `Test` (*Top 30%*)** | **Horas Reales Netflix Top 10 en `Test`** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **IN - India** | 1.475 | USD 6,12M | **86,41** | `26,27%` | **`23,39%`** | **`53,27%`** | **3.243,0 M h** |
| **#2** | **TR - Turquía** | 163 | USD 2,97M | **79,94** | `19,14%` | **`22,70%`** | **`53,06%`** | **69,0 M h** |
| **#3** | **KR - Corea del Sur** | 84 | USD 9,82M | **74,34** | `21,26%` | **`23,81%`** | **`50,00%`** | **774,5 M h** |
| **#4** | **JP - Japón** | 1.051 | USD 16,50M | **73,22** | `17,03%` | **`18,46%`** | **`42,41%`** | **553,7 M h** |
| **#5** | **ID - Indonesia** | 33 | USD 2,30M | **70,72** | `10,26%` | **`12,12%`** | **`30,00%`** | **13,1 M h** |
| **#6** | **PH - Filipinas** | 32 | USD 2,00M | **70,71** | `12,21%` | **`12,50%`** *(error 0,29 pp)* | **`20,00%`** | 0,0 M h |
| **#7** | **AR - Argentina** | 117 | USD 3,98M | **68,86** | `15,39%` | **`23,08%`** | **`47,22%`** | **105,2 M h** |
| **#8** | **MX - México** | 38 | USD 6,24M | **64,43** | `10,34%` | **`2,63%`** | **`8,33%`** | 0,0 M h |
| **#9** | **BR - Brasil** | 224 | USD 4,97M | **63,27** | `8,70%` | **`4,46%`** | **`10,29%`** | **183,1 M h** |
| **#10** | **NZ - Nueva Zelanda** | 31 | USD 3,50M | **62,18** | `12,20%` | **`9,68%`** | **`20,00%`** | 0,0 M h |

![Contraste Países Recomendados vs Realidad en Test](output/figures/8_contraste_inversion_paises_test_vs_realidad.png)

---

# PARTE III: Arquitectura de Interfaz Minimalista Centrada en Títulos (`v13.0`)

La interfaz ([web/index.html](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/web/index.html), [web/css/netflix.css](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/web/css/netflix.css), [web/js/app.js](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/web/js/app.js), [web/js/ui_helpers.js](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/web/js/ui_helpers.js) y [server.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/server.py)) aplica **divulgación progresiva (*Progressive Disclosure*)**:
* **Foco en Títulos:** Hero cinematográfico limpio, título siempre visible en reposo al pie de cada póster (`.card-resting-scrim`), hover depurado y pósters SVG editoriales centrados en el título.
* **Complejidad Bajo Demanda (`<details class="minimal-drawer">`):** Los bloques analíticos avanzados —incluyendo el **Simulador Greenlight `v13.0`** con selector independiente de **Guionista (`writers`)**, **Director (`nconst`)**, **Franquicia/IP** y barras **`TreeSHAP`** en vivo— permanecen plegados hasta que el usuario los abre.

---

## Reproducibilidad Completa desde Consola

```powershell
# 1. Enriquecer IDs canónicos nconst (directores y guionistas) + originalTitle uniforme:
python src/rebuild_directors_countries_and_cf.py --enrich-v13-only

# 2. Re-entrenar y evaluar Recomendador v13.0 (CF 100% + LambdaMART + Recency Decay):
python src/evaluate_recommender.py

# 3. Re-entrenar Pipeline ML v13.0 (5-Fold CV + IPSW + Writers + EB-LCB + Isotonic TreeSHAP):
python src/investment_ml_model.py

# 4. Regenerar las 9 visualizaciones estáticas a 300 DPI + Dashboard HTML (Storytelling with Data):
python src/generar_graficos.py
python src/swd_ml_figures.py

# 5. Ejecutar las 11 pruebas unitarias y de integración:
python -m unittest discover -s tests -v
```
