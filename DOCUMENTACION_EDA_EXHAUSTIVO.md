# Documentación Técnica Exhaustiva del Análisis Exploratorio de Datos (EDA)

> **Proyecto:** Sistema de Inteligencia de Inversión Audiovisual Global y Recomendación Transfronteriza (Netflix)
> **Versión Analítica:** `v13.0` (Auditoría Columnar DuckDB + Metodología Visual *Storytelling with Data*)
> **Universo Auditado:** `1.727.016` registros de audiencia IMDb • `1.130.064` obras audiovisuales filtradas • `12.907.920` tuplas regionales `title.akas` • `132.887` obras en Catálogo Maestro 1:1 • `6.002` entradas oficiales agregadas de Netflix Top 10 • `46` polos internacionales auditados en USD constantes de 2024 (CPI-U) e ITU.

---

## Índice General

1. [Resumen Ejecutivo y Objetivos del EDA](#1-resumen-ejecutivo-y-objetivos-del-eda)
2. [Arquitectura de Fuentes Primarias, Tipado Columnar y Perfil de Memoria](#2-arquitectura-de-fuentes-primarias-tipado-columnar-y-perfil-de-memoria)
3. [Cascada de Depuración Poblacional (Waterfall Funnel) y Prevención de Explosión Cartesiana 1:1](#3-cascada-de-depuración-poblacional-waterfall-funnel-y-prevención-de-explosión-cartesiana-11)
4. [Auditoría Taxonómica de Datos Faltantes (MCAR, MAR y MNAR)](#4-auditoría-taxonómica-de-datos-faltantes-mcar-mar-y-mnar)
5. [Análisis Univariado Cuantitativo Completo, Contracción Bayesiana y Leyes de Potencia](#5-análisis-univariado-cuantitativo-completo-contracción-bayesiana-y-leyes-de-potencia)
6. [Diagnóstico Forense y Tratamiento de Outliers (Errores de Carga vs. Extremos de Negocio)](#6-diagnóstico-forense-y-tratamiento-de-outliers-errores-de-carga-vs-extremos-de-negocio)
7. [Desambiguación Geográfica, Deflactación CPI-2024 y Sesgo de Selección IMDb/ITU](#7-desambiguación-geográfica-deflactación-cpi-2024-y-sesgo-de-selección-imdbitu)
8. [Análisis Bivariado, Dinámica por Eras Tecnológicas, Especialización Cultural e Inferencia Causal](#8-análisis-bivariado-dinámica-por-eras-tecnológicas-especialización-cultural-e-inferencia-causal)
9. [Trazabilidad Directa del EDA hacia la Arquitectura de Machine Learning y Recomendación (`v13.0`)](#9-trazabilidad-directa-del-eda-hacia-la-arquitectura-de-machine-learning-y-recomendación-v130)
10. [Catálogo de Visualizaciones Explicativas (*Storytelling with Data* — 300 DPI)](#10-catálogo-de-visualizaciones-explicativas-storytelling-with-data--300-dpi)

---

## 1. Resumen Ejecutivo y Objetivos del EDA

El Análisis Exploratorio de Datos (EDA) de este sistema fue diseñado con un estándar de auditoría econométrica y de ingeniería de datos para responder cinco preguntas críticas antes de entrenar cualquier algoritmo predictivo o motor de recomendación:

1. **Integridad Relacional y Grano Canónico (`1 fila = 1 tconst`):** ¿Cómo integrar más de **15,7 millones de registros relacionales** entre catálogos de metadatos (`title.basics`), votaciones (`title.ratings`), distribuciones regionales (`title.akas`), elencos/directores/guionistas (`title.principals`, `title.crew`, `name.basics`) y rankings semanales de consumo (`Netflix Top 10`) sin provocar explosiones cartesianas $N \times M$ por títulos u homónimos de personas?
2. **Sesgos de Origen y Cobertura (*Selection Bias & MNAR*):** ¿Qué distorsiones introducen el ordenamiento alfabético ISO de `title.akas`, los códigos geopolíticos extintos (`XWW`, `SUHH`, `YUCS`, `CSHH`, `DDDE`), la asimetría de penetración de votantes occidentales en IMDb frente a la población conectada a internet (ITU), y la cobertura selectiva de APIs externas como TMDB?
3. **Estabilidad Estadística en Colas Pesadas (*Heavy Tails*):** ¿Cómo evitar que micro-nichos con pocos votos (`100` votos y promedio `9,9`) dominen los rankings de calidad, y cómo modelar variables cuya distribución sigue leyes de potencia extremas (*Pareto*) donde el **1% superior concentra el 49,1% de todos los votos**?
4. **Separación entre Errores de Carga y Extremos Reales de Negocio:** ¿Qué valores extremos corresponden a corrupción de metadatos (ej. micro-cortos de `1 min` o sumas de temporadas enteras de telenovela cargadas como `1.611 min`) y cuáles representan fenómenos reales de alto valor estratégico (megaproducciones o *showrunners* prolíficos)?
5. **Prevención Estricta de Fuga de Información (*Data Leakage* Temporal y Post-Estreno):** ¿Qué variables del catálogo están contaminadas por información posterior al lanzamiento o por censura temporal de exposición entre cohortes (`2015` vs. `2023`)?

---

## 2. Arquitectura de Fuentes Primarias, Tipado Columnar y Perfil de Memoria

### 2.1 Inventario de Fuentes Crudas (`data/`)

El ecosistema ingesta **1.921,55 MB (~1,88 GB)** de archivos comprimidos y tablas de referencia macroeconómica ubicadas en `data/`:

| Fuente Primaria (`data/`) | Dominio de Información | Peso en Disco | Clave Primaria / Grano Crudo |
| :--- | :--- | :---: | :--- |
| `title.principals.tsv.gz` | Créditos principales de reparto y equipo por obra | `752,52 MB` | `(tconst, ordering)` $\to$ `nconst` |
| `title.akas.tsv.gz` | Títulos localizados, regiones ISO e idiomas de distribución | `495,92 MB` | `(titleId, ordering)` |
| `name.basics.tsv.gz` | Diccionario maestro de personas (actores, directores, guionistas) | `297,68 MB` | `nconst` |
| `title.basics.tsv.gz` | Metadatos base: tipo de obra, título primario/original, año, duración, géneros | `218,85 MB` | `tconst` |
| `title.crew.tsv.gz` | Vectores canónicos de directores y guionistas por título | `79,95 MB` | `tconst` $\to$ listas de `nconst` |
| `title.episode.tsv.gz` | Estructura jerárquica de temporadas y episodios de TV | `52,68 MB` | `tconst` $\to$ `parentTconst` |
| `netflix_top10_countries.tsv` | Rankings semanales oficiales Netflix Top 10 desglosados por país | `13,43 MB` | `(country_name, week, show_title)` |
| `title.ratings.tsv.gz` | Calificación media ponderada y conteo acumulado de votos IMDb | `8,32 MB` | `tconst` |
| `tmdb_titles_cache.json` | Auditoría financiera muestral (presupuestos y recaudación verificada) | `1,78 MB` | `tconst` (`1.976` títulos auditados) |
| `netflix_top10_global.tsv` | Horas vistas semanales globales oficiales publicadas por Netflix | `0,42 MB` | `(week, category, show_title)` |
| `macro_internet_population_reference.json` | Población conectada (ITU/Banco Mundial) e índice US BLS CPI-U (`1980–2024`) | `< 0,05 MB` | `codigo_pais` (ISO-3166-1 alpha-2) / `year` |

### 2.2 Ingesta Columnar *Out-of-Core* y *Downcasting* de Tipos (`output/parquet/`)

Cargar `title.principals.tsv.gz` (`752,52 MB` comprimido, > 3,5 GB descomprimido en RAM) o `title.akas.tsv.gz` (`495,92 MB` comprimido, > 2,4 GB en texto plano) mediante `pandas.read_csv()` satura la memoria volátil debido a la representación de punteros `PyObject` por celda de texto. En `src/stage1_ingestion.py` se implementó ingesta directa en C++ multihilo con **DuckDB** hacia almacenamiento columnar **Apache Parquet (compresión Snappy)** con *downcasting* explícito:

- `startYear`: convertido de cadena (`\N`) a entero corto con signo `SMALLINT` (`INT16`, rango `-32.768` a `32.767`, 2 bytes por fila).
- `runtimeMinutes` y `numVotes`: convertidos a `INTEGER` (`INT32`, 4 bytes por fila).
- `averageRating` y embeddings latentes `cf_0..cf_63`: almacenados en precisión simple `FLOAT` (`FLOAT32`, 4 bytes), reduciendo un **50%** la huella frente a `FLOAT64` sin pérdida de capacidad discriminativa.

| Tabla Parquet Generada (`output/parquet/`) | Filas Exactas | Columnas | Peso Parquet | Esquema Principal y Rol Analítico |
| :--- | :---: | :---: | :---: | :--- |
| `akas_aggregated.parquet` | `12.907.920` | `5` | `115,70 MB` | `tconst`, `num_regiones`, `num_idiomas`, `domestic_region`, `regiones_str` |
| `title_ratings.parquet` | `1.727.016` | `3` | `12,63 MB` | `tconst`, `averageRating (FLOAT)`, `numVotes (INT32)` (`0,79 s` de ingesta) |
| `title_basics.parquet` | `1.130.064` | `7` | `27,43 MB` | `tconst`, `titleType`, `primaryTitle`, `startYear (INT16)`, `runtimeMinutes (INT32)`, `genres` (`87,5%` menor que el `.tsv.gz` en `4,89 s`) |
| `series_episodes.parquet` | `1.002.770` | `5` | `15,26 MB` | `parentTconst`, `season_number`, `episode_number`, `episode_title`, `runtime_minutes` |
| `catalogo_internacional_master.parquet` | `132.887` | `19` | `9,36 MB` | Tabla maestra 1:1 limpia con país productor desambiguado, rating Bayesiano y horas Netflix Top 10 |
| `movie_cast.parquet` | `132.887` | `7` | `16,55 MB` | `tconst`, `actors_str`, `directors_str`, `writers_str`, `nconsts_str`, `director_nconsts_str`, `writer_nconsts_str` |
| `movielens_cf_embeddings.parquet` | `8.085` | `65` | `2,35 MB` | Factores latentes SVD `64d` (`FLOAT32`) de filtrado colaborativo humano MovieLens |
| `netflix_top10_aggregated.parquet` | `6.002` | `7` | `0,25 MB` | Títulos normalizados únicos en Top 10 con semanas, países alcanzados y horas vistas acumuladas |
| `ml_raw_anomalies_2015_2023.parquet` | `4.500` | `20` | `0,37 MB` | Muestra cruda `2015–2023` sin recorte previo de metraje para auditar limpieza de anomalías en Train |
| `movielens_eval_sessions.parquet` | `597` | `3` | `0,03 MB` | Sesiones humanas reales Leave-One-Out temporal (`history_tconsts` $\to$ `target_tconst`) |
| `country_genre_specialization.parquet` | `96` | `9` | `0,01 MB` | Matriz `12 Países × 8 Géneros` con índice compuesto de ventaja comparativa cultural (`0–100`) |
| `international_hubs_metrics.parquet` | `46` | `12` | `0,01 MB` | Polos internacionales ($\ge 25$ obras, excl. `US`/`GB`) con *Rating Lift*, *Reach Lift* y estrategia |
| `country_financials_and_bias.parquet` | `46` | `8` | `0,01 MB` | Costo mediano USD 2024 (CPI-U), ROI mediano, índice de penetración IMDb/ITU y eficiencia `Horas/USD 1M` |
| `country_ml_greenlight_scores.parquet` | `29` | `17` | `0,01 MB` | Ranking final Motor 3 (`Empirical Bayes m0=45` + `90% LCB` + contraste real en Test `15%`) |

---

## 3. Cascada de Depuración Poblacional (*Waterfall Funnel*) y Prevención de Explosión Cartesiana 1:1

### 3.1 Embudo Cuantitativo Exacto de Retención Poblacional

El filtrado desde el catálogo bruto hasta los subconjuntos especializados de inferencia causal, Machine Learning ex-ante y recomendación personalizada sigue una cascada determinística auditada:

```mermaid
flowchart TD
    A["IMDb title.basics filtrado por formato comercial no-adulto<br/>1.130.064 obras (751.819 movie | 304.749 tvSeries | 73.496 tvMiniSeries)"] --> B["Filtro de ventana histórica moderna (1970–2024) + metraje válido [40, 240] min"]
    B --> C["Cruce 1:1 con title.ratings (1.727.016 calificaciones) y umbral numVotes >= 100<br/>Catálogo Maestro Internacional: 132.887 obras (11,76% de retención)"]
    C --> D["Cruce canónico 1:1 con title.akas (12,91M filas) y Netflix Top 10 (6.002 títulos)<br/>0 duplicados | 0 códigos XWW | 1.281 obras canónicas con horas globales Top 10"]
    D --> E1["Etapa 3–4: Auditoría Macro, Causal CEM y Polos de Inversión<br/>123.709 obras por era (1980–2024) | 46 países con >= 25 obras (2015–2024)"]
    D --> E2["Etapa 5: Motor Híbrido de Recomendación al Usuario<br/>66.676 películas y series con masa crítica + Proyección CF 64d al 100%"]
    D --> E3["Pipeline ML Ex-Ante (2015–2023): 48.893 obras maestras + 4.500 anomalías crudas<br/>Corpus ML = 53.393 obras ponderadas por Etapa-0 IPSW sobre 311.017 obras brutas"]
```

| Nivel del Embudo Poblacional | Conteo Exacto (`N`) | % sobre `title_basics` | % sobre Nivel Previo | Regla Técnica Aplicada y Justificación Estadística |
| :--- | :---: | :---: | :---: | :--- |
| **1. Universo Base Comprimido (`title_basics`)** | `1.130.064` | `100,00%` | `100,00%` | Exclusión de `isAdult = 1`, videojuegos, cortos sueltos (`short`) y episodios individuales (`tvEpisode`). |
| **2. Subconjunto `1980–2024` en `title_basics`** | `731.864` | `64,76%` | `64,76%` | Obras estrenadas en las 4 eras tecnológicas auditadas (VHS, DVD, Streaming Inicial, Global SVOD). |
| **3. Obras `1980–2024` con Rating Registrado** | `371.676` | `32,89%` | `50,78%` | Cruce interno (`INNER JOIN`) por `tconst` contra `title_ratings.parquet` (`1.727.016` registros). |
| **4. Catálogo Maestro Final (`1970–2024`)** | **`132.887`** | **`11,76%`** | `35,75%` | Exige `numVotes >= 100` y `runtimeMinutes` en `[40, 240]` (`117.850` películas, `11.631` series, `3.406` miniseries). |
| **5. Universo Activo del Recomendador (Etapa 5)** | **`66.676`** | `5,90%` | `50,18%` | Películas y series (`movie`, `tvSeries`) de alta señal con representación dual TF-IDF, Grafo 2-Hop y CF `64d` proyectado al `100%`. |
| **6. Universo Bruto `2015–2023` (Etapa-0 IPSW)** | **`311.017`** | `27,52%` | — | Todas las obras `2015–2023` en `title_basics` (`172.766` cine, `105.626` series, `32.625` miniseries) usadas para estimar sesgo de supervivencia Heckman/IPSW. |
| **7. Corpus de Entrenamiento/Evaluación ML (`2015–2023`)** | **`53.393`** | `4,72%` | `17,17%` (de Etapa-0) | `48.893` obras maestras `2015–2023` + `4.500` registros crudos con anomalías de metraje; particionado `70/15/15` (`37.375` Train / `8.009` Val / `8.009` Test). |

### 3.2 Auditoría Forense de Homónimos: Prevención de Explosión Cartesiana en Títulos y Personas

Uno de los hallazgos más críticos del EDA fue cuantificar la magnitud real de la **colisión por homonimia** tanto en obras como en creadores:

1. **Colisión de Títulos al cruzar IMDb con Netflix Top 10 (que carece de `tconst`):**
   - Sobre `956.427` títulos normalizados distintos (`LOWER(TRIM(primaryTitle))`) en `title_basics.parquet`, existen exactamente **`72.058` títulos homónimos** que agrupan a **`245.695` obras distintas (`21,74%` del universo base)**, llegando hasta **87 obras diferentes con el mismo nombre**:

   | Título Normalizado | Obras Distintas en `title_basics` | Votos de la Obra Canónica #1 | Riesgo sin Desambiguación `ROW_NUMBER()` |
   | :--- | :---: | :---: | :--- |
   | `"home"` | `87` obras | `123.428` votos | Multiplicaría por `87x` las horas vistas de Netflix Top 10 e imputaría las horas a `86` cortos/películas homónimas equivocadas. |
   | `"alone"` | `72` obras | `37.190` votos | Multiplicaría por `72x` las métricas semanales y contaminaría múltiples países de origen simultáneamente. |
   | `"dark"` | `16` obras | `566.966` votos | Mezclaría la serie alemana *Dark* (`DE`) con `15` largometrajes homónimos anglosajones y asiáticos. |
   | `"crash"` | `14` obras | `465.235` votos | Confundiría el K-Drama *Crash Landing on You / Crash* con películas estadounidenses homónimas de 1996 y 2004. |
   | `"the office"` | `11` obras | `857.519` votos | Cruzaría adaptaciones regionales británica, estadounidense, india y polaca bajo una misma bolsa de horas. |
   | `"you"` | `10` obras | `378.205` votos | Asignaría cientos de millones de horas de la serie *You* (`tt7335184`) a `9` películas independientes homónimas. |

   - **Solución Implementada (`src/stage2_cleaning.py`):** Pre-agregación estricta de `title.akas` a grano `tconst` antes del `LEFT JOIN`, y partición analítica `ROW_NUMBER() OVER (PARTITION BY clean_title, is_tv_format ORDER BY numVotes DESC)` para adjudicar la huella de Netflix Top 10 **únicamente al candidato canónico `rn = 1`** compatible en formato (`Films` vs. `TV`) y ventana temporal. Resultado verificado por test unitario: **`0` filas duplicadas** en `catalogo_internacional_master.parquet` (`COUNT(*) == COUNT(DISTINCT tconst) == 132.887`).

2. **Colisión de Nombres de Directores y Guionistas (`directors_str` vs. `director_nconsts_str`):**
   - Al auditar `movie_cast.parquet` (`132.887` obras), se identificaron `66.428` cadenas de nombre de director distintas, pero **`81.600` identificadores alfanuméricos únicos `nconst`** en `title.crew.tsv.gz`.
   - Exactamente **`9.279` nombres de directores (`13,97%`) presentan ambigüedad u homonimia** (incluyendo seudónimos gremiales como `"Alan Smithee"` asociado a `19` IDs distintos, y decenas de homónimos reales entre industrias de EE. UU., Reino Unido, India y Corea).
   - **Impacto en ML:** Calcular el historial ex-ante (`director_prior_works`, `director_prior_hit_rate`) sobre cadenas de texto fusionaba filmografías de personas distintas. La migración en `v13.0` a los IDs canónicos `director_nconsts_str` y `writer_nconsts_str` erradicó el 100% de esta contaminación.

---

## 4. Auditoría Taxonómica de Datos Faltantes (MCAR, MAR y MNAR)

Siguiendo la taxonomía formal de Rubin (1976), cada valor faltante en los datasets fue clasificado según su mecanismo generador (*Missing Completely At Random*, *Missing At Random* o *Missing Not At Random*) para evitar imputaciones ingenuas que inyecten fuga de información:

### 4.1 Perfil Cuantitativo de Completitud antes y después de la Depuración

| Variable / Atributo | Nulos en `title_basics` Crudo (`N = 1.130.064`) | Nulos en `catalogo_master` + `movie_cast` (`N = 132.887`) | Clasificación de Rubin | Diagnóstico y Tratamiento Aplicado |
| :--- | :---: | :---: | :---: | :--- |
| `primaryTitle` / `originalTitle` | `0` (`0,00%`) | `0` (`0,00%`) | Completo | `originalTitle` enriquecido al `100%` desde `title.basics.tsv.gz` para inferencia lingüística y semántica SVD. |
| `startYear` | `144.578` (`12,79%`) | `0` (`0,00%`) | **MAR** (Proyectos en desarrollo/anunciados sin estreno) | Descartados del universo histórico estrenado; en ML `startYear` crudo se excluye de $X$ para evitar fuga temporal. |
| `runtimeMinutes` | `508.971` (`45,04%`) | `0` (`0,00%`) en maestro (`2.545` nulos en lote crudo de anomalías) | **MAR** (Dependiente de `titleType`: series vs. cine) | En el pipeline ML `RuntimeAnomalyCleaner` convierte errores (`<20` o `>300` min) en `NaN` e imputa la mediana sobre Train (`6,25%` ajustado). |
| `genres` | `105.382` (`9,33%`) | `174` (`0,13%`) | **MCAR / MAR leve** | Codificado como categoría explícita `"Unknown"` dentro del `OneHotEncoder` / `TfidfVectorizer` ajustado solo en Train. |
| `domestic_region` (`UNKNOWN`/`XWW`) | No existe en `basics` | `15` `UNKNOWN` (`0,011%`) y **`0` `XWW` (`0,00%`)** | **MNAR corregido** | Resuelto vía motor de inferencia lingüística + título original (`stage2_cleaning.py`). |
| `director_nconsts_str` (`title.crew`) | — | `1.143` vacíos (`0,86%` faltante $\to$ **`99,14%` completo**) | **MAR** (Series corales y documentales de archivo) | Cuando está vacío o debuta (`0` obras previas), activa el respaldo ex-ante del guionista (`writer_nconsts_str`). |
| `writer_nconsts_str` (`title.crew`) | — | `8.786` vacíos (`6,61%` faltante $\to$ **`93,39%` completo**) | **MAR** (Documentales / realities sin guion ficcional) | Indicador estructural genuino de no-ficción; alimenta el rescate de *cold-start* de directores debutantes. |
| `actors_str` / `nconsts_str` | — | `12.163` vacíos (`9,15%` faltante $\to$ **`90,85%` completo**) | **MAR** (Documentales y animación sin reparto físico) | Modelado con suavizado de Laplace en el historial ex-ante del elenco y respaldo semántico SVD en el recomendador. |
| `netflix_horas_vistas` (`> 0`) | — | `131.606` sin entrada Top 10 (`1.281` con horas Top 10 = `0,96%`) | **MNAR censurado** (Solo existe desde jun-2021 y solo para el Top 10) | **Jamás se imputa como cero de consumo real**; se utiliza como validación externa y componente positivo del target de éxito junto a calidad/votos normalizados por cohorte. |

### 4.2 Demostración Empírica de Fuga MNAR en `tmdb_titles_cache.json`

Durante la auditoría del pipeline ML se evaluó la caché externa `data/tmdb_titles_cache.json` (`1.976` obras cacheadas, equivalente al `1,48%` del catálogo maestro, con apenas `0,19%` con `budget > 0` y `0,95%` con sinopsis `overview`). El cruce estadístico contra popularidad y éxito reveló un **mecanismo MNAR extremo impulsado por popularidad post-estreno**:

| Subpoblación del Catálogo Maestro (`N = 132.887`) | Presencia en `tmdb_titles_cache.json` | Asimetría Relativa (*Odds / Lift*) | Consecuencia si se usa en Features $X$ de ML |
| :--- | :---: | :---: | :--- |
| Obras **con** entrada en Netflix Top 10 (`N = 1.281`) | **`12,02%`** | **8,71x más probable** que obras fuera del Top 10 (`1,38%`) | El árbol GBDT aprende el atajo espurio `"tiene sinopsis/presupuesto en TMDB = éxito seguro"` (*Coverage Leakage*). |
| Obras con alta popularidad (`numVotes >= 25.000`) | **`11,58%`** | **22,71x más probable** que obras de nicho `< 5.000` votos (`0,51%`) | Fuga directa de popularidad futura hacia variables supuestamente ex-ante. |
| Producciones Anglosajonas (`US` / `GB`) con `budget > 0` | **`0,28%`** | **2,15x más cobertura** que producciones Internacionales No-Anglo (`0,13%`) | Sesga sistemáticamente la estimación financiera en contra de mercados emergentes. |

> **Decisión Arquitectónica Derivada del EDA (`v13.0`):** Se eliminó **100%** la lectura de `tmdb_titles_cache.json` dentro de las features $X$ del clasificador a nivel título. En su lugar, el presupuesto esperado ex-ante (`hedonic_log_budget`) se estima de manera **100% uniforme** sobre las `53.393` obras mediante una regresión hedónica ajustada exclusivamente en Train, y la representación semántica (`pitch_svd_0..9`) se extrae uniformemente sobre `primaryTitle + originalTitle + genres` con cobertura del `100,0%`.

---

## 5. Análisis Univariado Cuantitativo Completo, Contracción Bayesiana y Leyes de Potencia

### 5.1 Matriz Completa de Cuantiles y Momentos Estadísticos (`catalogo_internacional_master.parquet`, `N = 132.887`)

La siguiente tabla documenta los **14 estadísticos descriptivos exactos** calculados sobre el catálogo maestro integrado (y sobre la subpoblación con horas positivas en Netflix Top 10, `N = 1.281`):

| Variable Auditada | `N` Válido | Mín | `p1` | `p5` | `p25` (Q1) | Mediana (`p50`) | Media | Desv. Est. | `p75` (Q3) | `p95` | `p99` | Máx | `IQR` | Asimetría ($\gamma_1$) | Curtosis ($\gamma_2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `runtimeMinutes` (min) | `132.887` | `40,0` | `43,0` | `50,0` | `85,0` | **`95,0`** | `96,59` | `25,71` | `108,0` | `143,0` | `175,0` | `240,0` | `23,0` | `+0,74` | `+2,54` |
| `startYear` (año) | `132.887` | `1970` | `1971` | `1977` | `2000` | **`2012`** | `2007,38` | `14,29` | `2019` | `2023` | `2024` | `2024` | `19,0` | `-0,97` | `-0,04` |
| `averageRating` (crudo 1–10) | `132.887` | `1,00` | `2,40` | `3,50` | `5,20` | **`6,10`** | `5,96` | `1,34` | `6,90` | `7,90` | `8,50` | `9,90` | `1,70` | `-0,53` | `+0,10` |
| `bayesian_rating` ($WR$ 1–10) | `132.887` | `1,08` | `4,53` | `5,38` | `6,29` | **`6,63`** | `6,53` | **`0,62`** | `6,85` | `7,39` | `8,03` | `9,50` | **`0,56`** | `-1,06` | `+4,49` |
| `numVotes` (votos IMDb) | `132.887` | `100` | `103` | `115` | `205` | **`504`** | `10.014,6` | `63.598,0` | `1.950` | `30.736` | `214.109` | `3.259.227` | `1.745` | **`+18,08`** | **`+507,36`** |
| `num_regiones` (países `akas`) | `132.887` | `0` | `1` | `2` | `7` | **`10`** | `13,50` | `10,33` | `17` | `35` | `49` | `110` | `10,0` | `+1,57` | `+2,89` |
| `num_idiomas` (idiomas `akas`) | `132.887` | `0` | `0` | `0` | `1` | **`2`** | `2,49` | `2,30` | `3` | `7` | `11` | `56` | `2,0` | `+2,22` | `+10,02` |
| `netflix_horas_vistas` (M h, `>0`) | `1.281` | `1,13` | `1,56` | `2,69` | `8,55` | **`18,59`** | `61,25` | `168,37` | `48,00` | `206,16` | `786,14` | `2.967,98` | `39,45` | **`+8,93`** | **`+112,17`** |
| `netflix_semanas_top10` (`>0`) | `1.281` | `1` | `1` | `1` | `1` | **`2`** | `2,80` | `2,67` | `3` | `7` | `14,2` | `28` | `2,0` | `+3,86` | `+21,94` |

### 5.2 Estabilización de Varianza mediante Contracción Empírica Bayesiana ($WR$)

El análisis comparativo entre `averageRating` y `bayesian_rating` demuestra por qué usar el promedio aritmético crudo de IMDb invalida cualquier ranking internacional:
- En `averageRating` crudo, el percentil `p1` cae hasta `2,40` y el máximo llega a `9,90` (obras con apenas `100–150` votos coordinados por comunidades locales o el propio equipo de rodaje).
- Al aplicar el estimador de contracción empírica Bayesiana calibrado sobre la distribución global ($C = 6,82$, umbral de credibilidad $m = 1.002$ votos correspondiente al percentil 75):
  $$WR = \frac{v}{v + m} \cdot R + \frac{m}{v + m} \cdot C$$
  la desviación estándar transversal se reduce un **`53,5%`** (`1,340` $\to$ `0,623`) y el rango intercuartílico se contrae un **`67,1%`** (`1,70` $\to$ `0,56` puntos). Una obra con `100` votos y promedio crudo `9,90` es contraída automáticamente hacia $WR \approx 7,10$ hasta que demuestre tracción real de audiencia ($v \gg 1.002$), mientras que una obra maestra con `500.000` votos conserva intacta su calificación real.

### 5.3 Concentración Extrema tipo Ley de Potencia (*Power-Law / Pareto*)

Las métricas de atención y consumo exhiben colas derechas hiper-pesadas ($\gamma_1 = +18,08$ y $\gamma_2 = +507,36$ en `numVotes`, donde la media `10.014,6` es **19,9 veces mayor que la mediana `504`**):

- **Concentración de Votos IMDb (`N = 132.887`):**
  - El **Top 1% de los títulos (`1.328` obras)** concentra exactamente el **`49,10%`** de todos los votos emitidos en el planeta.
  - El **Top 5% (`6.644` obras)** concentra el **`81,44%`** de los votos totales.
  - El **Top 10% (`13.288` obras)** acumula el **`89,93%`** de los votos (dejando apenas el `10,07%` restante para el `90%` del catálogo).
- **Concentración de Horas Vistas en Netflix Top 10 (`N = 1.281` obras canónicas):**
  - El **Top 5% de los títulos del ranking** captura el **`47,88%`** de todas las horas vistas globales (`78.454,5 M` de horas).
  - El **Top 10% de los títulos** acumula el **`61,18%`** del consumo total.
  - A escala geográfica internacional (excluyendo `US`/`GB`), tan solo **3 países productores —India (`33.361 M` h), Corea del Sur (`7.203 M` h) y Japón (`6.021 M` h)— concentran el `83%` de las horas vistas del Top 12 internacional** (ver [3_top_paises_horas_netflix.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/3_top_paises_horas_netflix.png)).

![Concentración Pareto Top 3 Países Netflix Top 10](output/figures/3_top_paises_horas_netflix.png)

### 5.4 Heterogeneidad Estructural por Formato Audiovisual (`titleType`)

| Formato (`titleType`) | Obras en Catálogo Maestro | % del Catálogo | Rating Bayesiano Medio | Mediana de Regiones | Derrame $\ge 5$ Países | Horas Acumuladas Netflix Top 10 | % de Horas Totales |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`movie`** (Largometrajes) | `117.850` | `88,68%` | `6,478` | `10,0` | `84,12%` | `28.173,0 M` | `35,91%` |
| **`tvSeries`** (Series continuas) | `11.631` | `8,75%` | `6,935` | `12,0` | `83,39%` | **`41.351,7 M`** | **`52,71%`** |
| **`tvMiniSeries`** (Miniseries cerradas) | `3.406` | `2,56%` | **`7,050`** | **`14,0`** | **`89,31%`** | `8.929,8 M` | `11,38%` |

> **Hallazgo Estratégico de Formato:** Aunque las series y miniseries representan apenas el **`11,32%`** de los títulos del catálogo maestro (`15.037` obras), generan el **`64,09%` (`50.281,5 millones de horas`)** del tiempo total de visualización en Netflix Top 10. En particular, el formato **`tvMiniSeries`** exhibe la mayor calidad percibida (`7,050`) y la mayor tasa de exportación transfronteriza (`89,31%` en $\ge 5$ mercados) debido a su compromiso acotado de tiempo para audiencias extranjeras subtituladas/dobladas.

---

## 6. Diagnóstico Forense y Tratamiento de Outliers (Errores de Carga vs. Extremos de Negocio)

Para cumplir con el protocolo estricto *Zero Data Leakage*, el diagnóstico cuantitativo de valores atípicos para Machine Learning se ejecutó **exclusivamente sobre la partición de Train (`70%`, `N = 37.375` obras del período `2015–2023`)**, reincorporando explícitamente el lote crudo `ml_raw_anomalies_2015_2023.parquet` (`4.500` filas sin pre-recorte de metraje):

### 6.1 Tabla de Diagnóstico IQR y Z-Score en Train (`N = 37.375`)

| Variable Ex-Ante en Train (`70%`) | Nulos (`Train`) | Mín / Mediana / Máx | Cotas de Tukey `[Q1 - 1,5·IQR ; Q3 + 1,5·IQR]` | Outliers `IQR` (`n` y `%`) | Outliers `\|Z\| > 3` (`n` y `%`) | Naturaleza del Valor Extremo y Acción Aplicada |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `runtimeMinutes` (crudo pre-limpieza) | `1.746` | `1,0` / `93,0` / `1.611,0` | `[38,0 ; 150,0]` min | `2.226` (**`6,25%`**) | `150` (`0,42%`) | **Mixto:** `< 20 min` (`314` micro-cortos desde `1 min`) y `> 300 min` (`25` sumas de temporada completa hasta **`1.611 min`**) son **errores de carga** $\to$ convertidos a `NaN` + imputación mediana en Train; `[20, 38)` y `(150, 300]` se winsorizan suavemente a `[38, 150]` + `RobustScaler`. |
| `est_budget_usd2024_m` (USD 2024 M) | `0` | `1,16` / `12,76` / `41,20` | `[-17,70 ; 45,82]` | `0` (`0,00%`) | `54` (`0,14%`) | **Presupuesto Hedónico Ex-Ante Uniforme:** 100% libre de asimetría de caché TMDB; estabilizado con Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| `dir_prior_titles` (obras previas `< t`) | `0` | `0,0` / `1,0` / `87,0` | `[-4,5 ; 7,5]` obras | `3.473` (**`9,29%`**) | `689` (`1,84%`) | **Extremo Real de Carrera:** Directores prolíficos con hasta `87` créditos previos verificados por `director_nconst`. **No se descartan**; se aplica Winsorización `p99.5` + `log1p` + `RobustScaler`. |
| `wri_prior_titles` (guiones previos `< t`) | `0` | `0,0` / `1,0` / `145,0` | `[-4,5 ; 7,5]` obras | `3.732` (**`9,99%`**) | `648` (`1,73%`) | **Extremo Real de Guion:** *Showrunners* y guionistas con hasta `145` obras previas (`writer_nconst`), rescatando a `4.044` directores debutantes (`log1p` + `RobustScaler`). |
| `cast_graph_degree_prior` (red `< t`) | `0` | `0,0` / `9,0` / `441,0` | `[-55,5 ; 92,5]` enlaces | `2.790` (**`7,46%`**) | `752` (`2,01%`) | **Extremo Real de Red:** Actores puente (`actor nconst`) altamente conectados en el grafo previo a `startYear`. Se preserva mediante `log1p` + `RobustScaler`. |

### 6.2 Verificación Empírica del Tratamiento en Validation (`15%`, `N = 8.009`)

Como documenta visualmente [4_analisis_y_tratamiento_outliers_train.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/4_analisis_y_tratamiento_outliers_train.png), mantener una ablación controlada sobre el baseline lineal en Validation demostró que limpiar errores de metraje + winsorizar IQR + aplicar `log1p` sobre conteos reales:
- Eleva el **PR-AUC de Validation en `+0,94 puntos porcentuales`** (`0,5248` $\to$ `0,5342`).
- Eleva el **ROC-AUC de Validation** (`0,8213` $\to$ `0,8293`) y el **F1-Score** (`0,5208` $\to$ `0,5314`).
- Reduce el **Log-Loss probabilístico** (`0,3394` $\to$ `0,3348`), confirmando que los extremos de `1 min` y `1.611 min` distorsionaban la frontera de decisión.

![Diagnóstico y Tratamiento de Outliers en Train](output/figures/4_analisis_y_tratamiento_outliers_train.png)

---

## 7. Desambiguación Geográfica, Deflactación CPI-2024 y Sesgo de Selección IMDb/ITU

### 7.1 Corrección del Sesgo Alfabético y Códigos Extintos en `title.akas`

En los archivos públicos de IMDb (`title.basics` y `title.akas`), no existe una columna explícita `production_country`. Una agregación ingenua sobre `title.akas` (`12.907.920` filas agrupadas) sufre tres patologías graves descubiertas durante el EDA:
1. **Sesgo Alfabético ISO (`AE / AR / AU / BG / BR / CA`):** Cuando una obra se estrena simultáneamente en streaming global, tomar la primera región ordenada alfabéticamente adjudica películas estadounidenses, coreanas o europeas a Emiratos Árabes Unidos (`AE`), Argentina (`AR`), Australia (`AU`) o Canadá (`CA`).
2. **Códigos Globales y Geopolíticos Históricos:** Miles de registros llevan etiquetas no soberanas o extintas como `XWW` (*World-Wide*), `XWG` (*Alemania Occidental*), `DDDE` (*Alemania Oriental*), `SUHH` (*Unión Soviética*), `YUCS` (*Yugoslavia*) o `CSHH` (*Checoslovaquia*).
3. **Títulos Traducidos vs. Título Original:** En `title.akas`, la fila con `isOriginalTitle = 1` suele carecer de código de país (`region = \N`).

**Motor de Desambiguación Implementado (`src/stage2_cleaning.py`):**
- Cruza la coincidencia exacta con `originalTitle` (`100%` presente), la firma lingüística autóctona de `language` (ej. `ko` $\to$ `KR`, `ja` $\to$ `JP`, `hi/ta/te/ml/bn` $\to$ `IN`, `tr` $\to$ `TR`, `da` $\to$ `DK`, `no` $\to$ `NO`, `sv` $\to$ `SE`, `pl` $\to$ `PL`, `ro` $\to$ `RO`, `sr` $\to$ `RS`, `th` $\to$ `TH`) y la jerarquía de distribución original, remapeando códigos históricos cuando corresponde.
- **Resultado Auditado en `catalogo_internacional_master.parquet` (`N = 132.887`):** **`0` registros `XWW` (`0,00%`)** y apenas **`15` registros `UNKNOWN` (`0,011%`)**.

### 7.2 Radiografía Comparativa de los Principales Mercados Productores (`1970–2024` vs. Polos `2015–2024`)

Combinando el catálogo maestro desambiguado (`catalogo_internacional_master.parquet`), la evaluación de hubs modernos `2015–2024` (`international_hubs_metrics.parquet`, benchmark global: Rating Bayesiano `6,51` y Alcance `13,59` regiones) y la auditoría financiera deflactada a **USD Constantes de 2024 mediante US BLS CPI-U** (`country_financials_and_bias.parquet`):

| País Productor (`ISO`) | Obras Maestro (`1970–2024`) | Obras Modernas (`2015–2024`) | Rating Bayes (`2015–2024`) | *Rating Lift* vs. Global | Regiones Media (`2015–2024`) | Horas Netflix Top 10 (`M` h) | Costo Mediano Real (`USD 2024`) | Penetración IMDb / ITU | Multiplicador Corrección Sesgo | Horas Top 10 por `USD 1M` | Clasificación Estratégica / Estado SVOD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **US - EE. UU.** *(Benchmark)* | `52.254` | `14.512` | `6,49` | `-0,02` | `13,80` | `16.754,8 M` | `USD 22,00M` | `1,00` | `1,000x` | `0,76M h` | *Benchmark Doméstico Hollywood* |
| **KR - Corea del Sur** | `1.439` | `542` | **`6,89`** | **`+0,38`** | **`18,85`** | **`7.202,6 M`** | `USD 9,82M` | `0,60` | `1,152x` | **`7,80M h`** | **Tier 1 Global Hub (Estudio Propio)** |
| **IN - India** | `18.460` | `10.292` | `6,47` | `-0,04` | **`19,14`** | **`33.361,4 M`** | `USD 6,12M` | `0,90` | `1,038x` | `3,83M h` | *Hub de Exportación Regional Comercial* |
| **JP - Japón** | `13.491` | `8.117` | `6,46` | `-0,05` | `16,70` | `6.021,0 M` | `USD 16,50M` | `0,88` | `1,046x` | `0,98M h` | *Hub de Exportación Regional (Anime/Crime)* |
| **ES - España** | `2.869` | `938` | `6,54` | `+0,03` | `11,35` | `2.268,0 M` | `USD 6,63M` | `0,49` | `1,194x` | **`14,87M h`** | **Tier 1 Global Hub (Máxima Eficiencia/USD)** |
| **AR - Argentina** | `2.598` | `841` | `6,62` | `+0,11` | **`16,93`** | `1.844,3 M` | **`USD 3,98M`** | `0,49` | `1,194x` | **`5,79M h`** | **Tier 1 Global Hub (Estudio Propio LatAm)** |
| **DE - Alemania** | `8.302` | `3.489` | `6,59` | `+0,08` | `10,56` | `1.507,3 M` | `USD 16,23M` | `0,50` | `1,190x` | `0,64M h` | *Tier 1 Global Hub (Europa Central)* |
| **FR - Francia** | `4.974` | `1.434` | `6,59` | `+0,08` | `15,74` | `1.137,3 M` | `USD 15,55M` | `0,53` | `1,179x` | `0,94M h` | *Tier 1 Global Hub (Líder Animación/Autor)* |
| **BR - Brasil** | `4.295` | `1.487` | `6,59` | `+0,08` | `10,62` | `674,5 M` | `USD 4,97M` | `0,36` | `1,243x` | `2,77M h` | *Tier 1 Global Hub (Escala Continental)* |
| **TR - Turquía** | `2.461` | `1.018` | `6,43` | `-0,08` | `13,58` | `599,7 M` | `USD 2,97M` | `0,50` | `1,190x` | `2,88M h` | *Hub Exportador de Drama Serializado* |
| **NO - Noruega** | `521` | `166` | `6,66` | `+0,15` | `11,70` | `201,7 M` | `USD 4,90M` | `0,67` | `1,125x` | **`6,86M h`** | *Co-Producción Estratégica Nórdica* |
| **HK - Hong Kong** | `1.009` | `173` | `6,73` | `+0,22` | `15,45` | `159,4 M` | `USD 7,64M` | `0,61` | `1,148x` | `1,04M h` | *Tier 1 Global Hub (Acción/Crimen)* |
| **DK - Dinamarca** | `940` | `211` | `6,63` | `+0,12` | `14,02` | `107,9 M` | `USD 5,58M` | `0,83` | `1,065x` | `3,87M h` | *Tier 1 Global Hub (Nordic Noir)* |
| **RO - Rumania** | `219` | `60` | **`6,85`** | **`+0,34`** | `10,22` | `0,0 M` | **`USD 3,40M`** | `0,36` | `1,243x` | `4,21M h` | **Joya Low-Cost (`< USD 5M` • First-Look)** |
| **RS - Serbia** | `264` | `81` | **`6,79`** | **`+0,28`** | `7,53` | `0,0 M` | **`USD 3,69M`** | `0,36` | `1,243x` | `2,86M h` | **Joya Low-Cost (`< USD 5M` • First-Look)** |
| **CL - Chile** | `148` | `30` | `6,69` | `+0,18` | `8,63` | `0,0 M` | **`USD 2,60M`** | `0,36` | `1,243x` | `4,65M h` | **Joya Low-Cost (`< USD 5M` • First-Look)** |
| **CN - China** | `2.357` | `1.017` | `6,70` | `+0,19` | `11,70` | `26,4 M` | `USD 9,00M` | `0,36` | `1,243x` | `0,10M h` | **Restringido (Sin SVOD Directo • Licencias)** |
| **RU / IR** *(Rusia / Irán)* | `2.179` | `512` | `6,55` | `+0,04` | `3,50` | `0,0 M` | `USD 4,03–5,03M` | `0,36` | `1,243x` | `1,21–1,69M h` | **Restringido (Bloqueado para CAPEX Propio)** |

> **Lectura Ejecutiva (ver [2_cuadrante_hubs_y_joyas.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/2_cuadrante_hubs_y_joyas.png)):** Mientras un largometraje/serie equivalente en Hollywood cuesta una mediana real de **`USD 22,0M`** (USD constantes de 2024), **España (`USD 6,63M`, `14,87M h / USD 1M`)**, **Corea del Sur (`USD 9,82M`, `7,80M h / USD 1M`)** y **Argentina (`USD 3,98M`, `5,79M h / USD 1M`)** generan entre **7x y 19x más horas globales en el Top 10 por cada millón de dólares invertido**. Simultáneamente, Europa del Este (`RO`, `RS`, `CZ`) y Sudamérica Andina (`CL`, `CO`) exhiben diferenciales de calidad Bayesiana de `+0,17` a `+0,34` puntos con presupuestos sub-`USD 4M` y sub-representación de votantes IMDb (`multiplicador ITU = 1,243x`), constituyendo el segmento óptimo para *First-Look Deals* y adquisiciones tempranas.

![Matriz Estratégica de Hubs Tier 1 y Joyas Low-Cost](output/figures/2_cuadrante_hubs_y_joyas.png)

---

## 8. Análisis Bivariado, Dinámica por Eras Tecnológicas, Especialización Cultural e Inferencia Causal

### 8.1 Matriz de Correlaciones Bivariadas: Spearman ($\rho$, abajo-izq.) y Pearson ($r$, arriba-der.) (`N = 132.887`)

En presencia de distribuciones con asimetría extrema, contrastar la correlación paramétrica lineal de Pearson ($r$) contra la correlación monotónica de rangos de Spearman ($\rho$) revela la estructura exacta de dependencias del catálogo:

| Variable (`Spearman ρ \ Pearson r`) | `runtimeMinutes` | `startYear` | `averageRating` | `bayesian_rating` | $\ln(1 + \text{numVotes})$ | `num_regiones` | `num_idiomas` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`runtimeMinutes`** | `1,000` | `-0,049` | `+0,036` | `-0,001` | `+0,132` | `+0,053` | `+0,105` |
| **`startYear`** | `-0,024` | `1,000` | `-0,045` | `-0,050` | `+0,022` | `-0,039` | `-0,065` |
| **`averageRating`** | `+0,053` | `-0,031` | `1,000` | **`+0,782`** | `+0,210` | `+0,144` | `+0,160` |
| **`bayesian_rating`** | **`+0,002`** | `-0,036` | **`+0,895`** | `1,000` | `-0,038` | `-0,024` | `+0,006` |
| **$\ln(1 + \text{numVotes})$** | `+0,169` | `+0,016` | `+0,174` | `-0,107` | `1,000` | **`+0,805`** | **`+0,762`** |
| **`num_regiones`** | `+0,056` | `+0,014` | `+0,086` | `-0,096` | **`+0,669`** | `1,000` | **`+0,887`** |
| **`num_idiomas`** | `+0,135` | `+0,005` | `+0,125` | `-0,044` | **`+0,624`** | **`+0,786`** | `1,000` |

**Tres Hallazgos Estructurales de la Matriz de Correlación:**
1. **Colinealidad Post-Estreno Masiva (`num_idiomas` $\leftrightarrow$ `num_regiones` $\leftrightarrow$ `log_numVotes`):** La correlación entre idiomas localizados y mercados alcanzados es **`r = +0,887` (`ρ = +0,786`)**, y entre volumen logarítmico de votos y mercados alcanzados es **`r = +0,805` (`ρ = +0,669`)**. Esto demuestra matemáticamente que incluir `numVotes`, `num_idiomas` o `averageRating` en un modelo de *greenlighting* ex-ante constituiría **fuga directa de la variable objetivo**.
2. **Independencia entre Calidad Intrínseca y Escala Comercial (`bayesian_rating` vs. `num_regiones`, `ρ = -0,096`, `r = -0,024`):** La calidad crítica por sí sola **no garantiza exportación automática** (de ahí la existencia de *Joyas Escondidas* de altísima calidad con alcance local reducido) ni el alcance masivo garantiza alta calificación. Esto justifica desacoplar el problema predictivo en **dos modelos encadenados distintos** (Modelo 1: *Éxito de Audiencia/Calidad* y Modelo 2: *Internacionalización*).
3. **No-Linealidad Pura del Metraje (`bayesian_rating` vs. `runtimeMinutes`, `ρ = +0,002`, `r = -0,001`):** La correlación lineal es exactamente cero porque tanto las obras muy cortas (`< 65 min` en cine) como las excesivamente largas (`> 165 min`) penalizan la retención salvo en miniseries/dramas épicos, concentrando el óptimo en la **franja no-lineal de `80–130 min`**. Por eso los árboles de decisión potentes (`XGBoost`/`LightGBM`) capturan interacciones que la Regresión Logística pierde.

### 8.2 Convergencia Histórica de Exportación por Era Tecnológica (`1980–2024`, `N = 123.709` — Figura 1 SWD)

Al segmentar las `123.709` obras con región soberana verificada entre `1980` y `2024` en los cuatro hitos tecnológicos de distribución física y digital:

| Era Tecnológica | Segmento de Origen | Obras (`N`) | Rating Bayesiano | Mediana de Regiones | Derrame $\ge 5$ Países | Derrame Global $\ge 10$ Países | Títulos en Netflix Top 10 | Horas Netflix Top 10 (`M` h) | Brecha de Derrame $\ge 5$ (Anglo − No-Anglo) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Era VHS (`1980–1996`)** | Anglosajón (`US`/`GB`) | `8.068` | `6,44` | `15,0` | `95,81%` | `75,93%` | `65` | `1.068,6 M` | **`22,05 pp`** |
| **1. Era VHS (`1980–1996`)** | Internacional (No-Anglo) | `10.866` | `6,68` | `9,0` | `73,76%` | `48,56%` | `104` | `214,8 M` | *(Fricción de copias físicas)* |
| **2. Era DVD (`1997–2009`)** | Anglosajón (`US`/`GB`) | `13.492` | `6,44` | `10,0` | `92,76%` | `56,72%` | `263` | `971,0 M` | **`21,99 pp`** *(Valle máximo)* |
| **2. Era DVD (`1997–2009`)** | Internacional (No-Anglo) | `16.727` | `6,60` | `9,0` | **`70,77%`** | `45,66%` | `460` | `2.482,8 M` | *(Bloqueo zonal de códigos DVD)* |
| **3. Streaming Inicial (`2010–2016`)** | Anglosajón (`US`/`GB`) | `13.636` | `6,44` | `9,0` | `91,39%` | `46,05%` | `279` | `4.576,9 M` | **`15,19 pp`** |
| **3. Streaming Inicial (`2010–2016`)** | Internacional (No-Anglo) | `16.317` | `6,57` | `10,0` | `76,20%` | `51,74%` | `604` | `3.039,4 M` | *(Expansión SVOD temprana)* |
| **4. Global SVOD (`2017–2024`)** | Anglosajón (`US`/`GB`) | `15.661` | `6,50` | `10,0` | `92,50%` | `51,76%` | `318` | `11.529,4 M` | **`7,33 pp`** *(Mínimo histórico)* |
| **4. Global SVOD (`2017–2024`)** | Internacional (No-Anglo) | **`28.942`** | **`6,52`** | **`13,0`** | **`85,17%`** | **`65,98%`** | **`2.350`** | **`54.470,0 M`** | *(No-Anglo supera en $\ge 10$ países)* |

> **Conclusión Histórica (ver [1_evolucion_spillover_tecnologico.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/1_evolucion_spillover_tecnologico.png)):** El estreno simultáneo multi-territorio del *Global SVOD* redujo la brecha histórica de exportación ($\ge 5$ países) de **`22,0 puntos porcentuales` en la era DVD a solo `7,3 puntos` hoy**. Más aún, en el umbral de exportación profunda (**$\ge 10$ países**), el contenido internacional no-anglosajón (**`65,98%`**, mediana `13` mercados) **ya supera estructuralmente al cine/TV anglosajón promedio (`51,76%`, mediana `10` mercados)**.

![Evolución del Spillover Internacional por Era Tecnológica](output/figures/1_evolucion_spillover_tecnologico.png)

### 8.3 Distribución de Géneros y Especialización Cultural `País × Género`

Sobre las `132.887` obras del catálogo maestro (una obra puede portar hasta 3 etiquetas de género en IMDb):
- **Prevalencia Global Top 10 Géneros:** `Drama` (`68.455` obras, `51,51%`), `Comedy` (`39.021`, `29,36%`), `Action` (`18.228`, `13,72%`), `Romance` (`17.643`, `13,28%`), `Thriller` (`17.036`, `12,82%`), `Crime` (`16.882`, `12,70%`), `Horror` (`14.527`, `10,93%`), `Documentary` (`14.371`, `10,81%`), `Adventure` (`9.623`, `7,24%`), `Mystery` (`8.637`, `6,50%`).
- **Índice de Ventaja Comparativa Cultural (`country_genre_specialization.parquet`, escala `0–100`):** El cruce bivariado `País × Género` demuestra que el retorno de inversión no es uniforme dentro de un país, sino altamente específico al género donde dicho polo posee *know-how* industrial distintivo:
  - **Francia × Animación (`99,0 / 100`)** y **Japón × Animación (`76,7 / 100`) / Crimen (`79,3 / 100`)**.
  - **Corea del Sur × Drama (`89,6 / 100`)**, **Acción (`81,0 / 100`)** y **Comedia (`80,1 / 100`)**.
  - **España × Crimen/Heist (`78,0 / 100`)** y **Drama (`70,6 / 100`)**.
  - **Dinamarca / Noruega × Crimen & Misterio (*Nordic Noir*)** y **Argentina × Suspenso/Crimen & Comedia Dramática**.

### 8.4 Escalera Descriptiva e Inferencia Causal Pre-Tratamiento (`CEM`) de la Localización Multi-Idioma

1. **Escalera Descriptiva Bruta en el Catálogo Maestro (`N = 132.887`):**
   - `<= 1 idioma` (`55.498` obras): mediana de **`8,0` regiones** (`1.189,4 M` horas Netflix Top 10).
   - `2–3 idiomas` (`48.327` obras): mediana de **`12,0` regiones** (`1.793,1 M` horas).
   - `4–7 idiomas` (`23.155` obras): mediana de **`24,0` regiones** (`50.167,3 M` horas).
   - `8+ idiomas` (`5.907` obras): mediana de **`43,0` regiones** (`25.304,9 M` horas — **5,38x el alcance mediano** de una obra sin localizar).

2. **Aislamiento del Efecto Causal Neto libre de Sesgo Post-Tratamiento (`Coarsened Exact Matching`):**
   - Para evitar atribuir al doblaje/subtitulado lo que en realidad proviene del presupuesto del país, género o fama previa del director (y excluyendo estrictamente `numVotes` del condicionamiento para respetar las reglas causales de Rubin/Pearl), se emparejaron exactamente **`13.588` obras localizadas (`num_idiomas >= 4`)** contra **`27.598` controles idénticos** en País, Género, Lustro, Formato (`movie`/`tvSeries`), Escala de Metraje y Reputación Ex-Ante del Director (`< startYear`):
   - **Diferencia Ingenua sin Emparejar:** `+18,63` países (`3,07x`).
   - **Efecto Causal Neto sobre los Tratados (`ATT`):** **`+15,71` países adicionales** (IC 95%: `[14,87 ; 16,54]`, estadístico $t = 36,83$, $p < 0,0001$, multiplicador causal neto **`2,34x`**). El `15,7%` de la diferencia bruta era confusión de selección pre-tratamiento; el **`84,3%` restante (`+15,71` mercados)** es expansión comercial genuina asociada a la localización multi-idioma, liderada por **Dinamarca (`+21,85` países, `3,38x`)**, **Noruega (`+20,50`, `3,31x`)**, **India (`+20,23`, `2,74x`)**, **Turquía (`+18,18`, `3,06x`)**, **Francia (`+15,99`, `2,34x`)**, **Italia (`+15,73`, `2,62x`)**, **Argentina (`+14,64`, `2,09x`)**, **España (`+14,33`, `2,43x`)** y **Corea del Sur (`+13,96`, `1,87x`)**.
   - **Robustez Temporal `2021–2024` del Tracker Top 10:** Restringir la ventana al período exacto posterior a la creación del ranking público de Netflix (`junio 2021–2024`) arroja una correlación de rangos de **Spearman $\rho = 0,923$**, conservando intacto el Top 3 ejecutivo (`KR`, `IN`, `AR`).

---

## 9. Trazabilidad Directa del EDA hacia la Arquitectura de Machine Learning y Recomendación (`v13.0`)

Cada innovación técnica introducida en `src/investment_ml_model.py` y `src/stage5_recommender.py` responde directamente a una patología empírica demostrada en este EDA:

| # | Hallazgo Empírico del EDA | Evidencia Cuantitativa | Decisión de Ingeniería Adoptada en `v13.0` | Impacto Verificado en Validación / Test |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Fuga MNAR en `tmdb_titles_cache.json`** | `12,02%` en Top 10 vs. `1,38%` fuera (`8,7x`); `11,58%` en $\ge 25\text{k}$ votos vs. `0,51%` (`22,7x`). | Prohibición total de leer `tmdb_titles_cache.json` en $X$; sustitución por presupuesto hedónico CPI-2024 uniforme y `Pitch SVD 10d` al `100%`. | Elimina el *coverage leakage* manteniendo `Test PR-AUC = 0,489` (M1) y `0,805` (M2) 100% genuinos ex-ante. |
| **2** | **Sesgo de Supervivencia (`numVotes >= 100`)** | Solo `53.393` de las `311.017` obras `2015–2023` en `title_basics` superan el filtro (`12,67%` en no-anglo). | **Etapa-0 Heckman / IPSW:** clasificador de propensión sobre las `311.017` obras que pondera Train con $w_{\text{IPSW}} \times w_{\text{capital}}$ acotado. | Corrige el optimismo de selección al evaluar pitches totalmente nuevos antes de su estreno. |
| **3** | **Censura Temporal de Exposición por Cohorte** | Obras de `2022–2023` acumulan menos meses de votos/regiones que obras de `2015–2018`. | Targets normalizados por cuantiles dentro de `(cohorte_anual, formato)` y **eliminación de `startYear` crudo** de $X$. | Mejora **todos los años** del backtesting Walk-Forward (`2020–2023`); en `2023` el PR-AUC de M2 salta **`+7,54 pp` (`0,7941` $\to$ `0,8695`)**. |
| **4** | **Colisión de Homónimos en Directores (`9.279` nombres ambiguos)** | `66.428` nombres textuales pero `81.600` `director_nconst` distintos en `title.crew`. | Cómputo de historiales estrictos `< startYear` indexados por ID canónico `nconst` en lugar de cadenas de texto. | Erradica la fusión espuria de filmografías homónimas entre países. |
| **5** | **Cold-Start del `42,7%` en Directores Debutantes** | `15.960` obras en Train tienen `director_prior_works == 0`, pero `writer_nconst` cubre el `93,39%`. | Incorporación de features ex-ante de guionistas/showrunners canónicos (`writer_prior_works`, `writer_prior_hit_rate`). | Rescata **`4.044` proyectos debutantes (`1 de cada 4`)** y **reduce un `27%` los falsos positivos** en Test (`955` $\to$ `699`). |
| **6** | **Anomalías de Carga en `runtimeMinutes`** | Micro-cortos de `1 min` (`314` casos) y temporadas sumadas de `1.611 min` (`25` casos); `6,25%` outliers IQR en Train. | `RuntimeAnomalyCleaner` (`<20` o `>300` $\to$ `NaN` $\to$ mediana Train) + Winsorización `[38, 150]` + `RobustScaler` encapsulados en `ColumnTransformer`. | Sube `+0,94 pp` el PR-AUC lineal en Validation y baja el Log-Loss (`0,3394` $\to$ `0,3348`). |
| **7** | **Sobreajuste Geográfico si el País entra en $X$** | Si `domestic_region` entra en los árboles, el modelo memoriza `US/KR/IN` y castiga joyas de países chicos. | **Anonimización Geográfica Estricta (*Country-Blind*):** cero IDs de país/idioma/costo macro en $X$; el país entra recién en el Motor 3 post-inferencia. | Permite evaluar el mérito intrínseco del proyecto sin discriminación geográfica. |
| **8** | **Varianza en Países con Muestra Chica y Empate en `98,5`** | Mercados con pocos títulos en Test sufrían volatilidad muestral y el `clip(98.5)` empataba a `IN`, `TR` y `KR`. | **Motor 3 con Contracción Empirical Bayes (`m0 = 45`) + Cota Inferior `90% LCB`** + función suave de Hill `(0–100)` sin truncamiento. | La correlación fuera de muestra contra éxitos reales en Test (`Spearman ρ`) sube **`+10,6 pp` (`0,641` $\to$ `0,747`)** con cero empates. |
| **9** | **Cobertura Parcial de MovieLens (`12,1%`) en Recomendador** | Solo `8.085` películas tenían vector colaborativo `64d` directo sobre `66.676` títulos del recomendador. | Proyección `k-NN (K = 12)` ponderada por coseno en espacio semántico-grafo hacia el **`100,0%` de las `66.676` películas y series** + decaimiento temporal exponencial. | Extiende la señal colaborativa humana a series internacionales y estrenos recientes sin historial directo en MovieLens. |
| **10** | **Pesos Heurísticos Fijos en Re-Ranking de Usuarios** | La combinación lineal manual no capturaba interacciones entre afinidad CF, grafo 2-Hop de actores y recencia. | Re-ranker supervisado **LightGBM `LambdaMART` (`LGBMRanker`)** entrenado sobre sesiones humanas disjuntas (`[400:597]`) y evaluado en `[0:400]`. | Eleva `Recall@10` de `4,75%` a **`5,75%` (`11,5x` vs. Géneros)**, `NDCG@10` a **`0,0290`** y `Recall@100` a **`25,75%`**. |

---

## 10. Catálogo de Visualizaciones Explicativas (*Storytelling with Data* — 300 DPI)

Todas las visualizaciones estáticas e interactivas del proyecto fueron auditadas y refactorizadas bajo las **6 lecciones de *Storytelling with Data* (Cole Nussbaumer Knaflic)** mediante el módulo centralizado [swd_style.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/swd_style.py), [generar_graficos.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/generar_graficos.py) y [swd_ml_figures.py](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/src/swd_ml_figures.py) (jerarquía preatentiva en gris `#CBD5E1`/`#64748B` + acento accesible Azul Petróleo `#1F4E79` y contraste Ámbar `#D97706`, cero combinaciones rojo+verde, cero cajas de leyenda redundantes, cero etiquetas rotadas a 45°/90°, lectura alineada a la izquierda en patrón "Z" y *Action Titles* ejecutivos):

1. **Convergencia Tecnológica Global (`1980–2024`):** [1_evolucion_spillover_tecnologico.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/1_evolucion_spillover_tecnologico.png) — *El streaming global redujo a solo 7,3 puntos la brecha de exportación frente a Hollywood.*
2. **Matriz Estratégica de Hubs y Joyas Low-Cost (`2015–2024`):** [2_cuadrante_hubs_y_joyas.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/2_cuadrante_hubs_y_joyas.png) — *Corea del Sur lidera los hubs integrales; Europa del Este y Sudamérica destacan en licencias low-cost.*
3. **Concentración Pareto del Consumo Internacional:** [3_top_paises_horas_netflix.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/3_top_paises_horas_netflix.png) — *India, Corea del Sur y Japón concentran el 83% de las horas vistas del Top 12 internacional.*
4. **Higiene de Metraje y Rescate Ex-Ante de Debutantes en Train (`70%`):** [4_analisis_y_tratamiento_outliers_train.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/4_analisis_y_tratamiento_outliers_train.png) — *Depurar errores de metraje y sumar guionistas canónicos mejora el PR-AUC base y rescata 4.044 debutantes.*
5. **Torneo Algorítmico en Validation (`15%`) y `5-Fold CV`:** [5_comparacion_modelos_barras_metricas.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/5_comparacion_modelos_barras_metricas.png) — *Gradient Boosting lidera la precisión de inversión (PR-AUC) en ambos objetivos con mínima varianza 5-Fold.*
6. **Curvas Precision-Recall y ROC en Validation (`15%`):** [6_curvas_roc_y_pr_validation.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/6_curvas_roc_y_pr_validation.png) — *XGBoost triplica la precisión de éxito frente al azar (0,552) y LightGBM alcanza 0,818 en exportación.*
7. **Matrices de Confusión Monocromáticas y Calibración Isotónica en Test (`15%`):** [7_matrices_confusion_y_calibracion_test.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/7_matrices_confusion_y_calibracion_test.png) — *En datos nunca vistos (Test 15%), los campeones mantienen calibración fiel y reducen un 27% los falsos positivos.*
8. **Contraste Fuera de Muestra del Motor de Inversión por País (`Test 15%`):** [8_contraste_inversion_paises_test_vs_realidad.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/8_contraste_inversion_paises_test_vs_realidad.png) — *El motor Country-Blind anticipa los mercados ganadores reales fuera de muestra (Spearman ρ = 0,75).*
9. **Evaluación Offline Leave-One-Out del Recomendador (`N = 400` humanos):** [9_curva_pr_auc_recomendador_usuarios.png](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/figures/9_curva_pr_auc_recomendador_usuarios.png) — *El re-ranker LambdaMART recupera 11,5 veces más favoritos reales en el Top-10 que un filtro por géneros.*
10. **Tablero Ejecutivo Interactivo Autónomo:** [dashboard_netflix.html](file:///c:/Users/user/Documents/Austral/Segundo%20A%C3%B1o/Taller_2/Netflix/output/dashboard_netflix.html).
