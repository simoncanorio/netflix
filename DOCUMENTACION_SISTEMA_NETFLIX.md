# 🎬 Guía Sencilla y Completa del Proyecto: Netflix Global Analytics (`v13.0`)

Este documento explica **de principio a fin y en palabras simples** cómo está armado todo el proyecto, qué hace cada archivo, cómo funcionan sus modelos de Machine Learning `v13.0` (**`5-Fold CV` + IDs canónicos `nconst` con Guionistas + corrección de supervivencia `IPSW` + `Empirical Bayes LCB` + `Isotonic TreeSHAP`**), su recomendador con **Proyección Colaborativa al `100%` del catálogo y `LightGBM LambdaMART`**, y su **interfaz minimalista centrada en los títulos**.

> 📐 **¿Buscás el detalle matemático profundo, fórmulas, `5-Fold Stratified CV`, `Walk-Forward`, tablas comparativas `XGBoost` vs. `LightGBM` vs. `Random Forest` vs. `Regresión Logística`, anonimización `Country-Blind`, `TreeSHAP` y curvas `PR-AUC`?** Consultá **[`MODELOS_IA_Y_METRICAS_DETALLADAS.md`](MODELOS_IA_Y_METRICAS_DETALLADAS.md)**.
> 📊 **¿Buscás el Análisis Exploratorio de Datos (EDA) exhaustivo (cascada poblacional, cuantiles `p1..p99`, leyes de potencia Pareto, taxonomía de faltantes `MCAR/MAR/MNAR`, colisiones de homónimos, deflactación CPI-2024 y catálogo de figuras *Storytelling with Data* a 300 DPI)?** Consultá **[`DOCUMENTACION_EDA_EXHAUSTIVO.md`](DOCUMENTACION_EDA_EXHAUSTIVO.md)**.

---

## 1. ¿Cuál es el objetivo del proyecto? (En pocas palabras)

Netflix enfrenta dos grandes decisiones estratégicas:
1. **Negocio e Inversión Internacional:** Producir en Hollywood cuesta una mediana de **USD 22 millones** (en dólares constantes de 2024) y el mercado anglosajón está saturado. Necesitamos decidir con datos reales **en qué país abierto abrir el próximo estudio propio** (*Escenario A*), **dónde co-producir en mercados maduros**, **dónde adquirir licencias económicas de "Joyas Low-Cost"** (`< USD 5M`, *Escenario B*), **qué mercados están restringidos regulatoriamente** (como China continental o Rusia, donde Netflix no opera directamente) y **cuánto aporta causalmente localizar una obra a varios idiomas** aislando la fama previa del director.
2. **Producto e Inteligencia Artificial Híbrida:** Con **132.887 títulos auditados** (y el **99,14% de sus directores reales** extraídos de `title.crew`), construimos una **plataforma web idéntica a Netflix** que fusiona **Filtrado Colaborativo de Usuarios Humanos Reales (`MovieLens`, 64 dimensiones)** + **Dual TF-IDF L2** + **Embeddings Semánticos (`SVD 96d`)** + **Grafo de 66.030 Actores** y recuerda tus perfiles en `SQLite`.

---

## 2. Mapa Sencillo de Archivos: ¿Qué hace cada uno?

```text
Netflix/
│
├── run_app.py                                  👉 BOTÓN DE ENCENDIDO: Levanta el servidor y abre el navegador.
├── server.py                                   👉 API WEB (FastAPI): Rutas rápidas, sesiones y caché TMDB Thread-Safe.
├── main.py                                     👉 PIPELINE REPRODUCIBLE (7 Etapas): Ejecuta todo el análisis de punta a punta.
├── recomendar.py                               👉 MODO CONSOLA: Consulta recomendaciones desde la terminal.
├── config.py / leer_datasets.py                👉 CONFIGURACIÓN Y CONECTOR: Rutas y lectura segura de credenciales (.env).
├── Dockerfile / render.yaml / ci.yml           👉 DESPLIEGUE CLOUD & CI: Docker, Render y 10 tests en GitHub Actions.
│
├── data/
│   ├── macro_internet_population_reference.json • Tabla oficial CPI-U (inflación EE.UU.) y usuarios de internet (ITU).
│   ├── tmdb_titles_cache.json                  • Pósters, tráilers y presupuestos con escritura atómica (.tmp -> os.replace).
│   └── user_sessions.db                        • Base SQLite WAL con caché LRU acotada donde se guardan tus perfiles.
│
├── src/                                        🧠 MÓDULOS DE CIENCIA DE DATOS, ECONOMETRÍA E IA
│   ├── stage1_ingestion.py                     • Etapa 1: Comprime +40M de filas con DuckDB a Parquet (-87% de peso).
│   ├── stage2_eda_cleaning.py                  • Etapa 2: Joins 1:1, homónimos SQL y Nota Bayesiana.
│   ├── rebuild_directors_countries_and_cf.py   • Inferencia de país productor real (0 XWW), 99.1% directores y CF MovieLens.
│   ├── stage3_history_trends.py                • Etapa 3: Evolución del cine internacional del VHS al Streaming (>=5 regiones).
│   ├── stage4_hubs_decision.py                 • Etapa 4: Hubs Tier 1, Co-Producción Madura, Joyas Low-Cost y Control Regulatorio.
│   ├── stage5_recommender.py                   • Etapa 5: Motor Híbrido (CF MovieLens 64d + Dual TF-IDF + SVD 96d + Grafo O(1)).
│   ├── investment_ml_model.py                  • Pipeline Dual ML v12 (5-Fold CV + Walk-Forward + Country-Blind + Chain + TreeSHAP).
│   ├── actor_graph.py                          • Red de Talentos: Grafo de 66.030 actores (1-Hop y 2-Hop) con caché binaria.
│   ├── audit_budgets_and_bias.py               • Presupuestos en USD Constantes 2024 (CPI) + penetración empírica IMDb/ITU.
│   ├── causal_and_genre_analytics.py           • Inferencia Causal Pre-Tratamiento (ATT +15.71 países) y robustez 2021-2024.
│   ├── evaluate_recommender.py                 • Benchmark Zero-Leakage sobre 400 usuarios humanos reales de MovieLens.
│   ├── business_service.py / generar_graficos.py• Servicio dinámico y gráficos PNG/HTML bajo Storytelling with Data.
│   ├── swd_style.py / swd_ml_figures.py        • Tema centralizado y renderizador 300 DPI de las Figuras 1–9 (SWD).
│   └── session_store.py / tmdb_client.py       • Persistencia SQLite LRU e integración TMDB en español.
│
├── tests/test_netflix_system.py                ✅ 11 PRUEBAS AUTOMÁTICAS DE CALIDAD (Datos, API, Recomendador y Pipeline ML v12)
└── web/                                        🖥️ INTERFAZ MINIMALISTA CENTRADA EN TÍTULOS (index.html, css/netflix.css, js/*.js)
```

---

## 3. Rigor de Datos, Geopolítica y Econometría Causal (Explicado Simple)

### A. País Productor Verdadero (Sin Sesgo Alfabético ni `XWW`) y 99,14% de Directores Reales
* En el archivo crudo `title.akas` de IMDb, la fila original viene sin país (`\N`) y las demás filas están ordenadas **alfabéticamente (`AE`, `AR`, `AU`, `CA`...)**, lo que inflaba artificialmente a Canadá/Australia y dejaba códigos inválidos como `XWW` (*World-Wide*).
* Nuestro algoritmo cruza la coincidencia exacta con el `originalTitle`, el idioma autóctono de lanzamiento y la caché verificada de TMDB, mapeando códigos históricos (`SUHH→RU`, `YUCS→RS`, `CSHH→CZ`). Resultado: **0 códigos `XWW`** y volúmenes reales (**India `18.460`**, **Japón `13.491`**, **Alemania `8.302`**, **Francia `4.974`**, **Brasil `4.295`**, **España `2.869`**, **Argentina `2.598`**, **Corea del Sur `1.439`**).
* Además, cruzamos `title.crew` + `name.basics` elevando los directores reales del catálogo del `3,7%` al **`99,14%` (`131.743` obras)**.

### B. Realismo Geopolítico y Paridad de Costos (`stage4_hubs_decision.py` & `business_service.py`)
* **Control Regulatorio SVOD:** Jurisdicciones bloqueadas o sancionadas donde Netflix no opera directamente (**China `CN`, Rusia `RU`, Irán `IR`**) se clasifican explícitamente como *Mercado Restringido* y quedan **excluidas del Optimizador de CAPEX**.
* **Co-Producción Madura vs. Joya Low-Cost:** Mercados de alto costo como **Italia, Noruega, Finlandia, Canadá o Australia** se distinguen como *Co-Producción Estratégica en Mercado Maduro*, reservando *Joya Escondida Low-Cost* para mercados genuinamente económicos (`< USD 5M` constantes de 2024, como **Rumania, Tailandia, República Checa, Colombia o Chile**).

### C. Inferencia Causal Pre-Tratamiento y Sensibilidad 2021–2024 (`causal_and_genre_analytics.py`)
* Emparejamos obras localizadas ($\ge 4$ idiomas) vs. no localizadas usando únicamente variables **anteriores al estreno** (País real, Género, Época, Formato, Duración y **Reputación Ex-Ante verdadera del Director** sobre los 131.743 directores). Resultado: **`+15,71 regiones extra` de efecto causal puro (`t = 36,83`, `p < 0,0001`)**, y estabilidad temporal **`Spearman ρ = 0,923`** entre `2015–2024` y `2021–2024`.

---

## 4. Cómo Funciona la IA Recomendadora Híbrida `v13.0` (`CF 100%` + `LambdaMART` + Decaimiento)

1. **Proyección Colaborativa al `100%` de Películas y Series + `LightGBM LambdaMART`:**
   * Cruzamos las calificaciones de usuarios humanos reales de **MovieLens (GroupLens)** (`SVD 64d`) y proyectamos por `k-NN` semántico las restantes obras para cubrir el **`100,0%` del catálogo (`66.676` películas y series de TV)**.
   * Aplicamos **decaimiento temporal exponencial** ($e^{-\lambda \Delta t}$) para priorizar la intención reciente del usuario y re-rankeamos con **`LightGBM LambdaMART`** entrenado sobre sesiones humanas disjuntas (`0%` fuga).
2. **Evaluación *Leave-One-Out* Temporal sobre 400 Usuarios Humanos Reales (`8.042` candidatas @ `K=10`):**
   * **Solo Géneros:** `Recall@10 = 0,50%` | `NDCG@10 = 0,0018`
   * **Popularidad Global Pura:** `Recall@10 = 2,75%` | `NDCG@10 = 0,0163` | `Cobertura = 0,16%`
   * **Solo Contenido + Grafo Actores:** `Recall@10 = 3,75%` | `NDCG@10 = 0,0248`
   * **Híbrido Completo `v13.0` (CF 100% + LambdaMART + Recency Decay + Grafo):** **`Recall@10 = 5,75%` (`11,5x` vs. Géneros y `2,09x` vs. Popularidad)**, **`NDCG@10 = 0,0290` (`16,1x` vs. Géneros)**, **`Recall@100 = 25,75%`** y **`101x` más cobertura** que Popularidad.

---

## 5. Pipeline Dual de Machine Learning `v13.0` (`5-Fold CV` + `Writers nconst` + `IPSW` + `EB-LCB`) y Diseño Minimalista

1. **Predicción Ex-Ante Sin Fuga (`src/investment_ml_model.py`):**
   * **Cero fuga de caché TMDB y sin `startYear` crudo:** Presupuestos hedónicos y semántica de título/género 100% uniformes en las `53.393` obras (`2015–2023`), con corrección de supervivencia **`IPSW`** sobre **`311.017` obras base de `title_basics`** y targets ajustados por exposición de cohorte.
   * **Talento canónico `nconst` + Guionistas (`writers`):** `99,14%` de directores y `93,39%` de guionistas indexados por ID único `nm...` (rescatando `4.044` proyectos con director debutante).
   * **Campeones Unificados + `Isotonic OOF` + `Empirical Bayes LCB`:** `XGBoost` en Éxito (`5-Fold = 0,5174 ± 0,0067`, `Val PR-AUC = 0,5520`, `Test PR-AUC = 0,4891`, `-27%` falsos positivos) y `LightGBM` en Internacionalización (`5-Fold = 0,8050 ± 0,0074`, `Test PR-AUC = 0,8054`), `Walk-Forward 2023` subiendo `+7,54 pp` en M2 (`0,8695`), **`TreeSHAP` C++ nativo** unificado con el simulador y ranking de países sin empates artificiales (**`Spearman ρ = 0,747`** en `Test`).
2. **Interfaz Minimalista Centrada en Títulos (`web/`):**
   * **Protagonismo del Título:** Hero limpio, título siempre visible en reposo en cada póster (`.card-resting-scrim`), hover depurado y divulgación progresiva mediante `<details class="minimal-drawer">`.

---

## 6. Comandos Rápidos

```powershell
# 1. Encender la plataforma web minimalista (http://127.0.0.1:8000 — Debugger técnico oculto con Ctrl+D)
python run_app.py

# 2. Correr las 11 pruebas automáticas de calidad
python -m unittest discover -s tests -v

# 3. Re-entrenar el pipeline ML v12.0 (70/15/15 + 5-Fold K-Fold CV + Walk-Forward + TreeSHAP)
python src/investment_ml_model.py
```
