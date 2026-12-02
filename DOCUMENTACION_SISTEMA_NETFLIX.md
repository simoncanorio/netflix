# 🎬 Guía Sencilla y Completa del Proyecto: Netflix Global Analytics (v9.0)

Este documento explica **de principio a fin y en palabras simples** cómo está armado todo el proyecto, qué hace cada archivo, cómo funcionan sus algoritmos matemáticos, econométricos y de Filtrado Colaborativo Real sin sesgos ni trampas metodológicas, y cómo usar la plataforma web.

> 📐 **¿Buscás el detalle matemático profundo, fórmulas, tablas comparativas `XGBoost` vs. `LightGBM` vs. `Random Forest` vs. `Regresión Logística`, tratamiento de outliers y curvas `PR-AUC`?** Consultá **[`MODELOS_IA_Y_METRICAS_DETALLADAS.md`](MODELOS_IA_Y_METRICAS_DETALLADAS.md)**.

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
│   ├── stage5_recommender.py                   • Etapa 5: Motor Híbrido v9 (CF MovieLens 64d + Dual TF-IDF + SVD 96d + Grafo O(1)).
│   ├── actor_graph.py                          • Red de Talentos: Grafo de 66.030 actores (1-Hop y 2-Hop) con caché binaria.
│   ├── audit_budgets_and_bias.py               • Presupuestos en USD Constantes 2024 (CPI) + penetración empírica IMDb/ITU.
│   ├── causal_and_genre_analytics.py           • Inferencia Causal Pre-Tratamiento (ATT +15.71 países) y robustez 2021-2024.
│   ├── evaluate_recommender.py                 • Benchmark Zero-Leakage sobre 400 usuarios humanos reales de MovieLens.
│   ├── business_service.py / generar_graficos.py• Servicio dinámico y gráficos PNG/HTML 100% unificados.
│   └── session_store.py / tmdb_client.py       • Persistencia SQLite LRU e integración TMDB en español.
│
├── tests/test_netflix_system.py                ✅ 10 PRUEBAS AUTOMÁTICAS DE CALIDAD
└── web/                                        🖥️ INTERFAZ NETFLIX LIMPIA (index.html, css/netflix.css, js/ui_helpers.js, js/app.js)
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

## 4. Cómo Funciona la IA Híbrida v9 con Filtrado Colaborativo Real (`MovieLens`)

1. **Fusión de Filtrado Colaborativo Humano + Contenido + Grafo:**
   * Cruzamos por `imdbId` (`tconst`) las calificaciones de usuarios humanos reales del dataset público **MovieLens (GroupLens)**, entrenando embeddings colaborativos **`SVD 64d`** sobre la matriz dispersa usuario-película (qué ven juntas las personas reales más allá de las etiquetas) y combinándolos con **Dual TF-IDF L2**, **SVD Semántico (`96d`)** y **Grafo de Talentos 2-Hop (`66.030` actores)**.
2. **Evaluación *Leave-One-Out* Temporal sobre 400 Usuarios Humanos Reales (`8.042` candidatas @ `K=10`):**
   * Ocultamos cronológicamente la última película favorita ($\ge 4.0\star$) de cada persona **antes** de entrenar el SVD colaborativo (**0% de fuga de datos**):
     * **Solo Géneros:** `Recall@10 = 0,50%` | `NDCG@10 = 0,0018` | `Cobertura = 12,88%`
     * **Popularidad Global Pura:** `Recall@10 = 2,75%` | `NDCG@10 = 0,0163` | `Cobertura = 0,16%` *(repite siempre los mismos éxitos)*
     * **Solo Contenido + Grafo Actores:** `Recall@10 = 3,75%` | `NDCG@10 = 0,0248` | `Diversidad = 24,2%`
     * **Híbrido Completo v9 (Colaborativo MovieLens + Contenido + Grafo):** **`Recall@10 = 4,75%` (`9,5x` vs. Géneros, `+73%` vs. Popularidad y `+27%` vs. Solo Contenido)** y **`NDCG@10 = 0,0260` (`14,4x` vs. Géneros)**, con **`119x` más cobertura de catálogo** que Popularidad.

---

## 5. Comandos Rápidos

```powershell
# 1. Encender la plataforma web (http://127.0.0.1:8000 — Panel técnico oculto con Ctrl+D)
python run_app.py

# 2. Correr las 10 pruebas automáticas de calidad
python -m unittest discover -s tests -v

# 3. Ejecutar las 7 etapas completas del pipeline analítico
python main.py --all
```
