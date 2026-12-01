# 🎬 Guía Sencilla y Completa del Proyecto: Netflix Global Analytics (v8.0)

Este documento explica **de principio a fin y en palabras simples** cómo está armado todo el proyecto, qué hace cada archivo, cómo funcionan sus algoritmos matemáticos e Inteligencia Artificial sin sesgos ni trampas metodológicas, y cómo usar la plataforma web.

---

## 1. ¿Cuál es el objetivo del proyecto? (En pocas palabras)

Netflix enfrenta dos grandes decisiones estratégicas:
1. **Negocio e Inversión Internacional:** Producir en Hollywood cuesta una mediana de **USD 22 millones** (en dólares constantes de 2024) y el mercado anglosajón está saturado. Necesitamos decidir con datos reales **en qué país abrir el próximo estudio propio** (*Escenario A*), **dónde comprar licencias económicas de "Joyas Escondidas"** (*Escenario B*), **qué género exacto filmar en cada país** y **cuánto aporta causalmente localizar una obra a varios idiomas** sin confundirlo con su fama previa.
2. **Producto e Inteligencia Artificial:** Con más de **132.000 títulos**, construimos una **plataforma web idéntica a Netflix** que arranca en menos de 1 segundo, nivela de forma justa los títulos populares con las joyas poco conocidas (**Dual TF-IDF L2**), capta conceptos mediante **Embeddings Semánticos (`SVD 96d`)**, recorre un **Grafo de 66.030 Actores** y recuerda tus perfiles en una base de datos real (`SQLite`).

---

## 2. Mapa Sencillo de Archivos: ¿Qué hace cada uno?

```text
Netflix/
│
├── run_app.py                        👉 BOTÓN DE ENCENDIDO: Levanta el servidor y abre el navegador automáticamente.
├── server.py                         👉 API WEB (FastAPI): Rutas rápidas, sesiones, pósters no bloqueantes y SQL seguro.
├── main.py                           👉 PIPELINE REPRODUCIBLE (7 Etapas): Ejecuta de punta a punta todo el análisis.
├── recomendar.py                     👉 MODO CONSOLA: Permite consultar recomendaciones desde la terminal.
├── config.py / leer_datasets.py      👉 CONFIGURACIÓN Y CONECTOR: Rutas y lectura privada de credenciales (.env).
├── Dockerfile / render.yaml          👉 DESPLIEGUE CLOUD: Configuración lista para subir a internet (Docker / Render).
├── .github/workflows/ci.yml          👉 INTEGRACIÓN CONTINUA: Corre automáticamente las 9 pruebas en GitHub Actions.
│
├── data/
│   ├── macro_internet_population_reference.json • Tabla oficial CPI-U (inflación EE.UU.) y usuarios de internet (ITU).
│   ├── tmdb_titles_cache.json        • Metadatos en español, pósters, tráilers y presupuestos verificados de TMDB.
│   └── user_sessions.db              • Base SQLite WAL con caché LRU acotada donde se guardan tus perfiles y Mi Lista.
│
├── src/                              🧠 MÓDULOS DE CIENCIA DE DATOS, ECONOMETRÍA E IA
│   ├── stage1_ingestion.py           • Etapa 1: Comprime +40M de filas con DuckDB a Parquet (-87% de peso).
│   ├── stage2_eda_cleaning.py        • Etapa 2: Joins 1:1, desambiguación SQL de homónimos, países TMDB y Nota Bayesiana.
│   ├── stage3_history_trends.py      • Etapa 3: Evolución del cine internacional del VHS al Streaming (1980-2024).
│   ├── stage4_hubs_decision.py       • Etapa 4: Clasificación estratégica de países (Hubs vs. Joyas Escondidas).
│   ├── stage5_recommender.py         • Etapa 5: Motor Híbrido v8 (Dual L2 TF-IDF + SVD 96d + Índice O(1) + MMR).
│   ├── actor_graph.py                • Red de Talentos: Grafo de 66.030 actores (1-Hop y 2-Hop) con caché binaria.
│   ├── audit_budgets_and_bias.py     • Presupuestos en USD Constantes 2024 (CPI) + penetración empírica IMDb/ITU.
│   ├── causal_and_genre_analytics.py • Inferencia Causal Pre-Tratamiento (CEM), sensibilidad 2021-2024 y País×Género.
│   ├── evaluate_recommender.py       • Evaluación Sin Circularidad (Zero-Leakage con enmascaramiento de protagonista).
│   ├── business_service.py           • Servicio modular dinámico de negocio (cero datos hardcodeados en el servidor).
│   ├── session_store.py              • Persistencia SQLite WAL con memoria LRU acotada (sin fugas de RAM).
│   └── tmdb_client.py / paises.py    • Integración TMDB en español y normalización ISO de países.
│
├── tests/test_netflix_system.py      ✅ 9 PRUEBAS AUTOMÁTICAS DE CALIDAD (Seguridad, Causalidad, Zero-Leakage y Web)
└── web/                              🖥️ INTERFAZ NETFLIX MODULAR (index.html, css/netflix.css, js/ui_helpers.js, js/app.js)
```

---

## 3. Rigor Metodológico y Econométrico (Explicado Simple)

### A. Joins 1:1, Homónimos en SQL y Promedio Bayesiano (`stage2`)
* Agregamos `title.akas` priorizando el título original (`isOriginalTitle = 1`), desambiguamos homónimos directamente en SQL con `ROW_NUMBER()` por votos (para que solo la serie verdadera *"You"* reciba las horas del Top 10), preservamos los países productores verificados de TMDB y aplicamos el **Promedio Bayesiano ($WR$, $m = 1.002$)** contra el ruido de pocos votos.

### B. Presupuestos en Dólares Constantes de 2024 (Inflación CPI) y Sesgo Empírico IMDb (`audit_budgets_and_bias.py`)
* **Ajuste por inflación:** Un millón de dólares de 1995 no vale lo mismo que hoy. Deflactamos los **253 presupuestos reales de largometrajes de TMDB** a **USD Constantes de 2024** usando el índice oficial **US BLS CPI-U**.
* **Sesgo IMDb medido con datos reales:** En lugar de inventar números a mano, dividimos los **votos reales de IMDb de cada país sobre su población conectada a internet (ITU / Banco Mundial)** para compensar de forma justa a mercados emergentes subrepresentados.

### C. Inferencia Causal Pre-Tratamiento y Robustez Temporal 2021–2024 (`causal_and_genre_analytics.py`)
* **Sin sesgo post-tratamiento (Rubin / Pearl):** Para medir cuánto ayuda localizar una obra a $\ge 4$ idiomas en `title.akas` (*proxy de doblaje/subtitulado comercial*), **no condicionamos en los votos finales** (porque los votos crecen después del estreno). Emparejamos estrictamente sobre variables **anteriores al estreno**: País, Género, Época, Formato, Duración y **Reputación Ex-Ante del Director** (si ese director ya tenía un éxito en años *anteriores*). Resultado: **`+12,02 países extra` de efecto causal puro (`t = 20,82`, `p < 0,0001`)**.
* **Control de ventana del Netflix Top 10 (2021–2024):** Como Netflix publicó su ranking de horas desde junio de 2021, verificamos la correlación de Spearman entre evaluar `2015–2024` vs. estrictamente `2021–2024`: **`ρ = 0,802`**, confirmando que los líderes (**Corea del Sur, España, Japón, Nórdicos**) se mantienen firmes.

---

## 4. Cómo Funciona la IA v8 (Y cómo se evaluó sin trampas ni circularidad)

1. **Doble Espacio TF-IDF L2 Nivelado (`stage5_recommender.py`):**
   * Separamos los **metadatos estructurados** (presentes en el **100% de los 66.408 títulos** con norma `1.0` exacta) de las **sinopsis en texto**, para que tener una sinopsis larga en caché nunca tape ni perjudique a las joyas ocultas del catálogo.
2. **Evaluación *Zero-Leakage* (Sin Circularidad en `evaluate_recommender.py`):**
   * Tomamos 200 sesiones reales de películas unidas por un mismo protagonista, **borramos al 100% el nombre de ese protagonista del historial** y obligamos a los modelos a encontrar la película oculta entre **19.335 candidatas (`Top 10` = `0,05%` del catálogo)**:
     * **Popularidad Pura:** `Recall@10 = 0,00%` | `NDCG@10 = 0,0000`
     * **Solo Géneros:** `Recall@10 = 0,50%` | `NDCG@10 = 0,0016`
     * **Nuestro Híbrido Dual L2 + SVD + Grafo 2-Hop:** **`Recall@10 = 3,00%` (`6 veces` superior a Solo Géneros y `60 veces` superior al azar)** y **`NDCG@10 = 0,0194` (`12,1 veces` superior)**.
3. **Contextual Bandit con Impresiones Reales (`ui_helpers.js` + `server.py`):**
   * Un `IntersectionObserver` cuenta cuántas carátulas viste en pantalla (`pulls`) aunque no hagas clic, calculando el **CTR empírico real (`clics / impresiones`)**, con soporte para **pantallas táctiles móviles** y cierre accesible con tecla **`Escape`**.

---

## 5. Comandos Rápidos

```powershell
# 1. Encender la plataforma web (http://127.0.0.1:8000 — Panel técnico oculto con Ctrl+D)
python run_app.py

# 2. Correr las 9 pruebas automáticas de calidad
python -m unittest discover -s tests -v

# 3. Ejecutar las 7 etapas completas del pipeline analítico
python main.py --all
```
