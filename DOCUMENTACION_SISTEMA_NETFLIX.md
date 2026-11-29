# 🎬 Guía Sencilla y Completa del Proyecto: Netflix Global Analytics (v7.0)

Este documento explica **de principio a fin y en palabras simples** cómo está armado el proyecto, dónde está cada archivo, qué hacen sus algoritmos matemáticos e Inteligencia Artificial por detrás y cómo usar cada herramienta de la aplicación web.

---

## 1. ¿Cuál es el objetivo del proyecto? (En pocas palabras)

Netflix enfrenta dos grandes decisiones estratégicas:
1. **Negocio e Inversión Internacional:** Producir en Hollywood cuesta una mediana de **USD 22 millones** por título y está saturado. Necesitamos decidir con datos reales **en qué país abrir el próximo estudio propio** (*Escenario A*), **dónde comprar licencias económicas de "Joyas Escondidas"** (*Escenario B*), **qué género exacto filmar en cada país** y **cuánto aporta realmente el doblaje** sin confundirlo con la fama previa.
2. **Producto e Inteligencia Artificial:** Con más de **132.000 títulos**, construimos una **plataforma web estilo Netflix** que arranca en menos de 1 segundo, entiende conceptos y sinopsis mediante **Embeddings Semánticos (`SVD`)**, recorre un **Grafo de 66.030 Actores**, diversifica resultados (`MMR`) y recuerda tus perfiles en una base de datos real (`SQLite`).

---

## 2. Mapa Sencillo de Archivos: ¿Qué hace cada uno?

```text
Netflix/
│
├── run_app.py                        👉 BOTÓN DE ENCENDIDO: Levanta el servidor y abre el navegador solo.
├── server.py                         👉 CEREBRO DE LA WEB (FastAPI): API ultrarrápida con caché O(1) y SQL seguro.
├── main.py                           👉 PIPELINE REPRODUCIBLE (7 Etapas): Procesa datos, costos, causalidad y tests IA.
├── recomendar.py                     👉 MODO CONSOLA: Permite consultar recomendaciones desde la terminal.
├── config.py / leer_datasets.py      👉 CONFIGURACIÓN Y CONECTOR: Rutas y lectura privada de credenciales (.env).
├── Dockerfile / render.yaml          👉 DESPLIEGUE CLOUD: Configuración lista para subir a internet (Docker / Render).
├── .github/workflows/ci.yml          👉 INTEGRACIÓN CONTINUA: Ejecuta automáticamente los tests en GitHub Actions.
│
├── src/                              🧠 MÓDULOS DE CIENCIA DE DATOS, ECONOMETRÍA E IA
│   ├── stage1_ingestion.py           • Etapa 1: Comprime +40M de filas con DuckDB a Parquet (-87% de peso).
│   ├── stage2_eda_cleaning.py        • Etapa 2: Joins 1:1 sin duplicados, limpieza de homónimos y Nota Bayesiana.
│   ├── stage3_history_trends.py      • Etapa 3: Evolución del cine internacional del VHS al Streaming (1980-2024).
│   ├── stage4_hubs_decision.py       • Etapa 4: Clasificación estratégica de países (Hubs vs. Joyas Escondidas).
│   ├── stage5_recommender.py         • Etapa 5: Motor Híbrido v7 (NLP + SVD 96d + Índice O(1) + Diversidad MMR).
│   ├── actor_graph.py                • Red de Talentos: Grafo de 66.030 actores (1-Hop y 2-Hop) con caché binaria.
│   ├── audit_budgets_and_bias.py     • Costos Reales y Sesgo: Presupuestos USD de TMDB + ajuste de sesgo IMDb.
│   ├── causal_and_genre_analytics.py • Inferencia Causal del Doblaje (Matching CEM) + Matriz País × Género.
│   ├── evaluate_recommender.py       • Auditoría Científica: Experimento Leave-One-Out (Recall@10 = 52,22%).
│   ├── session_store.py              • Persistencia SQLite WAL: Guarda perfiles, Mi Lista y Continuar Viendo.
│   └── tmdb_client.py / paises.py    • Integración TMDB en español y normalización ISO de países.
│
├── tests/test_netflix_system.py      ✅ 8 PRUEBAS AUTOMÁTICAS DE CALIDAD (Seguridad, Datos, Causalidad, IA y Web)
└── web/                              🖥️ INTERFAZ NETFLIX PREMIUM (index.html, css/netflix.css, js/app.js)
```

---

## 3. Las Claves de Ciencia de Datos y Econometría (Explicadas Simple)

### A. Promedio Bayesiano ("Nota Justa") y Cero Duplicados (`stage2`)
* Resumimos primero `title.akas` a **1 fila por película** (0% duplicación), limpiamos **2.805 títulos homónimos** (como *"You"*) y aplicamos la fórmula Bayesiana ($m = 1.002$ votos, media mundial $C = 6,82$) para que películas con 5 votos de amigos no engañen al ranking.

### B. Inferencia Causal del Doblaje: ¿Correlación o Causalidad Real? (`causal_and_genre_analytics.py`)
* **La pregunta difícil:** *"Las películas dobladas a $\ge 4$ idiomas llegan a 3 veces más países, pero ¿es gracias al doblaje o las doblaron porque ya eran famosas?"*
* **Cómo lo demostramos científicamente (*Coarsened Exact Matching*):** Emparejamos **1.331 películas dobladas** contra **9.060 películas idénticas sin doblar** (mismo país, mismo género, misma época, misma cantidad de votos/fama y misma nota).
* **Resultado:** Aislando la fama previa, doblar una obra genera un **Efecto Causal Puro (`ATT`) de `+6,90 países extra`** (Intervalo de Confianza 95%: `[6,26 ; 7,55]`, `t = 20,99`, `p < 0,0001`, multiplicador neto **`1,60x`**).

### C. Matriz `País × Género`: ¿Qué conviene filmar en cada país?
En vez de invertir a ciegas, medimos en qué género brilla cada mercado:
* **Corea del Sur (`KR`):** Drama & Thriller de supervivencia (**`99,0/100`**).
* **Japón (`JP`):** Animación & Sci-Fi (**`88,5/100`**).
* **España (`ES`) e India (`IN`):** Crimen / Suspenso (**`86,5/100`** y **`86,2/100`**).
* **Dinamarca (`DK`) y Argentina (`AR`):** Drama nórdico (**`67,3/100`**) y Policial / Crimen argentino (**`56,4/100`**), con costos entre **65% y 85% menores** que los **USD 22M** de Hollywood.

---

## 4. Cómo Funciona el Motor de IA v7 y la Aplicación Web

1. **Arranque Sub-Segundo e Índice `O(1)`:** La primera vez que corre, guarda el grafo y las matrices matemáticas precalculadas en `output/cache/`. Desde la segunda vez, **levanta en menos de 1 segundo** y responde recomendaciones en **< 5 milisegundos**.
2. **Comprensión de Conceptos (`SVD 96d`) + Variedad (`MMR`):**
   * Combina palabras exactas (`TF-IDF`) con **96 dimensiones de significado latente (`TruncatedSVD`)**, conectando historias similares aunque usen palabras distintas.
   * Aplica **Maximal Marginal Relevance (`MMR`)** para no llenarte la pantalla con 10 películas casi idénticas.
   * Validado científicamente: **`Recall@10 = 52,22%`** vs. `11,67%` del baseline por géneros (**4,5 veces más preciso**).
3. **Experiencia Limpia Estilo Netflix:**
   * **Barra superior despejada:** Solo muestra las secciones principales en una sola línea, el buscador inteligente y tu perfil activo.
   * **Hero Rotativo con Vista Previa de Video**, **Top 10 con números gigantes SVG (`1`–`10`)**, **Píldoras de Estado de Ánimo (*Moods*)**, **Perfiles en vivo (`¿Quién está viendo?`)**, **`👍 / 👎`**, **`Continuar viendo`** y **Curva de Notas por Episodio** en series.
   * **Buscador Inteligente con Autocompletado y Tolerancia a Errores (*Fuzzy Search*):** Si escribís `"stranger tings"` o `"darin"` sin tilde, te corrige automáticamente y encuentra los títulos y actores.
   * **Panel Técnico Oculto (`Ctrl + D`):** El diagnóstico del **Grafo de Actores** y las métricas de IA permanecen ocultos para no ensuciar la vista; presionando **`Ctrl + D`** podés abrirlos (y tocar *Ampliar* para ver la red en pantalla completa) o imprimir un **Reporte Ejecutivo PDF limpio** (`@media print`).

---

## 5. Comandos Rápidos

```powershell
# Encender la plataforma web (http://127.0.0.1:8000)
python run_app.py

# Correr las 8 pruebas automáticas de calidad
python -m unittest discover -s tests -v

# Re-ejecutar las 7 etapas del pipeline analítico
python main.py --all
```
