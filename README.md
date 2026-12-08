# 🎬 Netflix Global Streaming, Hybrid Recommender & Investment ML Platform (`v13.0`)

![Tests Passing](https://github.com/simoncanorio/netflix/actions/workflows/ci.yml/badge.svg)

**Proyecto Estratégico de Ciencia de Datos, Machine Learning Supervisado (`5-Fold CV` + `IPSW` + `EB-LCB`), Econometría Causal y Learning-to-Rank (`LambdaMART`) — Taller 2 (Universidad Austral)**

Plataforma web minimalista centrada en títulos y pipeline reproducible diseñado para responder con rigor estadístico, económico e IA en tiempo real dos desafíos centrales:
1. **Pipeline Dual de Machine Learning `v13.0` (`Country-Blind`, Cero Fuga TMDB & `Empirical Bayes LCB`):** *Dos clasificadores supervisados sin fuga (`XGBoost IPSW+Isotonic` para Éxito y `LightGBM IPSW+Isotonic` para Internacionalización con `Test PR-AUC = 0,8054`), enriquecidos con IDs canónicos `nconst` de Directores (`99,1%`) y **Guionistas (`writers`, `93,4%`)**, corrección de supervivencia **IPSW (`311.017` obras base)**, validación **`Stratified 5-Fold CV`** y **`Walk-Forward 2020–2023`** (sin `startYear` crudo), `Stacking Classifier Chain`, `TreeSHAP` C++ nativo unificado y agregación por país mediante **`Empirical Bayes + 90% LCB`** sin topes artificiales (**`Spearman ρ = 0,747`** en `Test`).*
2. **IA Recomendadora Híbrida `v13.0` (`CF 100%` + `LightGBM LambdaMART` + Decaimiento Exponencial):** *Recomendaciones en `< 5 ms` extendiendo el Filtrado Colaborativo `MovieLens SVD 64d` al **`100%` de películas y series (`66.676` obras)**, decaimiento temporal exponencial ($e^{-\lambda \Delta t}$) y re-ranking supervisado `LambdaMART` sobre sesiones humanas disjuntas (**`Recall@10 = 5,75%`**, **`11,5x`** vs. géneros y **`2,09x`** vs. popularidad sobre 400 usuarios reales).*

👉 **[Leer la Guía Sencilla del Sistema (`DOCUMENTACION_SISTEMA_NETFLIX.md`)](DOCUMENTACION_SISTEMA_NETFLIX.md)**
👉 **[Leer la Documentación Técnica Exhaustiva del EDA (`DOCUMENTACION_EDA_EXHAUSTIVO.md`)](DOCUMENTACION_EDA_EXHAUSTIVO.md)**
👉 **[Leer el Documento Técnico Detallado de Modelos ML v13.0, 5-Fold CV, IPSW, LambdaMART y TreeSHAP (`MODELOS_IA_Y_METRICAS_DETALLADAS.md`)](MODELOS_IA_Y_METRICAS_DETALLADAS.md)**

---

## 🚀 Ejecución Rápida (Arranque Instantáneo)

```bash
pip install -r requirements.txt
python run_app.py
```

Abrí en tu navegador: **`http://127.0.0.1:8000`** *(Interfaz minimalista centrada en títulos; los módulos técnicos se despliegan bajo demanda y el debugger de Grafo & Bandit se abre con **`Ctrl + D`**).*

---

## 🏆 Fortalezas Metodológicas, ML y de Diseño (`v13.0`)

* **🧠 Pipeline Dual ML `v13.0` (`70/15/15` + `5-Fold CV` + `IPSW` + `Writers nconst` + `Isotonic TreeSHAP`):** Elimina toda fuga por disponibilidad de caché TMDB y `startYear` crudo, corrige el sesgo de supervivencia sobre `311.017` obras crudas, rescata `4.044` proyectos de directores debutantes usando el track-record real del guionista (`title.crew`), unifica el campeón exacto con `TreeSHAP` C++ y eleva la correlación país en `Test` a **`Spearman ρ = 0,747`** sin empates artificiales.
* **🤝 Recomendador `v13.0` con Proyección Colaborativa `100%` y `LightGBM LambdaMART`:** Extiende vectores colaborativos humanos a las `66.676` películas y series, modela la recencia exponencial y optimiza `NDCG@10` con Learning-to-Rank (`Recall@10 = 5,75%`, `Recall@100 = 25,75%`).
* **✨ Rediseño Minimalista Centrado en Títulos y Visualización *Storytelling with Data*:** Fuerte jerarquía tipográfica sobre las obras, paneles técnicos bajo demanda (`<details class="minimal-drawer">`) y las 9 figuras estáticas a `300 DPI` + gráficos Plotly refactorizados bajo la metodología de Cole Nussbaumer Knaflic (`src/swd_style.py`, `src/swd_ml_figures.py`, paleta accesible Azul/Ámbar sin rojo+verde, etiquetado directo, lectura en "Z" y *Action Titles*).
* **📊 EDA Exhaustivo Auditado (`DOCUMENTACION_EDA_EXHAUSTIVO.md`):** Cascada poblacional paso a paso, auditoría forense de `72.058` colisiones de títulos homónimos y `9.279` directores ambiguos, taxonomía de faltantes `MCAR/MAR/MNAR` (demostración empírica de asimetría `22,7x` en `tmdb_titles_cache.json`), 14 cuantiles/momentos por variable, leyes de potencia de Pareto, deflactación `US BLS CPI-U 2024` e inferencia causal `CEM`.
* **🔒 Calidad de Producción y 11 Tests CI:** Escritura atómica Thread-Safe (`TMDB_CACHE_LOCK`), sesiones SQLite LRU y **11 pruebas automáticas** unitarias e integrales en `tests/test_netflix_system.py`.
