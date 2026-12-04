# 🎬 Netflix Global Streaming, Hybrid Recommender & Investment ML Platform (`v12.0`)

![Tests Passing](https://github.com/simoncanorio/netflix/actions/workflows/ci.yml/badge.svg)

**Proyecto Estratégico de Ciencia de Datos, Machine Learning Supervisado (`K-Folds` + `Walk-Forward`), Econometría Causal y Sistemas de Recomendación Híbridos — Taller 2 (Universidad Austral)**

Plataforma web minimalista centrada en títulos y pipeline reproducible diseñado para responder con rigor estadístico, económico e IA en tiempo real dos desafíos centrales:
1. **Pipeline Dual de Machine Learning (`Country-Blind`) y Estrategia de Inversión Internacional:** *Dos clasificadores supervisados sin fuga (`XGBoost Cost-Sensitive` para Éxito con `Test PR-AUC = 0,5126` y `LightGBM Cost-Sensitive` para Internacionalización con `Test PR-AUC = 0,7927`), validados con `Stratified 5-Fold CV`, `Walk-Forward 2020–2023`, `GroupKFold` en países nuevos (`+4,66 pp` PR-AUC), `Classifier Chain` y `TreeSHAP`, combinados con costos reales USD 2024, control regulatorio SVOD (`CN`, `RU`, `IR`) e inferencia causal (`+15,71 regiones`, `t = 36,83`) para coronar a **Corea del Sur (`#1 KR`)** e identificar hubs y joyas eficientes.*
2. **IA Recomendadora Híbrida con Filtrado Colaborativo Real (`MovieLens`) & Grafo de Talentos:** *Recomendaciones personalizadas en `< 5 ms` fusionando patrones humanos reales (`MovieLens SVD 64d`) + Dual L2 TF-IDF + SVD Semántico 96d + Grafo de 66.030 Actores y 99,14% de Directores Reales (`9,5x` Recall@10 y `14,4x` NDCG@10 vs. baseline de géneros sobre 400 usuarios reales).*

👉 **[Leer la Guía Sencilla del Sistema (`DOCUMENTACION_SISTEMA_NETFLIX.md`)](DOCUMENTACION_SISTEMA_NETFLIX.md)**
👉 **[Leer el Documento Técnico Detallado de Modelos ML, 5-Fold CV, Curvas PR-AUC y TreeSHAP (`MODELOS_IA_Y_METRICAS_DETALLADAS.md`)](MODELOS_IA_Y_METRICAS_DETALLADAS.md)**

---

## 🚀 Ejecución Rápida (Arranque Instantáneo)

```bash
pip install -r requirements.txt
python run_app.py
```

Abrí en tu navegador: **`http://127.0.0.1:8000`** *(Interfaz minimalista centrada en títulos; los módulos técnicos se despliegan bajo demanda y el debugger de Grafo & Bandit se abre con **`Ctrl + D`**).*

---

## 🏆 Fortalezas Metodológicas, ML y de Diseño (`v12.0`)

* **🧠 Pipeline Dual ML `v12.0` (`70/15/15` + `Stratified 5-Fold CV` + `Walk-Forward` + `Country-Blind` + `TreeSHAP`):** Cero fuga post-estreno (`Pipelines`/`ColumnTransformers` ajustados por fold), tratamiento diferenciado de outliers en `Train` (`IQR` + `log1p` + `RobustScaler`), anonimización geográfica (`+4,66 pp` `PR-AUC` en países nunca vistos), `Classifier Chain` fuera de muestra y simulador en vivo con `TreeSHAP` en `< 1 ms`.
* **✨ Rediseño Minimalista Centrado en Títulos (*Progressive Disclosure*):** Fuerte jerarquía tipográfica sobre las obras (Hero limpio, título permanente en reposo en cada póster, hover depurado) y ocultamiento de información no vital mediante paneles colapsables (`<details class="minimal-drawer">`).
* **🤝 Filtrado Colaborativo Humano Real (`MovieLens`) + Desambiguación Geográfica (0% `XWW`):** Vectores colaborativos `SVD 64d` sin fuga sobre 400 usuarios humanos reales (`4,75%` Recall@10, `119x` más cobertura que Popularidad) y `99,14%` de directores reales (`131.743` obras).
* **🔒 Calidad de Producción y 11 Tests CI:** Escritura atómica Thread-Safe (`TMDB_CACHE_LOCK`), sesiones SQLite LRU y **11 pruebas automáticas** unitarias e integrales en `tests/test_netflix_system.py`.
