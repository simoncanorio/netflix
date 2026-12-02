# 🎬 Netflix Global Streaming, Collaborative & Graph AI & Executive Decision Analytics (v9.0)

![Tests Passing](https://github.com/simoncanorio/netflix/actions/workflows/ci.yml/badge.svg)

**Proyecto Estratégico de Ciencia de Datos, Econometría Causal y Sistemas de Recomendación Híbridos — Taller 2 (Universidad Austral)**

Plataforma interactiva estilo Netflix y pipeline reproducible de 7 etapas diseñado para responder con rigor estadístico, económico e IA en tiempo real dos desafíos centrales:
1. **Estrategia de Inversión Internacional (CAPEX en USD Constantes 2024, Control Geopolítico & Causalidad Pre-Tratamiento):** *¿Dónde abrir estudios propios (Corea del Sur, Argentina, Dinamarca), dónde co-producir en mercados maduros, dónde licenciar "Joyas Low-Cost" (< USD 5M), qué mercados excluir por bloqueo regulatorio SVOD (China, Rusia) y cuál es el efecto causal puro de localizar contenido (+15,71 regiones, t = 36,83)?*
2. **IA Híbrida con Filtrado Colaborativo Real (`MovieLens`) & Grafo de Talentos:** *¿Cómo recomendar cine y series internacionales en <5 ms combinando patrones reales de consumo humano (MovieLens SVD 64d) + Dual L2 TF-IDF + SVD Semántico 96d + Grafo de 66.030 Actores y 99,14% de Directores Reales, validado sobre 400 usuarios humanos reales con partición temporal sin fuga (`9,5x` Recall@10 y `14,4x` NDCG@10 vs. baseline de géneros)?*

👉 **[Leer la Guía Completa Explicada de Forma Sencilla (`DOCUMENTACION_SISTEMA_NETFLIX.md`)](DOCUMENTACION_SISTEMA_NETFLIX.md)**
👉 **[Leer el Whitepaper Técnico Exhaustivo de Modelos ML, Curvas PR-AUC y Métricas (`MODELOS_IA_Y_METRICAS_DETALLADAS.md`)](MODELOS_IA_Y_METRICAS_DETALLADAS.md)**

---

## 🚀 Ejecución Rápida (Arranque Instantáneo)

```bash
pip install -r requirements.txt
python run_app.py
```

Abrí en tu navegador: **`http://127.0.0.1:8000`** *(El panel de diagnóstico de Grafo & IA está oculto para mantener limpia la interfaz y puede abrirse con **`Ctrl + D`**).*

---

## 🏆 Fortalezas Metodológicas y de Ingeniería (v9.0)

* **🌍 Desambiguación Real de Países Productores (0% `XWW`) y 99,14% de Directores (`title.crew`):** Elimina el sesgo alfabético de IMDb `title.akas` (`AE/AU/CA`) infiriendo el origen real por coincidencia con `originalTitle` + lengua autóctona + verificación TMDB, y extrae `131.743` directores reales para el recomendador, los modales y el control causal.
* **🤝 Filtrado Colaborativo Humano Real (`MovieLens`) + Evaluación Temporal Sin Fuga:** Integra vectores colaborativos `SVD 64d` entrenados sobre usuarios reales de GroupLens MovieLens (excluyendo estrictamente el ítem objetivo de prueba), superando sobre **400 usuarios humanos reales** a Popularidad (`+73%` Recall@10, `119x` cobertura), a Solo Géneros (`9,5x` Recall@10) y al modelo puro de Contenido+Grafo (`4,75%` vs `3,75%`).
* **📊 Realismo Geopolítico, Costos CPI-2024 y Causalidad Pre-Tratamiento:** Excluye jurisdicciones sin operación directa de Netflix (`CN`, `RU`, `IR`) de asignaciones de CAPEX propio, separa *Co-Producciones en Mercados Maduros* de verdaderas *Joyas Low-Cost* (`< USD 5M`), mide el impacto causal de localización sin variables post-tratamiento (`+15,71 regiones`) y confirma robustez en **2021–2024 (`Spearman ρ = 0,923`)**.
* **🔒 Concurrencia Thread-Safe, Unificación Visual y 10 Tests CI:** Escritura atómica con `TMDB_CACHE_LOCK` (`.tmp -> os.replace`), coherencia 1:1 entre gráficos estáticos (`output/figures/*.png`) y tablero web (`>= 5 regiones`), sesiones SQLite LRU, Bandit con CTR real y 10 tests automáticos en GitHub Actions.
