# 🎬 Netflix Global Streaming, Graph AI & Executive Decision Analytics (v8.0)

![Tests Passing](https://github.com/simoncanorio/netflix/actions/workflows/ci.yml/badge.svg)

**Proyecto Estratégico de Ciencia de Datos, Econometría Causal y Sistemas de Recomendación — Taller 2 (Universidad Austral)**

Plataforma interactiva estilo Netflix y pipeline reproducible de 7 etapas diseñado para responder con rigor estadístico e IA en tiempo real dos desafíos centrales:
1. **Estrategia de Inversión Internacional (CAPEX en USD Constantes 2024, Causalidad Pre-Tratamiento & Portafolio):** *¿Dónde abrir estudios propios (Escenario A), dónde licenciar "Joyas Escondidas" (Escenario B), qué género exacto producir en cada país y cuál es el efecto causal puro de la localización multi-idioma sin sesgo post-tratamiento?*
2. **IA & Producto Sub-Segundo Sin Sesgos:** *¿Cómo recomendar cine y series internacionales en <5 ms nivelando el catálogo completo (Dual L2 TF-IDF + SVD 96d + Diversidad MMR + Grafo de 66.030 Actores), validado con protocolo estricto Zero-Leakage (`6x` Recall@10 y `12.1x` NDCG@10 vs. baseline)?*

👉 **[Leer la Guía Completa Explicada de Forma Sencilla (`DOCUMENTACION_SISTEMA_NETFLIX.md`)](DOCUMENTACION_SISTEMA_NETFLIX.md)**

---

## 🚀 Ejecución Rápida (Arranque Instantáneo)

```bash
pip install -r requirements.txt
python run_app.py
```

Abrí en tu navegador: **`http://127.0.0.1:8000`** *(El panel de diagnóstico de Grafo & IA está oculto para mantener limpia la interfaz y puede abrirse con **`Ctrl + D`**).*

---

## 🏆 Fortalezas Metodológicas y de Ingeniería (v8.0)

* **🧪 Evaluación *Zero-Leakage* y Doble Espacio Vectorial Nivelado (`src/stage5` & `evaluate_recommender.py`):** Separa `meta_tfidf` (100% cobertura L2 uniforme en `66.408` títulos) de `syn_tfidf` para eliminar el sesgo hacia títulos con sinopsis larga, y valida sobre cohortes con **protagonista enmascarado** logrando **`6,0x` en `Recall@10`** y **`12,1x` en `NDCG@10`** sobre el baseline de géneros sin circularidad.
* **📊 Econometría Causal Pre-Tratamiento, Inflación CPI-2024 y Sensibilidad Temporal:** Empareja exclusivamente sobre covariables previas al estreno (incluyendo **reputación ex-ante del director**, sin condicionar en votos post-estreno), deflacta presupuestos de TMDB a **USD Constantes 2024 (BLS CPI-U)**, calcula empíricamente la penetración de IMDb sobre población con internet (**ITU**) y valida la estabilidad en la ventana **2021–2024 (`Spearman ρ = 0,802`)**.
* **🏗️ Arquitectura Modular, Bandit con CTR Real y Accesibilidad (`business_service.py` & `ui_helpers.js`):** Cero diccionarios hardcodeados en `server.py` (todo calculado dinámicamente desde DuckDB/Parquet), sesiones SQLite WAL con **caché LRU acotada**, tracking de **impresiones visuales reales** para el *Contextual Bandit UCB1*, hidratación TMDB no bloqueante en segundo plano, cierre con **`Escape`** y soporte táctil móvil.
* **✅ 9 Pruebas Automáticas & GitHub Actions CI:** Suite completa (`python -m unittest discover -s tests -v`) verificando seguridad `.env`, joins 1:1, desambiguación SQL, LRU, Zero-Leakage, causalidad pre-tratamiento, CTR Bandit y las 7 etapas de `main.py`.
