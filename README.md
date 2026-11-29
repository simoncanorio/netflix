# 🎬 Netflix Global Streaming, Graph AI & Executive Decision Analytics (v7.0)

![Tests Passing](https://github.com/simoncanorio/netflix/actions/workflows/ci.yml/badge.svg)

**Proyecto Estratégico de Ciencia de Datos, Econometría Causal y Sistemas de Recomendación — Taller 2 (Universidad Austral)**

Plataforma interactiva estilo Netflix y pipeline reproducible de 7 etapas diseñado para responder con rigor estadístico e IA en vivo dos desafíos centrales:
1. **Estrategia de Inversión Internacional (CAPEX, Causalidad & Portafolio):** *¿Dónde abrir estudios propios (Escenario A), dónde licenciar "Joyas Escondidas" (Escenario B), qué género exacto producir en cada país y cuál es el efecto causal puro del doblaje aislando la fama previa?*
2. **IA & Producto Sub-Segundo:** *¿Cómo recomendar cine y series internacionales en <5 ms combinando NLP bilingüe, Embeddings Semánticos Latentes (`SVD 96d`), diversificación `MMR`, feedback `👍/👎` y un Grafo de 66.030 Actores (`Recall@10 = 52,22%`)?*

👉 **[Leer la Guía Completa Explicada de Forma Sencilla (`DOCUMENTACION_SISTEMA_NETFLIX.md`)](DOCUMENTACION_SISTEMA_NETFLIX.md)**

---

## 🚀 Ejecución Rápida (Arranque Instantáneo)

```bash
pip install -r requirements.txt
python run_app.py
```

Abrí en tu navegador: **`http://127.0.0.1:8000`** *(El panel técnico de Grafo & IA está oculto para mantener limpia la interfaz y puede abrirse cuando quieras presionando **`Ctrl + D`**).*

---

## 🏆 Diferenciales Clave (v7.0)

* **⚡ Motor Híbrido v7 con Caché Binaria, `SVD 96d`, Índice `O(1)` y `MMR`:** Levanta en **<1 segundo** tras cachear artefactos, capta relaciones conceptuales en sinopsis mediante reducción dimensional latente (`TruncatedSVD`), diversifica carruseles con *Maximal Marginal Relevance* y alcanza **`Recall@10 = 52,22%`** (**4,47x** sobre el baseline por géneros).
* **🧪 Econometría Causal (`Coarsened Exact Matching`) y Matriz `País × Género`:** Empareja `1.331` títulos doblados contra `9.060` controles idénticos demostrando un **Efecto Causal Puro (`ATT`) de `+6,90 países`** (`IC 95%: [6,26 ; 7,55]`, `t = 20,99`, `p < 0,0001`), complementado con el **Mapa de Calor País × Género**, **Presupuestos Reales TMDB**, **Ajuste de Sesgo IMDb** y el **Optimizador de Portafolio Multi-País**.
* **🎨 Experiencia Netflix Limpia y Fiel:** Hero rotativo con vista previa de video, **Top 10 con números gigantes SVG**, píldoras de **Moods**, buscador con **Autocompletado + Fuzzy Search** tolerante a errores de tipeo, selector de **Perfiles en SQLite**, **`👍/👎`**, **`Continuar viendo`**, **Curva de Episodios**, reporte PDF limpio (`@media print`) y panel técnico oculto bajo atajo **`Ctrl + D`** (con opción de ampliar el grafo a pantalla completa).
* **✅ Calidad de Ingeniería & CI/CD:** Credenciales en `.env`, SQL parametrizado, `Dockerfile` + `render.yaml`, pipeline unificado de 7 etapas (`python main.py --all`) y **8 tests automáticos** validados en **GitHub Actions CI**.

---

## 🧪 Pruebas Automáticas y Pipeline

```bash
# Ejecutar las 8 pruebas unitarias y de integración
python -m unittest discover -s tests -v

# Ejecutar el pipeline reproducible completo (Etapas 1 a 7)
python main.py --all
```
