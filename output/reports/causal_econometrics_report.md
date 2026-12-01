# Inferencia Causal Pre-Tratamiento (CEM) y Robustez Temporal 2021-2024

## 1. Efecto Causal Libre de Sesgo Post-Tratamiento (`title.akas >= 4 idiomas`)

- **Corrección de Rubin/Pearl:** Se eliminó `numVotes` (variable post-estreno afectada por la difusión) del condicionamiento. Se empareja estrictamente sobre covariables **pre-tratamiento**: País, Género, Lustro, Formato (`movie`/`tvSeries`), Escala de Metraje y **Reputación Ex-Ante del Director** (éxitos del director en años estrictamente previos `< startYear`).
- **Alcance del Proxy:** `num_idiomas >= 4` mide **Localización Internacional Multi-Idioma** en lanzamientos registrados.
- **Muestra emparejada:** `13,588` títulos localizados vs. `27,598` controles pre-tratamiento idénticos.
- **Efecto Causal Neto (`ATT`):** **`+15.71` países extra** (IC 95%: `[14.87, 16.54]`, `t = 36.83`, `p < 0.0001`, multiplicador **`2.34x`**).

## 2. Sensibilidad a la Ventana del Tracker Netflix Top 10 (2015-2024 vs. 2021-2024)

- **Correlación de Rangos de Spearman ($\rho$):** **`0.923`**.
- **Top 3 estricto 2021-2024:** `KR - Corea del Sur, IN - India, AR - Argentina` (confirma que el inicio del reporte Top 10 en junio de 2021 no altera la decisión ejecutiva).
