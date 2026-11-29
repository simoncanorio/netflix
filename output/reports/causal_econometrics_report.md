# Inferencia Causal del Doblaje (CEM) y Especialización País × Género

## 1. Aislamiento del Efecto Causal Neto del Doblaje (`>= 4 idiomas`)

- **Método:** *Coarsened Exact Matching* controlando simultáneamente por País, Género Principal, Lustro de Estreno, Nivel de Fama (`log10(numVotes)`) y Nivel de Calidad.
- **Muestra emparejada:** `1,331` títulos doblados comparados contra `9,060` controles idénticos.
- **Diferencia Observacional Ingenua (sin controlar fama):** `+14.46` países (`3.07x`).
- **Efecto Causal Neto (`ATT`):** **`+6.90` países extra** (IC 95%: `[6.26, 7.55]`, `t = 20.99`, `p < 0.0001`), equivalente a un multiplicador causal puro de **`1.60x`**.
- **Sesgo de Selección Aislando Fama Previa:** El `52.3%` del salto bruto se debía a que los blockbusters se doblan más; el resto es **expansión causal pura generada por la localización lingüística**.

## 2. Receta Ganadora por Mercado (Especialización Cultural #1)

| País | Género Insignia Recomendado | Índice Ventaja (0-100) | Rating Bayesiano | Muestra |
| :--- | :--- | :---: | :---: | :---: |
| **KR - Corea del Sur** | Drama | **99.0/100** | ★ 7.42 | 54 títulos |
| **ES - España** | Crimen | **86.5/100** | ★ 6.84 | 21 títulos |
| **JP - Japón** | Animación | **88.5/100** | ★ 7.22 | 23 títulos |
| **FR - Francia** | Drama | **64.1/100** | ★ 6.77 | 134 títulos |
| **DE - Alemania** | Crimen | **59.6/100** | ★ 6.83 | 57 títulos |
| **IN - India** | Crimen | **86.2/100** | ★ 7.5 | 69 títulos |
| **DK - Dinamarca** | Drama | **67.3/100** | ★ 6.91 | 24 títulos |
| **AR - Argentina** | Crimen | **56.4/100** | ★ 6.78 | 13 títulos |
| **IT - Italia** | Drama | **50.4/100** | ★ 6.7 | 110 títulos |
| **NO - Noruega** | Drama | **46.5/100** | ★ 6.6 | 16 títulos |
| **BR - Brasil** | Drama | **38.8/100** | ★ 6.71 | 120 títulos |
| **TR - Turquía** | Crimen | **46.3/100** | ★ 6.49 | 151 títulos |
