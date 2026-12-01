# Auditoría Financiera en USD Constantes 2024 (CPI-U) y Sesgo Empírico IMDb (ITU)

* **Películas auditadas con presupuesto verificado (TMDB):** `253` largometrajes internacionales (*proxy de paridad de costos locales de rodaje; las series de TV no reportan presupuesto público estandarizado en TMDB*).
* **Ajuste por Inflación:** Todos los presupuestos históricos fueron deflactados a **USD Constantes de 2024** mediante el índice oficial **US BLS CPI-U** (`data/macro_internet_population_reference.json`).
* **Benchmark Hollywood (`US`, USD 2024):** `USD 22.0M` por producción equivalente.
* **Penetración Empírica de Votantes IMDb:** Calculada dividiendo el volumen real de votos IMDb del país sobre su población conectada a internet (**ITU / Banco Mundial**), sin constantes arbitrarias en el código.

## Top 12 Mercados por Eficiencia de Capital Real (Horas Top 10 / USD 1M de 2024)

| País | Costo Mediano Real (USD 2024 M) | ROI Taquilla Mediano | Penetración Empírica IMDb | Factor Corrección Sesgo | Horas Top 10 por USD 1M |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ES - España | USD 6.63M | 4.69x | 0.49 | 1.19x | **14.87M h** |
| KR - Corea del Sur | USD 9.82M | 7.84x | 0.60 | 1.15x | **7.8M h** |
| NO - Noruega | USD 4.9M | 2.48x | 0.67 | 1.12x | **6.86M h** |
| IS - Islandia | USD 3.4M | 2.62x | 0.75 | 1.09x | **6.83M h** |
| AR - Argentina | USD 3.98M | 7.87x | 0.49 | 1.19x | **5.79M h** |
| CL - Chile | USD 2.6M | 2.55x | 0.36 | 1.24x | **4.65M h** |
| IL - Israel | USD 3.4M | 2.75x | 0.36 | 1.24x | **4.54M h** |
| NL - Países Bajos | USD 3.4M | 2.27x | 0.36 | 1.24x | **4.37M h** |
| RO - Rumania | USD 3.4M | 2.95x | 0.36 | 1.24x | **4.21M h** |
| CZ - República Checa | USD 3.2M | 2.53x | 0.36 | 1.24x | **4.08M h** |
| DK - Dinamarca | USD 5.58M | 3.64x | 0.83 | 1.06x | **3.87M h** |
| IN - India | USD 6.12M | 4.03x | 0.90 | 1.04x | **3.83M h** |
