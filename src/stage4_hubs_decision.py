"""
ETAPA 4: Identificación de Hubs de Producción y "Joyas Escondidas" (Decisión de Negocio v9.0).
Mejoras económicas y geopolíticas clave:
1. Filtro Regulatorio / Geopolítico Real: Jurisdicciones donde Netflix no opera servicio SVOD directo
   (ej. CN - China continental, RU - Rusia, IR - Irán) se clasifican como 'Mercado Restringido (Solo Licencias Selectivas)'
   y jamás como apertura de estudio propio.
2. Clasificación Sensible a Costos Reales (USD 2024): Evita etiquetar mercados maduros de alto costo
   (ej. Japón, Francia, Alemania, Italia con costos > USD 5M) como 'Licencias Baratas', diferenciando
   'Co-Producción en Mercado Maduro' de verdaderas 'Joyas Escondidas Low-Cost' (< USD 5M, ej. Argentina, India, Polonia, Tailandia).
"""

from pathlib import Path
import duckdb
import pandas as pd

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PARQUET_FILES, PARQUET_DIR, REPORTS_DIR
from src.paises import formatear_pais

# Mercados sin operación directa de suscripción SVOD de Netflix por bloqueo regulatorio o sanciones
RESTRICTED_SVOD_MARKETS = {"CN", "RU", "IR", "KP", "BY"}

# Mercados audiovisuales maduros de costo medio/alto (no clasificables como "licencias baratas")
MATURE_AUDIOVISUAL_MARKETS = {"JP", "FR", "DE", "IT", "ES", "KR", "CA", "AU", "NL", "SE", "NO", "DK", "FI", "CH", "BE", "AT", "HK", "SG", "IL"}


def evaluate_international_hubs() -> pd.DataFrame:
    master_p = PARQUET_FILES["master"]
    out_hubs_p = PARQUET_FILES["hubs"]
    fin_p = PARQUET_DIR / "country_financials_and_bias.parquet"

    print("\n[Etapa 4] Evaluando Hubs Internacionales con restricciones geopolíticas y paridad de costos...")
    con = duckdb.connect()

    baseline = con.execute(f"""
        SELECT 
            AVG(bayesian_rating) AS benchmark_rating,
            AVG(num_regiones) AS benchmark_regions
        FROM '{master_p.as_posix()}'
        WHERE startYear >= 2015
          AND domestic_region NOT IN ('UNKNOWN', 'XWW', 'XWG', 'XEU', 'XAS')
    """).fetchone()

    benchmark_rating = float(baseline[0])
    benchmark_regions = float(baseline[1])

    query = f"""
    WITH filtered AS (
        SELECT 
            tconst,
            domestic_region,
            bayesian_rating,
            num_regiones,
            num_idiomas,
            numVotes,
            in_netflix_top10,
            netflix_horas_vistas
        FROM '{master_p.as_posix()}'
        WHERE startYear >= 2015
          AND domestic_region NOT IN ('US', 'GB', 'UNKNOWN', 'XWW', 'XWG', 'XEU', 'XAS', 'SUHH', 'YUCS', 'CSHH', 'DDDE')
    ),
    country_metrics AS (
        SELECT 
            domestic_region AS codigo_pais,
            COUNT(*) AS total_titulos,
            ROUND(AVG(bayesian_rating), 2) AS rating_bayesiano_medio,
            ROUND(MEDIAN(num_regiones), 1) AS mediana_regiones,
            ROUND(AVG(num_regiones), 2) AS promedio_regiones,
            SUM(numVotes) AS votos_acumulados,
            SUM(in_netflix_top10) AS titulos_top10_netflix,
            ROUND(SUM(netflix_horas_vistas) / 1000000.0, 1) AS millones_horas_netflix,
            ROUND(AVG(CASE WHEN bayesian_rating >= 7.0 THEN 1.0 ELSE 0.0 END) * 100, 1) AS pct_titulos_excelentes
        FROM filtered
        GROUP BY domestic_region
        HAVING COUNT(*) >= 25
    )
    SELECT 
        codigo_pais,
        total_titulos,
        rating_bayesiano_medio,
        ROUND(rating_bayesiano_medio - {benchmark_rating}, 2) AS rating_lift,
        promedio_regiones,
        ROUND(promedio_regiones - {benchmark_regions}, 2) AS reach_lift,
        titulos_top10_netflix,
        millones_horas_netflix,
        pct_titulos_excelentes,
        votos_acumulados
    FROM country_metrics
    ORDER BY rating_lift DESC, reach_lift DESC
    """
    hubs_df = con.execute(query).df()

    cost_map = {}
    if fin_p.exists():
        try:
            df_fin = con.execute(f"SELECT codigo_pais, median_budget_usd_m FROM '{fin_p.as_posix()}'").df()
            cost_map = dict(zip(df_fin["codigo_pais"].astype(str), df_fin["median_budget_usd_m"].astype(float)))
        except Exception:
            pass
    con.close()

    def classify_strategy(row) -> str:
        code = str(row["codigo_pais"])
        r_lift = float(row["rating_lift"])
        reach_l = float(row["reach_lift"])
        hours_m = float(row["millones_horas_netflix"])
        cost_m = cost_map.get(code, 6.5 if code in MATURE_AUDIOVISUAL_MARKETS else 3.0)

        if code in RESTRICTED_SVOD_MARKETS:
            return "Mercado Restringido (Sin SVOD Directo • Solo Licencias Selectivas)"
        if (reach_l > 0 and r_lift >= 0.05) or (hours_m >= 500.0 and r_lift >= 0.0):
            return "Tier 1 Global Hub (Invertir en Estudio Propio)"
        if r_lift >= 0.08:
            if cost_m >= 5.0 or code in MATURE_AUDIOVISUAL_MARKETS:
                return "Co-Producción Estratégica en Mercado Maduro"
            return "Joya Escondida Low-Cost (First-Look Deals & Licencias)"
        if reach_l > 0:
            return "Hub de Exportación Regional Comercial"
        return "Catálogo de Retención Doméstica"

    hubs_df["estrategia_netflix"] = hubs_df.apply(classify_strategy, axis=1)
    hubs_df["pais"] = hubs_df["codigo_pais"].apply(formatear_pais)
    cols = ["pais", "codigo_pais"] + [c for c in hubs_df.columns if c not in ["pais", "codigo_pais"]]
    hubs_df = hubs_df[cols]

    hubs_df.to_parquet(out_hubs_p, engine="pyarrow", compression="snappy", index=False)

    report_md = f"""# Matriz de Decisión Estratégica para Netflix: Hubs, Co-Producciones y Joyas Low-Cost (Etapa 4)

### Benchmark de Comparación (Periodo 2015-2024, Catálogo Desambiguado):
- **Rating Bayesiano de Referencia Global:** {benchmark_rating:.2f}
- **Alcance Promedio de Referencia (Regiones):** {benchmark_regions:.2f}
- **Control Geopolítico y de Costos:** Excluye jurisdicciones sin operación directa de Netflix (`CN`, `RU`, `IR`) de CAPEX propio y distingue mercados maduros (`JP`, `FR`, `DE`) de verdaderas *Joyas Low-Cost* (`< USD 5M`).

| País | Títulos | Rating Bayes | Rating Lift | Regiones | Reach Lift | Top 10 Netflix | Horas (M) | Recomendación Estratégica |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
"""
    for _, r in hubs_df.head(30).iterrows():
        report_md += (
            f"| **{r['pais']}** | {r['total_titulos']:,} | {r['rating_bayesiano_medio']} | {r['rating_lift']:+} | "
            f"{r['promedio_regiones']} | {r['reach_lift']:+} | {r['titulos_top10_netflix']} | {r['millones_horas_netflix']} M | *{r['estrategia_netflix']}* |\n"
        )

    (REPORTS_DIR / "hubs_decision_matrix.md").write_text(report_md, encoding="utf-8")
    print(f"  -> Matriz de decisión guardada en: {out_hubs_p.name} ({len(hubs_df)} mercados clasificados).")
    return hubs_df


def run_stage4():
    return evaluate_international_hubs()


if __name__ == "__main__":
    run_stage4()
