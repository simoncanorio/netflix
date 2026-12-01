"""
ETAPA 2: Exploración de Datos (EDA) y Limpieza Aumentada (v8.0).
Mejoras metodológicas incorporadas:
1. Priorización de región original (isOriginalTitle = 1, menor ordering) al agregar title.akas.
2. Desambiguación canónica nativa en SQL (ROW_NUMBER por numVotes DESC) al cruzar Netflix Top 10,
   evitando que títulos homónimos menores hereden horas de éxitos globales (ej. 'You').
3. Aplicación automática de verificaciones de país productor / idioma original de tmdb_titles_cache.json
   para que re-ejecutar Etapa 2 preserve siempre los países corregidos.
"""

import json
import time
from pathlib import Path
import duckdb
import pandas as pd

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (
    DATA_DIR, RAW_DATASETS, PARQUET_FILES, REPORTS_DIR,
    MIN_START_YEAR, MAX_START_YEAR, MIN_RUNTIME, MAX_RUNTIME,
    MIN_VOTES_FILTER, BAYES_VOTES_PERCENTILE
)


def aggregate_akas_no_explosion(force_recompute: bool = False) -> Path:
    """
    Agrega title.akas a nivel titleId (tconst) priorizando registros originales/tempranos
    y calculando regiones e idiomas localizados sin multiplicar filas.
    """
    raw_akas = RAW_DATASETS["akas"]
    out_akas_agg = PARQUET_FILES["akas_agg"]

    if out_akas_agg.exists() and not force_recompute and out_akas_agg.stat().st_size > 1000:
        print(f"\n[Etapa 2] Utilizando {out_akas_agg.name} ya existente ({out_akas_agg.stat().st_size / (1024**2):.1f} MB)...")
        return out_akas_agg

    print(f"\n[Etapa 2] Pre-agregando {raw_akas.name} con DuckDB priorizando región original...")
    t0 = time.time()

    con = duckdb.connect()
    query = f"""
    COPY (
        SELECT 
            titleId AS tconst,
            COUNT(DISTINCT region) FILTER (WHERE region != '\\N' AND region IS NOT NULL) AS num_regiones,
            COUNT(DISTINCT language) FILTER (WHERE language != '\\N' AND language IS NOT NULL) AS num_idiomas,
            FIRST(region ORDER BY COALESCE(isOriginalTitle, 0) DESC, ordering ASC)
                FILTER (WHERE region NOT IN ('\\N', 'XWW', 'XWG') AND region IS NOT NULL) AS primary_aka_region,
            STRING_AGG(DISTINCT region, ',') FILTER (WHERE region != '\\N' AND region IS NOT NULL) AS regiones_str
        FROM read_csv(
            '{raw_akas.as_posix()}',
            header=true,
            delim='\\t',
            nullstr='\\N',
            compression='gzip',
            columns={{
                'titleId': 'VARCHAR',
                'ordering': 'INTEGER',
                'title': 'VARCHAR',
                'region': 'VARCHAR',
                'language': 'VARCHAR',
                'types': 'VARCHAR',
                'attributes': 'VARCHAR',
                'isOriginalTitle': 'INTEGER'
            }}
        )
        WHERE titleId IS NOT NULL
        GROUP BY titleId
    ) TO '{out_akas_agg.as_posix()}' (FORMAT 'PARQUET', COMPRESSION 'SNAPPY');
    """
    con.execute(query)
    elapsed = time.time() - t0
    count_agg = con.execute(f"SELECT COUNT(*) FROM '{out_akas_agg.as_posix()}'").fetchone()[0]
    con.close()
    print(f"  -> {out_akas_agg.name} generado: {count_agg:,} títulos únicos sintetizados en {elapsed:.2f}s.")
    return out_akas_agg


def build_master_catalog_with_bayes() -> tuple[pd.DataFrame, dict]:
    """
    Realiza joins 1:1, desambigua homónimos frente a Netflix Top 10 con ventana ROW_NUMBER(),
    aplica países verificados de TMDB y calcula el Promedio Bayesiano.
    """
    basics_p = PARQUET_FILES["basics"]
    ratings_p = PARQUET_FILES["ratings"]
    akas_agg_p = PARQUET_FILES["akas_agg"]
    netflix_agg_p = PARQUET_FILES["netflix_agg"]
    out_master_p = PARQUET_FILES["master"]

    print("\n[Etapa 2] Integrando catálogo maestro desambiguado y calculando Promedio Bayesiano...")
    con = duckdb.connect()

    total_basics = con.execute(f"SELECT COUNT(*) FROM '{basics_p.as_posix()}'").fetchone()[0]
    after_time_runtime = con.execute(f"""
        SELECT COUNT(*) FROM '{basics_p.as_posix()}'
        WHERE startYear BETWEEN {MIN_START_YEAR} AND {MAX_START_YEAR}
          AND runtimeMinutes BETWEEN {MIN_RUNTIME} AND {MAX_RUNTIME}
    """).fetchone()[0]
    after_ratings_join = con.execute(f"""
        SELECT COUNT(*) FROM '{basics_p.as_posix()}' b
        INNER JOIN '{ratings_p.as_posix()}' r ON b.tconst = r.tconst
        WHERE b.startYear BETWEEN {MIN_START_YEAR} AND {MAX_START_YEAR}
          AND b.runtimeMinutes BETWEEN {MIN_RUNTIME} AND {MAX_RUNTIME}
    """).fetchone()[0]

    bayes_stats = con.execute(f"""
        SELECT 
            AVG(averageRating) AS C_mean,
            QUANTILE_CONT(numVotes, {BAYES_VOTES_PERCENTILE}) AS m_threshold
        FROM '{ratings_p.as_posix()}'
        WHERE numVotes >= {MIN_VOTES_FILTER}
    """).fetchone()

    C_mean = float(bayes_stats[0])
    m_threshold = float(bayes_stats[1])
    print(f"  -> Parámetros Bayesianos: Media Global (C) = {C_mean:.2f} | Umbral de Votos (m, p75) = {m_threshold:.0f}")

    # Verificar si akas_agg ya tiene primary_aka_region o usa regiones_str
    akas_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{akas_agg_p.as_posix()}'").fetchall()]
    dom_expr = (
        "COALESCE(a.primary_aka_region, SPLIT_PART(a.regiones_str, ',', 1), 'UNKNOWN')"
        if "primary_aka_region" in akas_cols
        else "COALESCE(SPLIT_PART(a.regiones_str, ',', 1), 'UNKNOWN')"
    )

    query_master = f"""
    WITH base_filtered AS (
        SELECT 
            b.tconst,
            b.primaryTitle,
            b.titleType,
            b.startYear,
            b.runtimeMinutes,
            b.genres,
            GREATEST(COALESCE(a.num_regiones, 1), 1) AS num_regiones,
            GREATEST(COALESCE(a.num_idiomas, 1), 1) AS num_idiomas,
            {dom_expr} AS domestic_region,
            a.regiones_str,
            r.averageRating,
            r.numVotes,
            ROUND(
                (r.numVotes::DOUBLE / (r.numVotes + {m_threshold})) * r.averageRating +
                ({m_threshold}::DOUBLE / (r.numVotes + {m_threshold})) * {C_mean}, 
                2
            ) AS bayesian_rating,
            ROW_NUMBER() OVER (
                PARTITION BY LOWER(TRIM(b.primaryTitle))
                ORDER BY r.numVotes DESC, b.startYear DESC
            ) AS title_canonical_rank
        FROM '{basics_p.as_posix()}' b
        INNER JOIN '{ratings_p.as_posix()}' r ON b.tconst = r.tconst
        LEFT JOIN '{akas_agg_p.as_posix()}' a ON b.tconst = a.tconst
        WHERE b.startYear BETWEEN {MIN_START_YEAR} AND {MAX_START_YEAR}
          AND b.runtimeMinutes BETWEEN {MIN_RUNTIME} AND {MAX_RUNTIME}
          AND r.numVotes >= {MIN_VOTES_FILTER}
    )
    SELECT 
        bf.tconst,
        bf.primaryTitle,
        bf.titleType,
        bf.startYear,
        bf.runtimeMinutes,
        bf.genres,
        bf.num_regiones,
        bf.num_idiomas,
        bf.domestic_region,
        bf.regiones_str,
        bf.averageRating,
        bf.numVotes,
        bf.bayesian_rating,
        CASE WHEN bf.title_canonical_rank = 1 THEN COALESCE(net.in_netflix_top10, 0) ELSE 0 END AS in_netflix_top10,
        CASE WHEN bf.title_canonical_rank = 1 THEN COALESCE(net.netflix_semanas_top10, 0) ELSE 0 END AS netflix_semanas_top10,
        CASE WHEN bf.title_canonical_rank = 1 THEN COALESCE(net.netflix_horas_vistas, 0) ELSE 0 END AS netflix_horas_vistas,
        CASE WHEN bf.title_canonical_rank = 1 THEN COALESCE(net.netflix_paises_alcanzados, 0) ELSE 0 END AS netflix_paises_alcanzados,
        CASE WHEN bf.title_canonical_rank = 1 THEN net.netflix_categoria ELSE NULL END AS netflix_categoria
    FROM base_filtered bf
    LEFT JOIN '{netflix_agg_p.as_posix()}' net ON LOWER(TRIM(bf.primaryTitle)) = net.clean_title
    """
    df_master = con.execute(query_master).df()

    # Preservar países de origen auditados en tmdb_titles_cache.json
    tmdb_cache_path = DATA_DIR / "tmdb_titles_cache.json"
    if tmdb_cache_path.exists():
        try:
            cache_data = json.loads(tmdb_cache_path.read_text(encoding="utf-8"))
            country_overrides = {
                tc: str(info["country"]).upper()
                for tc, info in cache_data.items()
                if isinstance(info, dict) and info.get("country") and len(str(info["country"])) == 2
            }
            if country_overrides:
                mapped = df_master["tconst"].map(country_overrides)
                df_master["domestic_region"] = mapped.fillna(df_master["domestic_region"])
                print(f"  -> Aplicados {int(mapped.notna().sum()):,} países productores verificados desde caché TMDB.")
        except Exception as e:
            print(f"  -> Aviso leyendo overrides TMDB: {e}")

    df_master.to_parquet(out_master_p, engine="pyarrow", compression="snappy", index=False)

    final_master_count = len(df_master)
    netflix_matched = int((df_master["in_netflix_top10"] == 1).sum())
    total_hours_m = round(float(df_master["netflix_horas_vistas"].sum()) / 1e6, 1)

    loss_summary = {
        "universo_basics_filtrado": int(total_basics),
        "tras_filtro_duracion_tiempo": int(after_time_runtime),
        "tras_cruce_ratings": int(after_ratings_join),
        "catalogo_master_final": int(final_master_count),
        "titulos_netflix_top10_cruzados": int(netflix_matched),
        "horas_totales_top10_millones": total_hours_m,
        "pct_cobertura_basics": round((final_master_count / max(1, total_basics)) * 100, 2),
        "bayes_C_mean": round(C_mean, 2),
        "bayes_m_threshold": round(m_threshold, 0)
    }

    (REPORTS_DIR / "waterfall_metrics.json").write_text(
        json.dumps(loss_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report_md = f"""# Reporte de Auditoría y Cascada de Población (Etapa 2)

- **1. Universo IMDb Basics Inicial (Películas/Series no adultas):** {total_basics:,} (100.0%)
- **2. Tras Filtro Temporal y Duración ({MIN_START_YEAR}-{MAX_START_YEAR}, {MIN_RUNTIME}-{MAX_RUNTIME} min):** {after_time_runtime:,}
- **3. Tras Cruce con Ratings Verificados:** {after_ratings_join:,}
- **4. Catálogo Maestro Final (`>= {MIN_VOTES_FILTER}` votos + Bayes + País TMDB):** {final_master_count:,} ({loss_summary['pct_cobertura_basics']}%)
- **5. Éxitos Canónicos Desambiguados en Netflix Top 10:** {netflix_matched:,} ({total_hours_m:,.1f}M horas)

### Parámetros del Promedio Bayesiano:
- **Media Global ($C$):** {C_mean:.2f}
- **Umbral de Votos p75 ($m$):** {m_threshold:.0f}
"""
    (REPORTS_DIR / "waterfall_population_report.md").write_text(report_md, encoding="utf-8")
    con.close()
    return df_master.head(5), loss_summary


def run_stage2():
    if not PARQUET_FILES["akas_agg"].exists() and PARQUET_FILES["master"].exists():
        print("[Etapa 2] akas_aggregated.parquet omitido (ya integrado en master.parquet).")
        return
    aggregate_akas_no_explosion()
    build_master_catalog_with_bayes()
    # Si los volcados crudos de IMDb están disponibles localmente, aplicar desambiguación lingüística/originalTitle y directores reales
    if (DATA_DIR / "title.akas.tsv.gz").exists() and (DATA_DIR / "title.crew.tsv.gz").exists():
        from src.rebuild_directors_countries_and_cf import rebuild_master_countries, rebuild_directors_in_movie_cast
        rebuild_master_countries()
        rebuild_directors_in_movie_cast()


if __name__ == "__main__":
    run_stage2()
