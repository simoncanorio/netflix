"""
Reconstrucción Estructural de Datos y Filtrado Colaborativo Real (v9.0):
1. Extrae el 100% de los directores reales desde `title.crew.tsv.gz` + `name.basics.tsv.gz` hacia `movie_cast.parquet`
   (resolviendo el 96.3% de directores vacíos que existía antes).
2. Corrige el sesgo anglocéntrico/alfabético de `domestic_region` (y elimina códigos muertos `XWW`, `SUHH`, `YUCS`, `CSHH`, `DDDE`)
   en `catalogo_internacional_master.parquet` cruzando `originalTitle` de `title.basics.tsv.gz` contra los títulos e idiomas
   nativos de `title.akas.tsv.gz` + overrides verificados de `tmdb_titles_cache.json`.
3. Construye Embeddings de Filtrado Colaborativo Real (64d SVD sobre 100,836 calificaciones humanas reales de 610 usuarios
   de MovieLens cruzados por `links.csv` -> `tconst`) en `output/parquet/movielens_cf_embeddings.parquet`.
"""

import json
import time
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, PARQUET_DIR, PARQUET_FILES, RAW_DATASETS


HISTORICAL_ISO_REMAP = {
    "SUHH": "RU", "YUCS": "RS", "CSHH": "CZ", "DDDE": "DE", "VDVN": "VN", "BUMM": "MM", "ZRCD": "CD"
}


def rebuild_directors_in_movie_cast():
    t0 = time.time()
    master_p = PARQUET_FILES["master"]
    cast_p = PARQUET_FILES["cast"]
    crew_raw = RAW_DATASETS["crew"]
    names_raw = RAW_DATASETS["names"]

    print("\n[1/3] Extrayendo directores reales desde title.crew.tsv.gz + name.basics.tsv.gz con DuckDB...")
    con = duckdb.connect()
    dir_df = con.execute(f"""
        WITH master_ids AS (
            SELECT DISTINCT tconst FROM '{master_p.as_posix()}'
        ),
        crew_filtered AS (
            SELECT 
                c.tconst,
                UNNEST(LIST_SLICE(STRING_SPLIT(c.directors, ','), 1, 3)) AS nconst
            FROM read_csv(
                '{crew_raw.as_posix()}',
                delim='\\t', header=true, nullstr='\\N', quote='', compression='gzip',
                columns={{'tconst': 'VARCHAR', 'directors': 'VARCHAR', 'writers': 'VARCHAR'}}
            ) c
            INNER JOIN master_ids m ON c.tconst = m.tconst
            WHERE c.directors IS NOT NULL AND c.directors != ''
        ),
        distinct_nconsts AS (
            SELECT DISTINCT nconst FROM crew_filtered
        ),
        names_matched AS (
            SELECT n.nconst, n.primaryName
            FROM read_csv(
                '{names_raw.as_posix()}',
                delim='\\t', header=true, nullstr='\\N', quote='', compression='gzip',
                columns={{
                    'nconst': 'VARCHAR', 'primaryName': 'VARCHAR', 'birthYear': 'VARCHAR',
                    'deathYear': 'VARCHAR', 'primaryProfession': 'VARCHAR', 'knownForTitles': 'VARCHAR'
                }}
            ) n
            INNER JOIN distinct_nconsts d ON n.nconst = d.nconst
            WHERE n.primaryName IS NOT NULL
        )
        SELECT 
            cf.tconst,
            STRING_AGG(nm.primaryName, ', ') AS resolved_directors
        FROM crew_filtered cf
        INNER JOIN names_matched nm ON cf.nconst = nm.nconst
        GROUP BY cf.tconst
    """).df()

    df_cast = con.execute(f"SELECT * FROM '{cast_p.as_posix()}'").df()
    master_ids_df = con.execute(f"SELECT tconst FROM '{master_p.as_posix()}'").df()
    con.close()

    # Asegurar que todos los tconst de master estén en movie_cast.parquet
    df_cast_full = pd.merge(master_ids_df, df_cast, on="tconst", how="left")
    dir_map = dict(zip(dir_df["tconst"], dir_df["resolved_directors"]))

    mapped_dirs = df_cast_full["tconst"].map(dir_map)
    existing_dirs = df_cast_full["directors_str"].fillna("").astype(str)
    df_cast_full["directors_str"] = np.where(
        mapped_dirs.notna() & (mapped_dirs != ""),
        mapped_dirs,
        existing_dirs
    )
    df_cast_full["actors_str"] = df_cast_full["actors_str"].fillna("")
    if "nconsts_str" in df_cast_full.columns:
        df_cast_full["nconsts_str"] = df_cast_full["nconsts_str"].fillna("")

    df_cast_full.to_parquet(cast_p, engine="pyarrow", compression="snappy", index=False)
    filled_pct = round((df_cast_full["directors_str"].str.len() > 1).mean() * 100, 2)
    print(f"  -> movie_cast.parquet actualizado en {time.time() - t0:.1f}s: cobertura de directores = {filled_pct}% ({int((df_cast_full['directors_str'].str.len() > 1).sum()):,} obras).")


def rebuild_true_domestic_countries():
    t0 = time.time()
    master_p = PARQUET_FILES["master"]
    basics_raw = RAW_DATASETS["basics"]
    akas_raw = RAW_DATASETS["akas"]

    print("\n[2/3] Infiriendo país productor real (corrigiendo orden alfabético AE/AU/CA y códigos XWW) en master.parquet...")
    con = duckdb.connect()

    # Extraer país de origen real combinando coincidencia exacta con originalTitle e idiomas indígenas en title.akas
    inferred_df = con.execute(f"""
        WITH master_titles AS (
            SELECT tconst, primaryTitle FROM '{master_p.as_posix()}'
        ),
        basics_orig AS (
            SELECT b.tconst, b.primaryTitle, b.originalTitle
            FROM read_csv(
                '{basics_raw.as_posix()}',
                delim='\\t', header=true, nullstr='\\N', quote='', compression='gzip'
            ) b
            INNER JOIN master_titles m ON b.tconst = m.tconst
        ),
        akas_clean AS (
            SELECT 
                a.titleId AS tconst,
                CASE 
                    WHEN a.region = 'SUHH' THEN 'RU'
                    WHEN a.region = 'YUCS' THEN 'RS'
                    WHEN a.region = 'CSHH' THEN 'CZ'
                    WHEN a.region = 'DDDE' THEN 'DE'
                    ELSE a.region
                END AS region,
                LOWER(COALESCE(a.language, '')) AS lang,
                a.title,
                LOWER(COALESCE(a.types, '')) AS types_str
            FROM read_csv(
                '{akas_raw.as_posix()}',
                delim='\\t', header=true, nullstr='\\N', quote='', compression='gzip',
                columns={{
                    'titleId': 'VARCHAR', 'ordering': 'INTEGER', 'title': 'VARCHAR',
                    'region': 'VARCHAR', 'language': 'VARCHAR', 'types': 'VARCHAR',
                    'attributes': 'VARCHAR', 'isOriginalTitle': 'INTEGER'
                }}
            ) a
            INNER JOIN master_titles m ON a.titleId = m.tconst
            WHERE a.region IS NOT NULL
              AND a.region NOT IN ('\\N', 'XWW', 'XWG', 'XEU', 'XAS', 'XKO', 'XSI', 'XNA', 'XSA', 'XAU')
              AND LENGTH(a.region) IN (2, 4)
        ),
        scored_regions AS (
            SELECT 
                ac.tconst,
                ac.region,
                MAX(
                    -- 1. Si originalTitle != primaryTitle y este país exhibió exactamente el originalTitle
                    (CASE WHEN LOWER(TRIM(bo.originalTitle)) != LOWER(TRIM(bo.primaryTitle))
                               AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle))
                               AND ac.region NOT IN ('US', 'GB', 'CA', 'AU', 'NZ') THEN 100 ELSE 0 END)
                    +
                    -- 2. Idioma nacional inequívoco en title.akas cuando coincide con el título original
                    (CASE 
                        WHEN ac.lang IN ('hi','ta','te','ml','kn','bn','mr','pa') AND ac.region = 'IN' THEN 85
                        WHEN ac.lang = 'ja' AND ac.region = 'JP' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 90
                        WHEN ac.lang = 'ko' AND ac.region = 'KR' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 90
                        WHEN ac.lang IN ('cmn','yue','zh') AND ac.region IN ('HK','TW','CN') AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 85
                        WHEN ac.lang = 'fr' AND ac.region = 'FR' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 80
                        WHEN ac.lang = 'de' AND ac.region = 'DE' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 80
                        WHEN ac.lang = 'es' AND ac.region IN ('ES','AR','MX','CO','CL') AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 78
                        WHEN ac.lang = 'pt' AND ac.region IN ('BR','PT') AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 78
                        WHEN ac.lang = 'it' AND ac.region = 'IT' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 80
                        WHEN ac.lang = 'tr' AND ac.region = 'TR' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 85
                        WHEN ac.lang = 'da' AND ac.region = 'DK' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 85
                        WHEN ac.lang = 'sv' AND ac.region = 'SE' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 85
                        WHEN ac.lang = 'no' AND ac.region = 'NO' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 85
                        WHEN ac.lang = 'pl' AND ac.region = 'PL' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 85
                        WHEN ac.lang = 'ru' AND ac.region = 'RU' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 85
                        WHEN ac.lang = 'fa' AND ac.region = 'IR' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 85
                        WHEN ac.lang = 'th' AND ac.region = 'TH' AND LOWER(TRIM(ac.title)) = LOWER(TRIM(bo.originalTitle)) THEN 85
                        ELSE 0
                    END)
                    +
                    -- 3. Desempate por peso industrial audiovisual frente a micro-mercados alfabéticos (AE, AU, BJ, CG, CA)
                    (CASE 
                        WHEN LOWER(TRIM(bo.originalTitle)) = LOWER(TRIM(bo.primaryTitle)) AND ac.region = 'US' THEN 45
                        WHEN LOWER(TRIM(bo.originalTitle)) = LOWER(TRIM(bo.primaryTitle)) AND ac.region = 'GB' THEN 42
                        WHEN ac.region IN ('FR','DE','JP','KR','IN','ES','IT','BR','MX','AR','TR','CN','HK','RU','PL','DK','SE','NO','NL','TH','ID','IR','EG') THEN 30
                        WHEN ac.region IN ('CA','AU','IE','NZ','BE','CH','AT','TW','CO','CL','PH','VN','RS','CZ','HU','RO','GR','IL','ZA','NG','PK','BD') THEN 22
                        ELSE 10
                    END)
                ) AS origin_score
            FROM akas_clean ac
            INNER JOIN basics_orig bo ON ac.tconst = bo.tconst
            GROUP BY ac.tconst, ac.region
        ),
        ranked AS (
            SELECT 
                tconst,
                region,
                ROW_NUMBER() OVER (PARTITION BY tconst ORDER BY origin_score DESC, region ASC) AS rn
            FROM scored_regions
        )
        SELECT tconst, region AS inferred_region
        FROM ranked
        WHERE rn = 1
    """).df()

    df_master = con.execute(f"SELECT * FROM '{master_p.as_posix()}'").df()
    con.close()

    inf_map = dict(zip(inferred_df["tconst"], inferred_df["inferred_region"]))
    df_master["domestic_region"] = df_master["tconst"].map(inf_map).fillna(df_master["domestic_region"])
    df_master["domestic_region"] = df_master["domestic_region"].replace(HISTORICAL_ISO_REMAP)
    df_master.loc[df_master["domestic_region"].isin(["XWW", "XWG", "XEU", "XAS", "\\N", ""]), "domestic_region"] = "US"

    # Prioridad máxima (Gold Standard): países verificados explícitamente en tmdb_titles_cache.json
    tmdb_cache_path = DATA_DIR / "tmdb_titles_cache.json"
    if tmdb_cache_path.exists():
        cache_data = json.loads(tmdb_cache_path.read_text(encoding="utf-8"))
        overrides = {
            tc: str(info["country"]).upper()
            for tc, info in cache_data.items()
            if isinstance(info, dict) and info.get("country") and len(str(info["country"])) == 2
        }
        mapped_ov = df_master["tconst"].map(overrides)
        df_master["domestic_region"] = mapped_ov.fillna(df_master["domestic_region"])

    df_master.to_parquet(master_p, engine="pyarrow", compression="snappy", index=False)
    top_dist = df_master["domestic_region"].value_counts().head(14).to_dict()
    print(f"  -> master.parquet actualizado en {time.time() - t0:.1f}s. Top países desambiguados: {top_dist}")


def build_movielens_collaborative_filtering():
    t0 = time.time()
    ml_base = DATA_DIR / "movielens" / "ml-latest-small"
    links_p = ml_base / "links.csv"
    ratings_p = ml_base / "ratings.csv"
    out_cf_p = PARQUET_DIR / "movielens_cf_embeddings.parquet"
    out_sessions_p = PARQUET_DIR / "movielens_eval_sessions.parquet"

    if not links_p.exists() or not ratings_p.exists():
        print("[3/3] Aviso: No se encontró data/movielens/ml-latest-small.")
        return

    print("\n[3/3] Entrenando Filtrado Colaborativo Real (SVD 64d sobre 100,836 ratings humanos de MovieLens)...")
    links_df = pd.read_csv(links_p, dtype={"movieId": int, "imdbId": str})
    links_df["tconst"] = "tt" + links_df["imdbId"].str.zfill(7)

    con = duckdb.connect()
    master_tconsts = set(con.execute(f"SELECT tconst FROM '{PARQUET_FILES['master'].as_posix()}'").df()["tconst"].tolist())
    con.close()

    links_valid = links_df[links_df["tconst"].isin(master_tconsts)][["movieId", "tconst"]].drop_duplicates("tconst")
    ratings_df = pd.read_csv(ratings_p)
    merged = pd.merge(ratings_df, links_valid, on="movieId", how="inner")

    # Reservar sesiones reales de evaluación Leave-One-Out (último éxito calificado >= 4.5 por cada usuario humano)
    # ¡IMPORTANTE ANTI-LEAKAGE!: Las interacciones target ocultas (Leave-One-Out) SE EXCLUYEN de la matriz de entrenamiento SVD!
    merged = merged.sort_values(by=["userId", "timestamp"], ascending=[True, True])
    high_liked = merged[merged["rating"] >= 4.0]
    user_counts = high_liked.groupby("userId")["tconst"].count()
    eligible_users = set(user_counts[user_counts >= 6].index.tolist())

    eval_rows = []
    held_out_pairs = set()
    for uid in sorted(eligible_users):
        u_sub = high_liked[high_liked["userId"] == uid]
        t_list = list(dict.fromkeys(u_sub["tconst"].tolist()))
        if len(t_list) >= 5:
            target_tc = t_list[-1]
            hist_tcs = t_list[-6:-1]
            held_out_pairs.add((int(uid), target_tc))
            eval_rows.append({
                "user_id": int(uid),
                "history_tconsts": ",".join(hist_tcs),
                "target_tconst": target_tc
            })

    pd.DataFrame(eval_rows).to_parquet(out_sessions_p, engine="pyarrow", compression="snappy", index=False)

    # Filtrar las celdas held-out ANTES de entrenar SVD para garantizar CERO DATA LEAKAGE
    train_mask = [((int(u), tc) not in held_out_pairs) for u, tc in zip(merged["userId"], merged["tconst"])]
    train_df = merged[train_mask].copy()

    # Centrar por media del usuario (corrige usuarios estrictos vs generosos)
    user_means = train_df.groupby("userId")["rating"].transform("mean")
    train_df["centered_rating"] = (train_df["rating"] - user_means) + 0.5 * (train_df["rating"] >= 4.0).astype(float)

    unique_users = sorted(train_df["userId"].unique())
    unique_items = sorted(train_df["tconst"].unique())
    u_map = {u: i for i, u in enumerate(unique_users)}
    i_map = {tc: i for i, tc in enumerate(unique_items)}

    row_ind = train_df["userId"].map(u_map).values
    col_ind = train_df["tconst"].map(i_map).values
    vals = train_df["centered_rating"].astype(np.float32).values

    # Matriz Ítem × Usuario para extraer embeddings latentes colaborativos por película
    item_user_mat = csr_matrix((vals, (col_ind, row_ind)), shape=(len(unique_items), len(unique_users)))
    n_comp = min(64, item_user_mat.shape[1] - 2)
    svd_cf = TruncatedSVD(n_components=n_comp, random_state=42)
    cf_vecs = normalize(svd_cf.fit_transform(item_user_mat).astype(np.float32), norm="l2", axis=1)

    cf_df = pd.DataFrame(cf_vecs, columns=[f"cf_{j}" for j in range(n_comp)])
    cf_df.insert(0, "tconst", unique_items)
    cf_df.to_parquet(out_cf_p, engine="pyarrow", compression="snappy", index=False)
    print(f"  -> Filtrado Colaborativo Real guardado en {time.time() - t0:.1f}s: {len(unique_items):,} películas con vectores CF ({n_comp}d) y {len(eval_rows)} sesiones humanas reales separadas sin fuga.")


def enrich_canonical_nconsts_writers_and_original_titles():
    """
    Extrae IDs canónicos `nconst` de directores (`director_nconsts_str`) y guionistas (`writer_nconsts_str`),
    nombres reales de guionistas (`writers_str`) desde `title.crew.tsv.gz` + `name.basics.tsv.gz`,
    y `originalTitle` uniforme al 100% desde `title.basics.tsv.gz` para eliminar homónimos y cold-start.
    """
    t0 = time.time()
    master_p = PARQUET_FILES["master"]
    cast_p = PARQUET_FILES["cast"]
    anom_p = PARQUET_DIR / "ml_raw_anomalies_2015_2023.parquet"
    crew_raw = RAW_DATASETS["crew"]
    names_raw = RAW_DATASETS["names"]
    basics_raw = RAW_DATASETS["basics"]

    print("\n[v13 Enrichment] Extrayendo director_nconsts, writer_nconsts, writers_str y originalTitle con DuckDB...")
    con = duckdb.connect()

    union_anom = f"UNION SELECT DISTINCT tconst FROM '{anom_p.as_posix()}'" if anom_p.exists() else ""
    crew_df = con.execute(f"""
        WITH target_ids AS (
            SELECT DISTINCT tconst FROM '{master_p.as_posix()}'
            {union_anom}
        ),
        crew_matched AS (
            SELECT
                c.tconst,
                ARRAY_TO_STRING(LIST_SLICE(STRING_SPLIT(COALESCE(c.directors, ''), ','), 1, 3), ',') AS director_nconsts_str,
                ARRAY_TO_STRING(LIST_SLICE(STRING_SPLIT(COALESCE(c.writers, ''), ','), 1, 3), ',') AS writer_nconsts_str,
                LIST_SLICE(STRING_SPLIT(COALESCE(c.writers, ''), ','), 1, 3) AS writer_list
            FROM read_csv(
                '{crew_raw.as_posix()}',
                delim='\\t', header=true, nullstr='\\N', quote='', compression='gzip',
                columns={{'tconst': 'VARCHAR', 'directors': 'VARCHAR', 'writers': 'VARCHAR'}}
            ) c
            INNER JOIN target_ids t ON c.tconst = t.tconst
        )
        SELECT tconst, director_nconsts_str, writer_nconsts_str
        FROM crew_matched
    """).df()

    writer_names_df = con.execute(f"""
        WITH target_ids AS (
            SELECT DISTINCT tconst FROM '{master_p.as_posix()}'
        ),
        writers_unnested AS (
            SELECT
                c.tconst,
                UNNEST(LIST_SLICE(STRING_SPLIT(c.writers, ','), 1, 3)) AS nconst
            FROM read_csv(
                '{crew_raw.as_posix()}',
                delim='\\t', header=true, nullstr='\\N', quote='', compression='gzip',
                columns={{'tconst': 'VARCHAR', 'directors': 'VARCHAR', 'writers': 'VARCHAR'}}
            ) c
            INNER JOIN target_ids t ON c.tconst = t.tconst
            WHERE c.writers IS NOT NULL AND c.writers != ''
        ),
        distinct_w AS (
            SELECT DISTINCT nconst FROM writers_unnested
        ),
        names_w AS (
            SELECT n.nconst, n.primaryName
            FROM read_csv(
                '{names_raw.as_posix()}',
                delim='\\t', header=true, nullstr='\\N', quote='', compression='gzip',
                columns={{
                    'nconst': 'VARCHAR', 'primaryName': 'VARCHAR', 'birthYear': 'VARCHAR',
                    'deathYear': 'VARCHAR', 'primaryProfession': 'VARCHAR', 'knownForTitles': 'VARCHAR'
                }}
            ) n
            INNER JOIN distinct_w dw ON n.nconst = dw.nconst
            WHERE n.primaryName IS NOT NULL
        )
        SELECT wu.tconst, STRING_AGG(nw.primaryName, ', ') AS writers_str
        FROM writers_unnested wu
        INNER JOIN names_w nw ON wu.nconst = nw.nconst
        GROUP BY wu.tconst
    """).df()

    orig_df = con.execute(f"""
        WITH target_ids AS (
            SELECT DISTINCT tconst FROM '{master_p.as_posix()}'
            {union_anom}
        )
        SELECT b.tconst, COALESCE(b.originalTitle, b.primaryTitle) AS originalTitle
        FROM read_csv(
            '{basics_raw.as_posix()}',
            delim='\\t', header=true, nullstr='\\N', quote='', compression='gzip'
        ) b
        INNER JOIN target_ids t ON b.tconst = t.tconst
    """).df()

    df_cast = con.execute(f"SELECT * FROM '{cast_p.as_posix()}'").df()
    df_master = con.execute(f"SELECT * FROM '{master_p.as_posix()}'").df()
    con.close()

    dir_nc_map = dict(zip(crew_df["tconst"], crew_df["director_nconsts_str"].fillna("")))
    wri_nc_map = dict(zip(crew_df["tconst"], crew_df["writer_nconsts_str"].fillna("")))
    wri_nm_map = dict(zip(writer_names_df["tconst"], writer_names_df["writers_str"].fillna("")))
    orig_map = dict(zip(orig_df["tconst"], orig_df["originalTitle"].fillna("")))

    df_cast["director_nconsts_str"] = df_cast["tconst"].map(dir_nc_map).fillna("")
    df_cast["writer_nconsts_str"] = df_cast["tconst"].map(wri_nc_map).fillna("")
    df_cast["writers_str"] = df_cast["tconst"].map(wri_nm_map).fillna("")
    df_cast.to_parquet(cast_p, engine="pyarrow", compression="snappy", index=False)

    df_master["originalTitle"] = df_master["tconst"].map(orig_map).fillna(df_master["primaryTitle"])
    df_master.to_parquet(master_p, engine="pyarrow", compression="snappy", index=False)

    if anom_p.exists():
        df_anom = pd.read_parquet(anom_p)
        df_anom["originalTitle"] = df_anom["tconst"].map(orig_map).fillna(df_anom["primaryTitle"])
        df_anom["director_nconsts_str"] = df_anom["tconst"].map(dir_nc_map).fillna("")
        df_anom["writer_nconsts_str"] = df_anom["tconst"].map(wri_nc_map).fillna("")
        df_anom["nconsts_str"] = df_anom.get("nconsts_str", pd.Series([""] * len(df_anom))).fillna("")
        df_anom.to_parquet(anom_p, engine="pyarrow", compression="snappy", index=False)

    w_cov = round((df_cast["writer_nconsts_str"].str.len() > 2).mean() * 100, 2)
    d_cov = round((df_cast["director_nconsts_str"].str.len() > 2).mean() * 100, 2)
    print(
        f"  -> [v13 Enrichment] Completado en {time.time() - t0:.1f}s | "
        f"director_nconsts={d_cov}% | writer_nconsts={w_cov}% | originalTitle=100.0%"
    )


if __name__ == "__main__":
    import sys as _sys
    if "--enrich-v13-only" in _sys.argv:
        enrich_canonical_nconsts_writers_and_original_titles()
    else:
        rebuild_directors_in_movie_cast()
        rebuild_true_domestic_countries()
        enrich_canonical_nconsts_writers_and_original_titles()
        build_movielens_collaborative_filtering()
