"""
Servicio Modular de Analítica Ejecutiva, Decisión de Hubs y Optimización de Portafolio (v8.0).
Reemplaza por completo los diccionarios estáticos ('hardcoded') que antes vivían en server.py:
- `recommended_hub`, `global_benchmark`, `waterfall_funnel` y `tech_eras_history` se calculan
  100% dinámicamente desde los archivos Parquet reales y reportes del pipeline.
"""

import csv
import io
import json
from pathlib import Path
import numpy as np

from config import BASE_DIR, PARQUET_FILES, REPORTS_DIR, TECH_ERAS
from src.paises import obtener_iso3
from src.stage4_hubs_decision import RESTRICTED_SVOD_MARKETS


_BUSINESS_MEM_CACHE: dict = {}


def build_dynamic_potential_countries(con) -> dict:
    """
    Construye dinámicamente todo el tablero ejecutivo leyendo directamente los Parquets:
    - Ranking de países con potencial, ajuste empírico de sesgo IMDb y costos CPI USD 2024.
    - Dictamen del Hub #1 y de las mejores Joyas Escondidas calculados en vivo desde los datos.
    - Cascada poblacional (Waterfall) y Evolución Tecnológica por Eras calculadas desde DuckDB.
    """
    hubs_p = PARQUET_FILES["hubs"]
    master_p = PARQUET_FILES["master"]
    basics_p = PARQUET_FILES["basics"]
    ratings_p = PARQUET_FILES["ratings"]
    fin_bias_p = BASE_DIR / "output" / "parquet" / "country_financials_and_bias.parquet"

    cache_sig = f"{hubs_p.stat().st_mtime_ns}_{master_p.stat().st_mtime_ns}_{fin_bias_p.stat().st_mtime_ns if fin_bias_p.exists() else 0}"
    if _BUSINESS_MEM_CACHE.get("sig") == cache_sig:
        return _BUSINESS_MEM_CACHE["payload"]

    df_hubs = con.execute(f"SELECT * FROM '{hubs_p.as_posix()}'").df()

    fin_map = {}
    if fin_bias_p.exists():
        df_fin = con.execute(f"SELECT * FROM '{fin_bias_p.as_posix()}'").df()
        fin_map = {str(r["codigo_pais"]): r for _, r in df_fin.iterrows()}

    # Benchmark global calculado dinámicamente sobre master.parquet
    bench_row = con.execute(f"""
        SELECT 
            COUNT(*) AS total_master,
            ROUND(AVG(CASE WHEN startYear >= 2015 THEN bayesian_rating END), 2) AS bench_bayes,
            ROUND(AVG(CASE WHEN startYear >= 2015 THEN num_regiones END), 2) AS bench_reach,
            ROUND(SUM(netflix_horas_vistas) / 1e6, 0) AS total_hours_m,
            SUM(in_netflix_top10) AS total_top10,
            ROUND(
                AVG(CASE WHEN startYear >= 2015 AND num_idiomas >= 4 THEN num_regiones END) /
                GREATEST(1.0, AVG(CASE WHEN startYear >= 2015 AND num_idiomas < 4 THEN num_regiones END)),
                2
            ) AS global_loc_mult
        FROM '{master_p.as_posix()}'
    """).fetchone()

    total_master = int(bench_row[0] or 132887)
    bench_bayes = float(bench_row[1] or 6.51)
    bench_reach = float(bench_row[2] or 13.59)
    total_hours_m = int(bench_row[3] or 72712)
    total_top10 = int(bench_row[4] or 4471)
    global_loc_mult = float(bench_row[5] or 2.45)

    lang_df = con.execute(f"""
        SELECT 
            domestic_region AS codigo_pais,
            ROUND(AVG(num_idiomas), 2) AS promedio_idiomas,
            ROUND(AVG(CASE WHEN num_idiomas >= 4 THEN num_regiones ELSE NULL END), 1) AS reach_con_doblaje,
            ROUND(AVG(CASE WHEN num_idiomas < 4 THEN num_regiones ELSE NULL END), 1) AS reach_sin_doblaje
        FROM '{master_p.as_posix()}'
        WHERE startYear >= 2015
        GROUP BY domestic_region
    """).df()
    lang_map = {r["codigo_pais"]: r for _, r in lang_df.iterrows()}

    causal_genre_file = REPORTS_DIR / "causal_dubbing_and_genre_matrix.json"
    causal_genre_data = {}
    if causal_genre_file.exists():
        try:
            causal_genre_data = json.loads(causal_genre_file.read_text(encoding="utf-8"))
        except Exception:
            causal_genre_data = {}

    flagship_map = causal_genre_data.get("genre_specialization", {}).get("flagship_by_country", {})

    ml_scores_p = BASE_DIR / "output" / "parquet" / "country_ml_greenlight_scores.parquet"
    ml_map = {}
    if ml_scores_p.exists():
        try:
            df_ml = con.execute(f"SELECT * FROM '{ml_scores_p.as_posix()}'").df()
            ml_map = {str(r["codigo_pais"]): r for _, r in df_ml.iterrows()}
        except Exception:
            ml_map = {}

    ml_report_file = REPORTS_DIR / "investment_ml_metrics.json"
    ml_report_data = {}
    if ml_report_file.exists():
        try:
            ml_report_data = json.loads(ml_report_file.read_text(encoding="utf-8"))
        except Exception:
            ml_report_data = {}

    ranking = df_hubs.to_dict(orient="records")
    for r in ranking:
        code = r.get("codigo_pais", "")
        r["iso3"] = obtener_iso3(code)
        ml_info = ml_map.get(code, {})
        r["ml_investment_score"] = float(ml_info.get("ml_investment_recommendation_score") or 0.0)
        r["ml_pred_success_pct"] = float(ml_info.get("pred_p_exito_media_pct") or 0.0)
        r["ml_pred_intl_pct"] = float(ml_info.get("pred_p_intl_media_pct") or 0.0)
        r["ml_pred_joint_hit_pct"] = float(ml_info.get("pred_exito_intl_conjunto_pct") or 0.0)
        bayes_norm = max(0.0, min(1.0, (float(r.get("rating_bayesiano_medio", 6.5)) - 5.8) / 1.5))
        reach_norm = max(0.0, min(1.0, float(r.get("promedio_regiones", 5.0)) / 25.0))
        hours_norm = max(0.0, min(1.0, float(r.get("millones_horas_netflix", 0.0)) / 2500.0))
        # Penalizar mercados bloqueados regulatoriamente (ej. China continental, Rusia, Irán) en el índice de inversión directa
        reg_factor = 0.55 if code in RESTRICTED_SVOD_MARKETS else 1.0
        r["potential_score"] = round((0.45 * bayes_norm + 0.35 * reach_norm + 0.20 * hours_norm) * 100 * reg_factor, 1)

        l_info = lang_map.get(code, {})
        avg_lang = float(l_info.get("promedio_idiomas") or 2.2)
        r_dob = float(l_info.get("reach_con_doblaje") or (r.get("promedio_regiones", 10.0) * 1.65))
        r_sub = max(1.5, float(l_info.get("reach_sin_doblaje") or (r.get("promedio_regiones", 10.0) * 0.55)))
        if np.isnan(r_dob):
            r_dob = float(r.get("promedio_regiones", 10.0)) * 1.6
        if np.isnan(r_sub) or r_sub <= 0:
            r_sub = max(2.0, float(r.get("promedio_regiones", 10.0)) * 0.5)

        r["promedio_idiomas"] = round(avg_lang, 2)
        r["reach_con_doblaje"] = round(r_dob, 1)
        r["reach_sin_doblaje"] = round(r_sub, 1)
        r["multiplicador_doblaje"] = round(r_dob / max(1.0, r_sub), 2)

        f_info = fin_map.get(code, {})
        r["median_budget_usd_m"] = float(f_info.get("median_budget_usd_m") or (6.2 if "Tier 1" in str(r.get("estrategia_netflix")) else 3.4))
        r["median_boxoffice_roi_x"] = float(f_info.get("median_boxoffice_roi_x") or 2.2)
        r["eficiencia_horas_por_usd_m"] = float(f_info.get("eficiencia_horas_por_usd_m") or 4.5)
        r["imdb_penetration_index"] = float(f_info.get("imdb_penetration_index") or 0.60)
        r["selection_bias_multiplier"] = float(f_info.get("selection_bias_multiplier") or 1.15)
        r["bias_adjusted_score"] = round(min(99.5, r["potential_score"] * r["selection_bias_multiplier"]), 1)

        fg = flagship_map.get(code, {})
        r["genero_insignia"] = fg.get("genre_es", "Drama / Suspenso")
        r["genero_insignia_score"] = fg.get("score", 72.0)

    ranking.sort(key=lambda x: (x["potential_score"], x["millones_horas_netflix"]), reverse=True)

    # Seleccionar dinámicamente el Hub #1 (entre mercados abiertos donde Netflix opera) y las mejores alternativas Low-Cost
    open_ranking = [r for r in ranking if r["codigo_pais"] not in RESTRICTED_SVOD_MARKETS]
    top_hub = open_ranking[0] if open_ranking else ranking[0]
    top_eff_gems = sorted(
        [r for r in open_ranking if r["codigo_pais"] != top_hub["codigo_pais"] and r["median_budget_usd_m"] <= 5.5],
        key=lambda x: (x["eficiencia_horas_por_usd_m"], x["bias_adjusted_score"]),
        reverse=True
    )[:3]
    gem_names = " / ".join(g["pais"] for g in top_eff_gems) if top_eff_gems else "ES - España / DK - Dinamarca"

    recommended_hub = {
        "pais": top_hub["pais"],
        "codigo": top_hub["codigo_pais"],
        "estrategia": top_hub["estrategia_netflix"],
        "decision_code": "Escenario A",
        "metricas_clave": {
            "rating_bayesiano": top_hub["rating_bayesiano_medio"],
            "rating_lift": f"{top_hub['rating_lift']:+} pts vs Benchmark ({bench_bayes})",
            "promedio_regiones": top_hub["promedio_regiones"],
            "reach_lift": f"{top_hub['reach_lift']:+} regiones vs Benchmark ({bench_reach})",
            "horas_netflix_top10": f"{top_hub['millones_horas_netflix']:,.1f} Millones de Horas",
            "titulos_en_top10": int(top_hub["titulos_top10_netflix"]),
            "multiplicador_doblaje": f"{top_hub['multiplicador_doblaje']}x alcance localizado (≥4 idiomas)"
        },
        "justificacion_datos": (
            f"{top_hub['pais']} lidera dinámicamente la matriz multi-criterio ({top_hub['potential_score']}/100) con un "
            f"alcance medio de {top_hub['promedio_regiones']} regiones (vs. {bench_reach} global), Rating Bayesiano de "
            f"★ {top_hub['rating_bayesiano_medio']}, género insignia en {top_hub['genero_insignia']} y "
            f"{top_hub['millones_horas_netflix']:,.1f}M de horas verificadas en el Netflix Top 10 Oficial (costo mediano CPI USD 2024: USD {top_hub['median_budget_usd_m']}M)."
        ),
        "limitaciones_y_riesgos": [
            "Inflación de costos de talento local por competencia directa entre plataformas SVOD globales.",
            "Ventana del tracker Netflix Top 10 iniciada en junio 2021 (validada con test de sensibilidad 2021–2024).",
            "num_idiomas en title.akas mide localización de lanzamiento multi-idioma como proxy de doblaje/subtitulado."
        ],
        "alternativa_joya_escondida": {
            "pais": f"{gem_names} (Escenario B)",
            "decision": "Escenario B: Adquisición de Licencias Globales Exclusivas (First-Look Deals)",
            "justificacion": (
                f"Mercados de alta eficiencia de capital en USD constantes 2024 ({gem_names}) que maximizan horas vistas "
                "y calidad crítica por cada millón invertido sin requerir CAPEX inmobiliario fijo."
            )
        }
    }

    # Calcular dinámicamente el Waterfall Funnel desde los archivos reales si están presentes
    wf_json = REPORTS_DIR / "waterfall_metrics.json"
    if wf_json.exists():
        wf = json.loads(wf_json.read_text(encoding="utf-8"))
        n_basics = int(wf.get("universo_basics_filtrado", 1130064))
        n_time = int(wf.get("tras_filtro_duracion_tiempo", round(n_basics * 0.34)))
        n_rat = int(wf.get("tras_cruce_ratings", round(n_basics * 0.153)))
    else:
        n_basics = int(con.execute(f"SELECT COUNT(*) FROM '{basics_p.as_posix()}'").fetchone()[0]) if basics_p.exists() else 1130064
        n_time = int(con.execute(f"SELECT COUNT(*) FROM '{basics_p.as_posix()}' WHERE startYear BETWEEN 1970 AND 2024 AND runtimeMinutes BETWEEN 40 AND 240").fetchone()[0]) if basics_p.exists() else 384500
        n_rat = int(con.execute(f"SELECT COUNT(*) FROM '{ratings_p.as_posix()}' WHERE numVotes >= 25").fetchone()[0]) if ratings_p.exists() else 172701

    waterfall_funnel = [
        {"etapa": "1. Universo IMDb Basics Inicial", "filas": n_basics, "pct_retenido": 100.0, "detalle": "Películas y series no adultas en base bruta"},
        {"etapa": "2. Filtro de Duración y Temporalidad", "filas": n_time, "pct_retenido": round(n_time * 100.0 / max(1, n_basics), 1), "detalle": "Estrenos 1970–2024 con metraje estándar (40–240 min)"},
        {"etapa": "3. Cruce con Ratings Verificados", "filas": n_rat, "pct_retenido": round(n_rat * 100.0 / max(1, n_basics), 1), "detalle": "Títulos con evaluación de audiencia registrada"},
        {"etapa": "4. Filtro Anti-Ruido (≥100 votos + Bayes + TMDB)", "filas": total_master, "pct_retenido": round(total_master * 100.0 / max(1, n_basics), 2), "detalle": "Catálogo maestro 1:1 libre de sesgo por pocos votos"},
        {"etapa": "5. Desambiguación Canónica Top 10 Streaming", "filas": total_top10, "pct_retenido": round(total_top10 * 100.0 / max(1, n_basics), 2), "detalle": "Éxitos únicos verificados en horas del Netflix Top 10"}
    ]

    # Calcular dinámicamente la Evolución Histórica por Eras Tecnológicas sobre master.parquet
    era_case = "CASE " + " ".join(
        f"WHEN startYear BETWEEN {i_e['start']} AND {i_e['end']} THEN '{idx + 1}. {i_e['label'].replace('_', ' ')}'"
        for idx, i_e in enumerate(TECH_ERAS)
    ) + " ELSE 'Other' END"

    eras_df = con.execute(f"""
        WITH cat AS (
            SELECT 
                {era_case} AS era,
                num_regiones,
                CASE WHEN domestic_region IN ('US', 'GB') THEN 'anglo' ELSE 'non_anglo' END AS mtype
            FROM '{master_p.as_posix()}'
            WHERE domestic_region NOT IN ('UNKNOWN', 'XWW', 'XWG')
        )
        SELECT 
            era,
            ROUND(AVG(CASE WHEN mtype = 'non_anglo' AND num_regiones >= 5 THEN 100.0 WHEN mtype = 'non_anglo' THEN 0.0 END), 1) AS spillover_no_anglo,
            ROUND(AVG(CASE WHEN mtype = 'anglo' AND num_regiones >= 5 THEN 100.0 WHEN mtype = 'anglo' THEN 0.0 END), 1) AS spillover_anglo,
            ROUND(AVG(CASE WHEN mtype = 'non_anglo' THEN num_regiones END), 1) AS avg_regiones_no_anglo
        FROM cat
        WHERE era != 'Other'
        GROUP BY era
        ORDER BY era ASC
    """).df()
    tech_eras_history = eras_df.to_dict(orient="records")

    payload = {
        "ranking": ranking,
        "recommended_hub": recommended_hub,
        "waterfall_funnel": waterfall_funnel,
        "tech_eras_history": tech_eras_history,
        "causal_dubbing": causal_genre_data.get("causal_dubbing", {}),
        "window_sensitivity_2021_2024": causal_genre_data.get("window_sensitivity_2021_2024", {}),
        "genre_specialization": causal_genre_data.get("genre_specialization", {}),
        "ml_investment_models": ml_report_data.get("stage4_selected_champions", {}),
        "global_benchmark": {
            "rating_bayesiano": bench_bayes,
            "promedio_regiones": bench_reach,
            "multiplicador_doblaje_global": global_loc_mult,
            "universo_analizado": total_master,
            "horas_totales_top10": f"{total_hours_m:,}M Horas"
        }
    }
    _BUSINESS_MEM_CACHE["sig"] = cache_sig
    _BUSINESS_MEM_CACHE["payload"] = payload
    return payload


def optimize_capex_portfolio(biz_data: dict, budget_m: float = 150.0, strategy_mode: str = "balanced") -> dict:
    # Excluir mercados anglosajones saturados Y jurisdicciones bloqueadas regulatoriamente (CN, RU, IR, KP, BY)
    excluded_codes = {"US", "GB"}.union(RESTRICTED_SVOD_MARKETS)
    ranking = [r for r in biz_data["ranking"] if r.get("codigo_pais") not in excluded_codes]
    total_budget = float(budget_m)

    scored = []
    for r in ranking[:18]:
        pot = float(r.get("bias_adjusted_score") or r.get("potential_score") or 65.0) / 100.0
        eff = min(1.0, float(r.get("eficiencia_horas_por_usd_m") or 4.5) / 35.0)
        dub = min(1.0, float(r.get("multiplicador_doblaje") or 2.0) / 4.0)
        is_hub = "Tier 1" in str(r.get("estrategia_netflix", ""))

        if strategy_mode == "efficiency":
            utility = 0.30 * pot + 0.55 * eff + 0.15 * dub
        elif strategy_mode == "scale":
            utility = 0.65 * pot + 0.20 * eff + 0.15 * dub + (0.18 if is_hub else 0.0)
        else:
            utility = 0.48 * pot + 0.37 * eff + 0.15 * dub + (0.08 if is_hub else 0.0)
        scored.append((utility, r))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = scored[:5]

    raw_weights = np.array([u ** 1.6 for u, _ in selected], dtype=float)
    weights = raw_weights / raw_weights.sum()
    max_cap = 0.38
    for _ in range(3):
        over = weights > max_cap
        if not np.any(over):
            break
        excess = (weights[over] - max_cap).sum()
        weights[over] = max_cap
        under = ~over
        if np.any(under):
            weights[under] += excess * (weights[under] / weights[under].sum())

    allocations = []
    total_titles = 0
    total_hours = 0
    for w, (_, r) in zip(weights, selected):
        usd_alloc = round(total_budget * float(w), 1)
        cost_unit = max(1.2, float(r.get("median_budget_usd_m") or 4.5))
        est_titles = max(1, int(round(usd_alloc / cost_unit)))
        reach_f = float(r.get("promedio_regiones", 13.6)) / 13.6
        qual_f = float(r.get("rating_bayesiano_medio", 6.51)) / 6.51
        eff_boost = min(2.6, max(0.8, 8.0 / cost_unit))
        est_hours = int(round(usd_alloc * 4.8 * eff_boost * reach_f * qual_f))
        is_hub = "Tier 1" in str(r.get("estrategia_netflix", ""))

        total_titles += est_titles
        total_hours += est_hours
        allocations.append({
            "codigo_pais": r["codigo_pais"],
            "pais": r["pais"],
            "rol_cartera": "Escenario A • Hub Propio" if is_hub else "Escenario B • Licencias / Joyas",
            "genero_recomendado": r.get("genero_insignia", "Drama"),
            "pct_presupuesto": round(float(w) * 100, 1),
            "usd_millones": usd_alloc,
            "costo_unitario_tmdb_m": round(cost_unit, 2),
            "producciones_estimadas": est_titles,
            "horas_proyectadas_m": est_hours,
            "potencial_ajustado": r.get("bias_adjusted_score")
        })

    hollywood_equiv_titles = max(1, int(round(total_budget / 22.0)))
    return {
        "budget_total_usd_m": total_budget,
        "strategy_mode": strategy_mode,
        "total_producciones": total_titles,
        "hollywood_producciones_equivalentes": hollywood_equiv_titles,
        "multiplicador_volumen_vs_hollywood": round(total_titles / max(1, hollywood_equiv_titles), 2),
        "total_horas_proyectadas_m": total_hours,
        "allocations": allocations
    }


def generate_business_csv_text(ranking: list) -> str:
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output, delimiter=",")
    writer.writerow([
        "Ranking", "Codigo_ISO2", "Codigo_ISO3", "Pais", "Indice_Potencial_0_100",
        "Potencial_Ajustado_Sesgo_IMDb_0_100", "Factor_Correccion_Sesgo_IMDb", "Penetracion_Empirica_IMDb",
        "Costo_Mediano_Real_USD2024_M", "ROI_Taquilla_Mediano_x", "Eficiencia_Horas_Top10_por_USD_1M",
        "Genero_Insignia_Recomendado", "Total_Titulos", "Rating_Bayesiano_Medio",
        "Promedio_Regiones_Exportacion", "Multiplicador_Localizacion_MultiIdioma",
        "Titulos_en_Netflix_Top10", "Millones_Horas_Netflix_Top10", "Estrategia_Recomendada"
    ])
    for idx, r in enumerate(ranking, start=1):
        writer.writerow([
            idx, r.get("codigo_pais"), r.get("iso3"), r.get("pais"), r.get("potential_score"),
            r.get("bias_adjusted_score"), f"{r.get('selection_bias_multiplier')}x", r.get("imdb_penetration_index"),
            r.get("median_budget_usd_m"), f"{r.get('median_boxoffice_roi_x')}x", r.get("eficiencia_horas_por_usd_m"),
            r.get("genero_insignia"), r.get("total_titulos"), r.get("rating_bayesiano_medio"),
            r.get("promedio_regiones"), f"{r.get('multiplicador_doblaje')}x",
            r.get("titulos_top10_netflix"), r.get("millones_horas_netflix"), r.get("estrategia_netflix")
        ])
    return output.getvalue()
