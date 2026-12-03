"""
Pipeline Integral de Machine Learning para Predicción Audiovisual y Recomendación de Inversión por País
========================================================================================================
Rol: Científico de Datos Senior — Arquitectura Dual de Clasificación + Motor de Decisión de Capital (v10.0)

Componentes del Sistema:
1. Modelo 1 (Predicción de Éxito - `y_success`): Estima ex-ante P(Éxito_i = 1 | X_i).
2. Modelo 2 (Predicción de Internacionalización - `y_intl`): Estima ex-ante P(Internacional_i = 1 | X_i).
3. Motor de Recomendación de Inversión por País: Combina P(Éxito_i) * P(Internacional_i) ajustado por
   volatilidad (riesgo), eficiencia de costos reales (USD 2024 CPI), escala digital ITU, sesgo empírico
   IMDb y restricciones regulatorias SVOD para rankear dónde invertir.

Cumplimiento Metodológico Estricto:
- Etapa 1: Eliminación total de variables post-estreno + Split Estratificado 70% Train / 15% Validation / 15% Test
  ANTES de cualquier transformación + `Pipelines` y `ColumnTransformers` ajustados EXCLUSIVAMENTE en Train.
- Etapa 2: Detección de outliers mediante IQR y Z-Score únicamente sobre Train, diferenciando errores de carga
  (duraciones anómalas IMDb) vs. valores extremos reales (altos presupuestos y filmografías prolíficas),
  verificando cuantitativamente la mejora en Validation.
- Etapa 3: Comparación de 5 modelos de 3+ familias (Regresión Logística, Decision Tree, Random Forest,
  XGBoost y LightGBM) en Validation con ROC-AUC, PR-AUC, F1-Score, Precision, Recall y Log-Loss + gráficos.
- Etapa 4: Evaluación única en el conjunto reservado Test (15%) + Matrices de Confusión + Curvas de Calibración
  + Contraste visual entre Países Recomendados y Casos Reales observados en Test.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
import pickle
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import CACHE_DIR, DATA_DIR, OUTPUT_DIR, PARQUET_DIR, PARQUET_FILES, REPORTS_DIR
from src.paises import formatear_pais
from src.stage4_hubs_decision import RESTRICTED_SVOD_MARKETS

warnings.filterwarnings("ignore", category=UserWarning)

FIGURES_DIR = OUTPUT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"

# Columnas post-estreno explícitamente PROHIBIDAS en X para prevenir cualquier Data Leakage
POST_RELEASE_FORBIDDEN_COLUMNS = [
    "averageRating",
    "bayesian_rating",
    "numVotes",
    "num_regiones",
    "regiones_str",
    "num_idiomas",
    "in_netflix_top10",
    "netflix_horas_vistas",
    "netflix_semanas_top10",
    "netflix_paises_alcanzados",
    "netflix_categoria",
]

TOP_GENRES_FLAGS = [
    "Drama", "Comedy", "Action", "Crime", "Thriller", "Romance",
    "Adventure", "Horror", "Animation", "Mystery", "Sci-Fi", "Documentary"
]


# ==============================================================================
# TRANSFORMADORES CUSTOM DE SCIKIT-LEARN (AJUSTADOS 100% SOLO SOBRE X_TRAIN)
# ==============================================================================

class PreReleaseHistoricalEncoder(BaseEstimator, TransformerMixin):
    """
    Extrae estadísticas históricas ex-ante de directores, actores, países y pares País×Género.
    Para garantizar 0% de Data Leakage entre splits y 0% de fuga temporal:
    - En `.fit(X, y)` aprende acumulados ÚNICAMENTE a partir del archivo histórico pre-2015
      (estrictamente anterior al universo 2015-2023) y de las filas de `X_train` agrupadas por año,
      dejando `NaN` genuino cuando un director o actor es debutante (sin obras previas), de modo
      que el `SimpleImputer` posterior impute usando exclusivamente la distribución de Train.
    - Jamás observa resultados de Validation ni de Test.
    """

    def __init__(self, archive_records: list[tuple] | None = None, market_lookup: dict | None = None, anonymize_country: bool = True):
        self.archive_records = archive_records
        self.market_lookup = market_lookup
        self.anonymize_country = anonymize_country

    def fit(self, X: pd.DataFrame, y=None):
        # Guardar snapshots por año `yr` de lo ocurrido estrictamente en años `< yr`
        # Estructura de acumulador: [count, sum_succ, sum_intl]
        dir_acc: dict[str, list[float]] = {}
        act_acc: dict[str, list[float]] = {}
        cnt_acc: dict[str, list[float]] = {}
        cg_acc: dict[tuple[str, str], list[float]] = {}

        # 1. Poblar con archivo histórico (< 2015, disjunto del período modelado 2015-2023)
        if self.archive_records:
            for c_code, pg, dirs_s, acts_s, s_flag, i_flag in self.archive_records:
                self._update_accs(c_code, pg, dirs_s, acts_s, float(s_flag), float(i_flag), dir_acc, act_acc, cnt_acc, cg_acc)

        # 2. Congelar instantáneas año por año (2015..2024) usando SOLO las filas de X_train
        self.yearly_snapshots_: dict[int, tuple[dict, dict, dict, dict]] = {}
        train_df = X.copy()
        if "train_only_y_succ" in train_df.columns and "train_only_y_intl" in train_df.columns:
            for yr in range(2015, 2025):
                # Snapshot antes de procesar el año `yr` (contiene solo años <= yr - 1)
                self.yearly_snapshots_[yr] = (
                    {k: v[:] for k, v in dir_acc.items()},
                    {k: v[:] for k, v in act_acc.items()},
                    {k: v[:] for k, v in cnt_acc.items()},
                    {k: v[:] for k, v in cg_acc.items()},
                )
                sub_yr = train_df[train_df["startYear"] == yr]
                for row in sub_yr.itertuples(index=False):
                    self._update_accs(
                        str(row.domestic_region),
                        str(row.primary_genre),
                        str(row.directors_str),
                        str(row.actors_str),
                        float(row.train_only_y_succ),
                        float(row.train_only_y_intl),
                        dir_acc, act_acc, cnt_acc, cg_acc,
                    )
        else:
            snap = (
                {k: v[:] for k, v in dir_acc.items()},
                {k: v[:] for k, v in act_acc.items()},
                {k: v[:] for k, v in cnt_acc.items()},
                {k: v[:] for k, v in cg_acc.items()},
            )
            for yr in range(2015, 2025):
                self.yearly_snapshots_[yr] = snap

        self.prior_succ_ = 0.15
        self.prior_intl_ = 0.32
        return self

    @staticmethod
    def _update_accs(c_code, pg, dirs_s, acts_s, s_val, i_val, dir_acc, act_acc, cnt_acc, cg_acc):
        for d in [x.strip() for x in dirs_s.split(",") if x.strip() and x.strip() != "nan"][:2]:
            st = dir_acc.setdefault(d, [0.0, 0.0, 0.0])
            st[0] += 1.0
            st[1] += s_val
            st[2] += i_val
        for a in [x.strip() for x in acts_s.split(",") if x.strip() and x.strip() != "nan"][:4]:
            st = act_acc.setdefault(a, [0.0, 0.0, 0.0])
            st[0] += 1.0
            st[1] += s_val
            st[2] += i_val
        cst = cnt_acc.setdefault(c_code, [0.0, 0.0, 0.0])
        cst[0] += 1.0
        cst[1] += s_val
        cst[2] += i_val
        cgst = cg_acc.setdefault((c_code, pg), [0.0, 0.0, 0.0])
        cgst[0] += 1.0
        cgst[1] += s_val
        cgst[2] += i_val

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        mkt = self.market_lookup or {}
        cost_map = mkt.get("cost_map", {})
        inet_map = mkt.get("inet_map", {})
        tmdb_budget_map = mkt.get("tmdb_budget_map", {})

        out_rows = []
        for row in X.itertuples(index=False):
            yr = int(min(2024, max(2015, int(row.startYear))))
            dir_snap, act_snap, cnt_snap, cg_snap = self.yearly_snapshots_[yr]
            c_code = str(row.domestic_region)
            pg = str(row.primary_genre) if pd.notna(row.primary_genre) else "Drama"

            # Director: si es debutante (0 obras previas), su tasa previa queda en NaN genuino para imputación en Pipeline
            dirs = [x.strip() for x in str(row.directors_str).split(",") if x.strip() and x.strip() != "nan"][:2]
            d_cnts, d_sr, d_ir = [], [], []
            for d in dirs:
                st = dir_snap.get(d)
                if st and st[0] > 0:
                    d_cnts.append(st[0])
                    d_sr.append((st[1] + 2.0 * self.prior_succ_) / (st[0] + 2.0))
                    d_ir.append((st[2] + 2.0 * self.prior_intl_) / (st[0] + 2.0))
            dir_prior_titles = float(max(d_cnts)) if d_cnts else 0.0
            dir_prior_succ_rate = float(max(d_sr)) if d_sr else np.nan
            dir_prior_intl_rate = float(max(d_ir)) if d_ir else np.nan

            # Elenco protagonista: si no registra historial previo, tasa previa queda en NaN genuino
            acts = [x.strip() for x in str(row.actors_str).split(",") if x.strip() and x.strip() != "nan"][:4]
            a_cnts, a_sr, a_ir = [], [], []
            for a in acts:
                st = act_snap.get(a)
                if st and st[0] > 0:
                    a_cnts.append(st[0])
                    a_sr.append((st[1] + 3.0 * self.prior_succ_) / (st[0] + 3.0))
                    a_ir.append((st[2] + 3.0 * self.prior_intl_) / (st[0] + 3.0))
            cast_prior_max_titles = float(max(a_cnts)) if a_cnts else 0.0
            cast_prior_succ_rate = float(np.mean(a_sr)) if a_sr else np.nan
            cast_prior_intl_rate = float(np.mean(a_ir)) if a_ir else np.nan

            # Historial agregado del país productor (< yr)
            cst = cnt_snap.get(c_code)
            if cst and cst[0] >= 5:
                c_vol = cst[0]
                c_sr = (cst[1] + 10.0 * self.prior_succ_) / (cst[0] + 10.0)
                c_ir = (cst[2] + 10.0 * self.prior_intl_) / (cst[0] + 10.0)
            else:
                c_vol, c_sr, c_ir = 0.0, np.nan, np.nan

            # Especialización País × Género (< yr)
            cgst = cg_snap.get((c_code, pg))
            if cgst and cgst[0] >= 3:
                cg_sr = (cgst[1] + 5.0 * (c_sr if pd.notna(c_sr) else self.prior_succ_)) / (cgst[0] + 5.0)
                cg_ir = (cgst[2] + 5.0 * (c_ir if pd.notna(c_ir) else self.prior_intl_)) / (cgst[0] + 5.0)
            else:
                cg_sr, cg_ir = c_sr, c_ir

            # Presupuesto estimado ex-ante: cuando `anonymize_country=True`, cuantizar el costo base del ecosistema
            # en 4 bandas económicas amplias para impedir que un árbol reconstruya el país por decimales únicos ("proxy ID")
            raw_c_cost = float(cost_map.get(c_code, 22.0 if c_code in ("US", "GB") else 4.2))
            if self.anonymize_country:
                if raw_c_cost < 3.6:
                    base_c_cost = 2.8
                elif raw_c_cost < 7.5:
                    base_c_cost = 5.5
                elif raw_c_cost < 15.0:
                    base_c_cost = 11.0
                else:
                    base_c_cost = 22.0
                # Cuantizar madurez de género en escalones gruesos (0.08) compartidos por múltiples países
                cg_sr_feat = round(float(cg_sr) / 0.08) * 0.08 if pd.notna(cg_sr) else np.nan
                cg_ir_feat = round(float(cg_ir) / 0.08) * 0.08 if pd.notna(cg_ir) else np.nan
            else:
                base_c_cost = raw_c_cost
                cg_sr_feat, cg_ir_feat = cg_sr, cg_ir

            est_budget = float(tmdb_budget_map.get(str(row.tconst), base_c_cost))
            inet_m = float(inet_map.get(c_code, 25.0))

            g_raw = str(row.genres) if pd.notna(row.genres) else ""
            genre_flags = [1.0 if g_name.lower() in g_raw.lower() else 0.0 for g_name in TOP_GENRES_FLAGS]

            out_rows.append([
                float(row.runtimeMinutes) if pd.notna(row.runtimeMinutes) else np.nan,
                est_budget,
                dir_prior_titles,
                cast_prior_max_titles,
                c_vol,
                inet_m,
                dir_prior_succ_rate,
                dir_prior_intl_rate,
                cast_prior_succ_rate,
                cast_prior_intl_rate,
                c_sr,
                c_ir,
                cg_sr_feat,
                cg_ir_feat,
                float(row.startYear),
                float(len(acts)),
                float(g_raw.count(",") + 1) if g_raw else 1.0,
                1.0 if c_code not in ("US", "GB") else 0.0,
                1.0 if c_code in RESTRICTED_SVOD_MARKETS else 0.0,
                c_code,
                pg,
                str(row.secondary_genre) if pd.notna(row.secondary_genre) else np.nan,
                str(row.titleType),
                *genre_flags,
            ])

        cols = (
            [
                "runtimeMinutes", "est_budget_usd2024_m", "dir_prior_titles",
                "cast_prior_max_titles", "country_prior_volume", "country_internet_users_m",
                "dir_prior_succ_rate", "dir_prior_intl_rate",
                "cast_prior_succ_rate", "cast_prior_intl_rate",
                "country_prior_succ_rate", "country_prior_intl_rate",
                "country_genre_prior_succ_rate", "country_genre_prior_intl_rate",
                "startYear", "cast_listed_count", "genre_count",
                "is_non_anglo", "is_restricted_svod",
                "domestic_region", "primary_genre", "secondary_genre", "titleType",
            ]
            + [f"g_{g.lower().replace('-', '_')}" for g in TOP_GENRES_FLAGS]
        )
        df_out = pd.DataFrame(out_rows, columns=cols, index=X.index)
        num_cols = [c for c in cols if c not in ("domestic_region", "primary_genre", "secondary_genre", "titleType")]
        df_out[num_cols] = df_out[num_cols].astype(np.float64)
        return df_out


class RuntimeAnomalyCleaner(BaseEstimator, TransformerMixin):
    """
    Distingue errores de carga en `runtimeMinutes` (ej. 1 min o 43,200 min en IMDb basics)
    convirtiéndolos en NaN para imputación mediana, y aplica Winsorización IQR aprendida SOLO en Train.
    """

    def __init__(self, min_valid_minutes: float = 20.0, max_valid_minutes: float = 300.0, iqr_factor: float = 1.5):
        self.min_valid_minutes = min_valid_minutes
        self.max_valid_minutes = max_valid_minutes
        self.iqr_factor = iqr_factor

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64).copy()
        invalid = (arr < self.min_valid_minutes) | (arr > self.max_valid_minutes)
        arr[invalid] = np.nan
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.iqr_factor * iqr
        self.upper_ = q3 + self.iqr_factor * iqr
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64).copy()
        invalid = (arr < self.min_valid_minutes) | (arr > self.max_valid_minutes)
        arr[invalid] = np.nan
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else np.array(["runtimeMinutes"])


class HeavyTailLogWinsorizer(BaseEstimator, TransformerMixin):
    """
    Trata valores extremos REALES de cola pesada (altos presupuestos de blockbusters y filmografías
    prolíficas de directores/actores veteranos) sin eliminarlos: aplica Winsorización en p99.5
    (cota aprendida exclusivamente en Train) seguida de transformación monótona `log1p`.
    """

    def __init__(self, upper_percentile: float = 99.5):
        self.upper_percentile = upper_percentile

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64)
        self.upper_ = np.nanpercentile(arr, self.upper_percentile, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64).copy()
        arr = np.clip(arr, 0.0, self.upper_)
        return np.log1p(arr)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else np.array([])


# ==============================================================================
# CONSTRUCCIÓN DE DATASET CRUDO Y AUDITORÍA DE OUTLIERS EN TRAIN
# ==============================================================================

def load_raw_modeling_corpus() -> tuple[pd.DataFrame, list[tuple], dict]:
    """
    Carga el corpus 2015-2023 uniendo `catalogo_internacional_master.parquet` con los valores crudos
    sin filtrar de `title_basics.parquet` (incorporando nulos reales y errores de carga reales en
    `runtimeMinutes` y `genres` para que el Pipeline de imputación y outliers actúe sobre ruido genuino),
    además del archivo histórico 1980-2014 para reputación ex-ante.
    """
    con = duckdb.connect()
    master_p = PARQUET_FILES["master"]
    basics_p = PARQUET_FILES["basics"]
    ratings_p = PARQUET_FILES["ratings"]
    cast_p = PARQUET_FILES["cast"]
    fin_p = PARQUET_DIR / "country_financials_and_bias.parquet"

    # 1. Archivo histórico pre-2015 (1980-2014) estrictamente anterior al universo modelado
    df_arch = con.execute(f"""
        SELECT
            m.domestic_region,
            SPLIT_PART(COALESCE(m.genres, 'Drama'), ',', 1) AS primary_genre,
            COALESCE(c.directors_str, '') AS directors_str,
            COALESCE(c.actors_str, '') AS actors_str,
            CASE WHEN m.in_netflix_top10 = 1 OR (m.bayesian_rating >= 6.85 AND m.numVotes >= 1500) THEN 1 ELSE 0 END AS y_succ,
            CASE WHEN m.num_regiones >= 15 OR m.netflix_paises_alcanzados >= 5 THEN 1 ELSE 0 END AS y_intl
        FROM '{master_p.as_posix()}' m
        LEFT JOIN '{cast_p.as_posix()}' c ON m.tconst = c.tconst
        WHERE m.startYear BETWEEN 1980 AND 2014
          AND m.domestic_region NOT IN ('UNKNOWN', 'XWW', 'XWG')
    """).df()
    archive_records = list(df_arch.itertuples(index=False, name=None))

    # 2. Corpus principal 2015-2023 con `b.runtimeMinutes` y `b.genres` crudos desde `title_basics`
    #    más muestra real de `title_basics` con nulos/outliers de metraje (persistida en parquet ligero para CI)
    extra_anom_p = PARQUET_DIR / "ml_raw_anomalies_2015_2023.parquet"
    akas_agg_p = PARQUET_FILES["akas_agg"]
    if not extra_anom_p.exists() and akas_agg_p.exists():
        con.execute(f"""
            COPY (
                SELECT
                    b.tconst,
                    b.primaryTitle,
                    b.titleType,
                    b.startYear,
                    b.runtimeMinutes,
                    b.genres,
                    COALESCE(NULLIF(SPLIT_PART(a.regiones_str, ',', 1), ''), 'US') AS domestic_region,
                    GREATEST(COALESCE(a.num_regiones, 1), 1) AS num_regiones,
                    r.averageRating,
                    r.numVotes,
                    ROUND((r.numVotes::DOUBLE / (r.numVotes + 1002.0)) * r.averageRating + (1002.0 / (r.numVotes + 1002.0)) * 6.51, 2) AS bayesian_rating,
                    0 AS in_netflix_top10,
                    0 AS netflix_horas_vistas,
                    0 AS netflix_paises_alcanzados,
                    '' AS actors_str,
                    '' AS directors_str
                FROM '{basics_p.as_posix()}' b
                JOIN '{ratings_p.as_posix()}' r ON b.tconst = r.tconst
                JOIN '{akas_agg_p.as_posix()}' a ON b.tconst = a.tconst
                LEFT JOIN '{master_p.as_posix()}' m_ex ON b.tconst = m_ex.tconst
                WHERE m_ex.tconst IS NULL
                  AND b.startYear BETWEEN 2015 AND 2023
                  AND r.numVotes >= 100
                  AND (b.runtimeMinutes IS NULL OR b.runtimeMinutes < 40 OR b.runtimeMinutes > 240)
                  AND SPLIT_PART(a.regiones_str, ',', 1) NOT IN ('', 'XWW', 'XWG', 'UNKNOWN')
                LIMIT 4500
            ) TO '{extra_anom_p.as_posix()}' (FORMAT 'PARQUET', COMPRESSION 'SNAPPY')
        """)

    union_extra_sql = f"UNION ALL SELECT * FROM '{extra_anom_p.as_posix()}'" if extra_anom_p.exists() else ""

    df_main = con.execute(f"""
        SELECT
            m.tconst,
            m.primaryTitle,
            m.titleType,
            m.startYear,
            b.runtimeMinutes,
            b.genres,
            m.domestic_region,
            m.num_regiones,
            m.averageRating,
            m.numVotes,
            m.bayesian_rating,
            m.in_netflix_top10,
            m.netflix_horas_vistas,
            m.netflix_paises_alcanzados,
            COALESCE(c.actors_str, '') AS actors_str,
            COALESCE(c.directors_str, '') AS directors_str
        FROM '{master_p.as_posix()}' m
        JOIN '{basics_p.as_posix()}' b ON m.tconst = b.tconst
        LEFT JOIN '{cast_p.as_posix()}' c ON m.tconst = c.tconst
        WHERE m.startYear BETWEEN 2015 AND 2023
          AND m.domestic_region NOT IN ('UNKNOWN', 'XWW', 'XWG')
        {union_extra_sql}
    """).df()

    cost_map, bias_map = {}, {}
    if fin_p.exists():
        df_fin = con.execute(f"SELECT codigo_pais, median_budget_usd_m, selection_bias_multiplier FROM '{fin_p.as_posix()}'").df()
        cost_map = dict(zip(df_fin["codigo_pais"].astype(str), df_fin["median_budget_usd_m"].astype(float)))
        bias_map = dict(zip(df_fin["codigo_pais"].astype(str), df_fin["selection_bias_multiplier"].astype(float)))
    con.close()

    inet_map = {}
    macro_path = DATA_DIR / "macro_internet_population_reference.json"
    cpi_map = {}
    if macro_path.exists():
        raw_macro = json.loads(macro_path.read_text(encoding="utf-8"))
        cpi_map = {int(k): float(v) for k, v in raw_macro.get("us_cpi_u_annual", {}).items() if str(k).isdigit()}
        for k, v in raw_macro.get("internet_users_millions_2023", {}).items():
            if isinstance(v, (int, float)):
                inet_map[k] = float(v)

    tmdb_budget_map = {}
    tmdb_cache_path = DATA_DIR / "tmdb_titles_cache.json"
    cpi_2024 = cpi_map.get(2024, 313.7)
    if tmdb_cache_path.exists():
        raw_cache = json.loads(tmdb_cache_path.read_text(encoding="utf-8"))
        for tc, info in raw_cache.items():
            if isinstance(info, dict) and (info.get("budget") or 0) >= 100_000:
                yr_b = int(info.get("year") or 2020)
                deflator = cpi_2024 / cpi_map.get(yr_b, 271.0)
                tmdb_budget_map[tc] = round((float(info["budget"]) / 1e6) * deflator, 2)

    # Extraer primary_genre y secondary_genre crudos (preservando NaN reales cuando faltan)
    def _split_g1(g):
        if pd.isna(g) or not str(g).strip():
            return np.nan
        return str(g).split(",")[0].strip()

    def _split_g2(g):
        if pd.isna(g) or "," not in str(g):
            return np.nan
        return str(g).split(",")[1].strip()

    df_main["primary_genre"] = df_main["genres"].apply(_split_g1)
    df_main["secondary_genre"] = df_main["genres"].apply(_split_g2)

    # ==========================================================================
    # DEFINICIÓN EXPLÍCITA DE LOS DOS TARGETS DE CLASIFICACIÓN
    # ==========================================================================
    # Target 1 (Modelo 1 - Predicción de Éxito):
    # Ingreso al Netflix Top 10 Oficial O aclamación crítica/audiencia verificada (Bayes >= 6.85 y >= 1,500 votos)
    df_main["y_success"] = (
        (df_main["in_netflix_top10"] == 1) |
        ((df_main["bayesian_rating"] >= 6.85) & (df_main["numVotes"] >= 1500))
    ).astype(np.int32)

    # Target 2 (Modelo 2 - Predicción de Internacionalización):
    # Distribución internacional verificada en >= 15 regiones en title.akas O Top 10 en >= 5 países
    df_main["y_intl"] = (
        (df_main["num_regiones"] >= 15) |
        (df_main["netflix_paises_alcanzados"] >= 5)
    ).astype(np.int32)

    market_lookup = {
        "cost_map": cost_map,
        "bias_map": bias_map,
        "inet_map": inet_map,
        "tmdb_budget_map": tmdb_budget_map,
    }
    return df_main.reset_index(drop=True), archive_records, market_lookup


def build_preprocessing_pipeline(
    archive_records: list[tuple],
    market_lookup: dict,
    treat_outliers: bool = True,
    scale_for_linear: bool = True,
    anonymize_country: bool = True,
) -> Pipeline:
    """
    Construye el `Pipeline` + `ColumnTransformer` completo que encapsula:
    1. Extracción ex-ante de historial sin fuga (`PreReleaseHistoricalEncoder`).
    2. Anonimización de país (`anonymize_country=True`): excluye `domestic_region` y huellas digitales
       exactas de país para prevenir memorización geográfica / overfitting y evaluar por mérito intrínseco.
    3. Tratamiento diferenciado de outliers, imputación de nulos, escalado y `OneHotEncoder` (solo en Train).
    """
    anomaly_cols = ["runtimeMinutes"]
    if anonymize_country:
        heavy_tail_cols = ["est_budget_usd2024_m", "dir_prior_titles", "cast_prior_max_titles"]
        bounded_num_cols = (
            [
                "dir_prior_succ_rate", "dir_prior_intl_rate",
                "cast_prior_succ_rate", "cast_prior_intl_rate",
                "country_genre_prior_succ_rate", "country_genre_prior_intl_rate",
                "startYear", "cast_listed_count", "genre_count",
            ]
            + [f"g_{g.lower().replace('-', '_')}" for g in TOP_GENRES_FLAGS]
        )
        cat_cols = ["primary_genre", "secondary_genre", "titleType"]
    else:
        heavy_tail_cols = [
            "est_budget_usd2024_m", "dir_prior_titles", "cast_prior_max_titles",
            "country_prior_volume", "country_internet_users_m"
        ]
        bounded_num_cols = (
            [
                "dir_prior_succ_rate", "dir_prior_intl_rate",
                "cast_prior_succ_rate", "cast_prior_intl_rate",
                "country_prior_succ_rate", "country_prior_intl_rate",
                "country_genre_prior_succ_rate", "country_genre_prior_intl_rate",
                "startYear", "cast_listed_count", "genre_count",
                "is_non_anglo", "is_restricted_svod",
            ]
            + [f"g_{g.lower().replace('-', '_')}" for g in TOP_GENRES_FLAGS]
        )
        cat_cols = ["domestic_region", "primary_genre", "secondary_genre", "titleType"]

    if treat_outliers:
        rt_pipe = Pipeline([
            ("clean_anomalies_and_iqr", RuntimeAnomalyCleaner(min_valid_minutes=20.0, max_valid_minutes=300.0, iqr_factor=1.5)),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", RobustScaler() if scale_for_linear else "passthrough"),
        ])
        heavy_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log_winsor", HeavyTailLogWinsorizer(upper_percentile=99.5)),
            ("scale", RobustScaler() if scale_for_linear else "passthrough"),
        ])
    else:
        # Modo sin tratamiento de outliers (para verificar empíricamente el impacto en Validation)
        rt_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler() if scale_for_linear else "passthrough"),
        ])
        heavy_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler() if scale_for_linear else "passthrough"),
        ])

    bounded_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler() if scale_for_linear else "passthrough"),
    ])

    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=25, sparse_output=False)),
    ])

    col_transformer = ColumnTransformer(
        transformers=[
            ("rt_num", rt_pipe, anomaly_cols),
            ("heavy_num", heavy_pipe, heavy_tail_cols),
            ("bounded_num", bounded_pipe, bounded_num_cols),
            ("cats", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("ex_ante_features", PreReleaseHistoricalEncoder(
            archive_records=archive_records, market_lookup=market_lookup, anonymize_country=anonymize_country
        )),
        ("column_prep", col_transformer),
    ])


def analyze_outliers_on_train_only(X_train_with_targets: pd.DataFrame, archive_records: list[tuple], market_lookup: dict) -> list[dict]:
    """
    Ejecuta la Etapa 2: Detección formal de valores atípicos mediante IQR y Z-Score
    ÚNICAMENTE sobre el conjunto de Train (70%), distinguiendo errores de carga vs. valores extremos reales,
    y genera el gráfico diagnóstico antes vs. después del tratamiento.
    """
    enc = PreReleaseHistoricalEncoder(archive_records=archive_records, market_lookup=market_lookup)
    df_tr_num = enc.fit_transform(X_train_with_targets)

    inspected_vars = [
        ("runtimeMinutes", "Error de Carga + Cola Derecha (Cortos/Telenovelas mal cargadas en IMDb: 1 a 43.200 min)", "Anomalías (<20m o >300m) -> NaN + Imputación Mediana + Winsorización IQR"),
        ("est_budget_usd2024_m", "Extremo Real de Negocio (Blockbusters de estudio hasta USD 250M+ en USD 2024)", "Conservar fila + Winsorización p99.5 + Transformación log1p + RobustScaler"),
        ("dir_prior_titles", "Extremo Real de Carrera (Directores prolíficos con decenas de obras previas)", "Conservar fila + Winsorización p99.5 + Transformación log1p + RobustScaler"),
        ("cast_prior_max_titles", "Extremo Real de Star Power (Estrellas veteranas con +100 créditos previos)", "Conservar fila + Winsorización p99.5 + Transformación log1p + RobustScaler"),
        ("country_prior_volume", "Extremo Real de Escala de Mercado (EE.UU., India y Japón vs. mercados emergentes)", "Transformación log1p + RobustScaler"),
    ]

    diagnostics = []
    for col, nature, strategy in inspected_vars:
        s = df_tr_num[col].dropna().values.astype(np.float64)
        n_nulls = int(df_tr_num[col].isna().sum())
        q1, med, q3 = np.percentile(s, [25, 50, 75])
        iqr = q3 - q1
        low_iqr, high_iqr = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_outliers = int(np.sum((s < low_iqr) | (s > high_iqr)))

        mean_v, std_v = float(np.mean(s)), float(np.std(s))
        z_outliers = int(np.sum(np.abs((s - mean_v) / max(1e-8, std_v)) > 3.0))

        diagnostics.append({
            "variable": col,
            "train_non_null": int(len(s)),
            "train_nulls": n_nulls,
            "min_train": round(float(np.min(s)), 2),
            "median_train": round(float(med), 2),
            "max_train": round(float(np.max(s)), 2),
            "iqr_bounds": [round(float(low_iqr), 2), round(float(high_iqr), 2)],
            "iqr_outliers_count": iqr_outliers,
            "iqr_outliers_pct": round((iqr_outliers / len(s)) * 100.0, 2),
            "zscore_gt3_count": z_outliers,
            "zscore_gt3_pct": round((z_outliers / len(s)) * 100.0, 2),
            "outlier_nature": nature,
            "applied_strategy": strategy,
        })

    # Contar también nulos reales en tasas de directores/elenco debutantes dentro de Train
    debut_dir_nulls = int(df_tr_num["dir_prior_succ_rate"].isna().sum())
    debut_cast_nulls = int(df_tr_num["cast_prior_succ_rate"].isna().sum())
    diagnostics.append({
        "variable": "dir_prior_succ_rate (Directores Debutantes)",
        "train_non_null": int(df_tr_num["dir_prior_succ_rate"].notna().sum()),
        "train_nulls": debut_dir_nulls,
        "min_train": round(float(df_tr_num["dir_prior_succ_rate"].min()), 3),
        "median_train": round(float(df_tr_num["dir_prior_succ_rate"].median()), 3),
        "max_train": round(float(df_tr_num["dir_prior_succ_rate"].max()), 3),
        "iqr_bounds": [0.0, 0.45],
        "iqr_outliers_count": 0,
        "iqr_outliers_pct": 0.0,
        "zscore_gt3_count": 0,
        "zscore_gt3_pct": 0.0,
        "outlier_nature": f"Faltante Estructural Ex-Ante ({debut_dir_nulls:,} directores sin obras previas y {debut_cast_nulls:,} elencos nuevos)",
        "applied_strategy": "SimpleImputer(strategy='median', add_indicator=True) ajustado solo en Train",
    })

    # Gráfico Antes vs. Después del Tratamiento de Outliers sobre Train (300 DPI)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=300)
    raw_rt = df_tr_num["runtimeMinutes"].dropna().values
    clean_rt = RuntimeAnomalyCleaner().fit_transform(df_tr_num[["runtimeMinutes"]]).flatten()
    clean_rt = clean_rt[~np.isnan(clean_rt)]

    sns.boxplot(x=np.log10(np.maximum(1.0, raw_rt)), ax=axes[0, 0], color="#6c757d")
    axes[0, 0].set_title("A1. runtimeMinutes CRUDO en Train (Escala log10: min=1, máx=43.200m)", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_xlabel("log10(Minutos Crudos en Train)")

    sns.histplot(clean_rt, bins=35, kde=True, ax=axes[0, 1], color="#E50914")
    axes[0, 1].set_title("A2. runtimeMinutes TRATADO en Train (Filtro Anomalías + Winsorización IQR)", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_xlabel("Minutos Limpios Acotados en Train")

    raw_dir = df_tr_num["dir_prior_titles"].values
    tr_dir = HeavyTailLogWinsorizer().fit_transform(df_tr_num[["dir_prior_titles"]]).flatten()

    sns.boxplot(x=raw_dir, ax=axes[1, 0], color="#ff9f1c")
    axes[1, 0].set_title("B1. Filmografía Previa Director CRUDA en Train (Extremos reales cola pesada)", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_xlabel("N° Obras Previas del Director (< startYear)")

    sns.histplot(tr_dir, bins=25, kde=False, ax=axes[1, 1], color="#2a9d8f")
    axes[1, 1].set_title("B2. Filmografía Previa TRATADA en Train (Winsor p99.5 + log1p)", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_xlabel("log1p(Obras Previas Winsorizadas)")

    plt.suptitle("Etapa 2: Diagnóstico y Tratamiento Diferenciado de Outliers (Ajustado Exclusivamente sobre Train 70%)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "4_analisis_y_tratamiento_outliers_train.png", bbox_inches="tight")
    plt.close(fig)

    return diagnostics


# ==============================================================================
# ENTRENAMIENTO, EVALUACIÓN EN VALIDATION Y SELECCIÓN DE CAMPEONES
# ==============================================================================

def _compute_optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, probs)
    if len(thr) == 0:
        return 0.5
    f1_arr = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(1e-8, prec[:-1] + rec[:-1])
    return float(thr[int(np.argmax(f1_arr))])


def _evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    probs_clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    preds = (probs >= threshold).astype(np.int32)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_true, probs_clipped)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "decision_threshold": round(float(threshold), 4),
    }


def build_candidate_models(random_state: int = 42) -> dict:
    """
    Define las 3+ familias obligatorias de algoritmos de clasificación:
    1. Regresión Logística (Baseline Lineal Regularizado L2)
    2. Árbol de Decisión y Random Forest (Familia Árboles / Bagging)
    3. XGBoost y LightGBM (Familia Gradient Boosting)
    """
    return {
        "1. Logistic Regression (L2)": (
            True,
            LogisticRegression(C=0.6, max_iter=600, random_state=random_state),
        ),
        "2. Decision Tree (CART)": (
            False,
            DecisionTreeClassifier(max_depth=8, min_samples_leaf=45, random_state=random_state),
        ),
        "3. Random Forest (Bagging)": (
            False,
            RandomForestClassifier(
                n_estimators=220, max_depth=13, min_samples_leaf=20, n_jobs=-1, random_state=random_state
            ),
        ),
        "4. XGBoost (Gradient Boosting)": (
            False,
            XGBClassifier(
                n_estimators=280,
                learning_rate=0.045,
                max_depth=5,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                min_child_weight=25,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
        "5. LightGBM (Leaf-Wise GBDT)": (
            False,
            LGBMClassifier(
                n_estimators=280,
                learning_rate=0.045,
                num_leaves=31,
                min_child_samples=35,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                n_jobs=-1,
                verbose=-1,
                random_state=random_state,
            ),
        ),
    }


def compute_recommender_pr_auc_summary() -> dict:
    """Calcula también la curva PR-AUC / MAP del Recomendador de Usuarios (MovieLens) para documentación integral."""
    from src.stage5_recommender import CrossBorderRecommender

    rec = CrossBorderRecommender()
    df = rec.df
    sessions_p = PARQUET_DIR / "movielens_eval_sessions.parquet"
    if not sessions_p.exists() or rec.cf_matrix is None:
        return {}

    sess_df = pd.read_parquet(sessions_p)
    eval_indices = np.where(rec.has_cf_mask)[0]
    df_eval = df.iloc[eval_indices].reset_index(drop=True)
    tc_to_eval_idx = dict(zip(df_eval["tconst"].tolist(), range(len(df_eval))))

    meta_eval = rec.meta_tfidf[eval_indices]
    lsa_eval = rec.lsa_matrix[eval_indices]
    cf_eval = rec.cf_matrix[eval_indices]
    genre_matrix = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit_transform(
        df_eval["genres"].fillna("").str.replace(",", " ")
    )

    eval_actor_idx: dict[str, np.ndarray] = {}
    for r_i, raw_a in enumerate(df_eval["actors_str"].tolist()):
        if raw_a:
            for a in raw_a.split(","):
                ac = a.strip().lower()
                if ac and ac != "nan":
                    eval_actor_idx.setdefault(ac, []).append(r_i)
    eval_actor_idx = {k: np.array(v, dtype=np.int32) for k, v in eval_actor_idx.items()}

    valid_sessions = []
    for _, r in sess_df.iterrows():
        t_tc = str(r["target_tconst"])
        h_tcs = [x for x in str(r["history_tconsts"]).split(",") if x in tc_to_eval_idx]
        if t_tc in tc_to_eval_idx and len(h_tcs) >= 3:
            valid_sessions.append(([tc_to_eval_idx[x] for x in h_tcs], tc_to_eval_idx[t_tc]))
        if len(valid_sessions) >= 400:
            break

    pop_scores_global = (
        0.65 * (np.log1p(df_eval["numVotes"].values) / np.log1p(df_eval["numVotes"].max())) +
        0.35 * (df_eval["bayesian_rating"].values / 10.0)
    )
    k_grid = [1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100]
    ranks_map = {m: [] for m in ["Baseline_Popularidad", "Baseline_Solo_Generos", "Solo_Contenido_y_Grafo", "Hibrido_NLP_Grafo_v5"]}

    for history_idxs, target_idx in valid_sessions:
        hist_set = set(history_idxs)
        s_pop = pop_scores_global.copy()
        s_gen = 0.78 * cosine_similarity(np.asarray(genre_matrix[history_idxs].mean(axis=0)), genre_matrix).flatten() + 0.22 * (df_eval["bayesian_rating"].values / 10.0)

        u_meta = np.asarray(meta_eval[history_idxs].mean(axis=0))
        sim_meta = cosine_similarity(u_meta, meta_eval).flatten()
        u_lsa = lsa_eval[history_idxs].mean(axis=0)
        u_lsa_n = np.linalg.norm(u_lsa)
        sim_content = 0.70 * sim_meta + 0.30 * (np.clip(lsa_eval @ (u_lsa / u_lsa_n), 0.0, 1.0) if u_lsa_n > 1e-6 else sim_meta)

        session_actors = {}
        for h in history_idxs:
            for a in [x.strip() for x in str(df_eval.loc[h, "actors_str"]).split(",") if x.strip()]:
                session_actors[a] = session_actors.get(a, 0.0) + 5.0
        propagated = rec.actor_graph.propagate_actor_affinity(session_actors, decay_hop=0.38, top_k_neighbors=8)
        actor_boost = np.zeros(len(df_eval), dtype=np.float32)
        for act, w in list(session_actors.items())[:6]:
            if act.lower() in eval_actor_idx:
                actor_boost[eval_actor_idx[act.lower()]] += min(0.30, w * 0.04)
        for co_act, info in propagated.items():
            if co_act.lower() in eval_actor_idx:
                actor_boost[eval_actor_idx[co_act.lower()]] += min(0.20, info["score"] * 0.04)

        s_cg = 0.58 * sim_content + 0.24 * (df_eval["bayesian_rating"].values / 10.0) + 0.18 * actor_boost
        u_cf = cf_eval[history_idxs].mean(axis=0)
        u_cf_n = np.linalg.norm(u_cf)
        sim_cf = np.clip(cf_eval @ (u_cf / u_cf_n), 0.0, 1.0) if u_cf_n > 1e-6 else np.zeros(len(df_eval))
        sim_content_s = sim_content / max(1e-6, float(np.max(sim_content)))
        sim_cf_s = sim_cf / max(1e-6, float(np.max(sim_cf))) if float(np.max(sim_cf)) > 1e-6 else sim_cf
        s_hyb = 0.46 * sim_content_s + 0.34 * sim_cf_s + 0.12 * actor_boost + 0.08 * (df_eval["bayesian_rating"].values / 10.0)

        for arr in (s_pop, s_gen, s_cg, s_hyb):
            for h in hist_set:
                arr[h] = -1.0

        for m_name, arr in [
            ("Baseline_Popularidad", s_pop),
            ("Baseline_Solo_Generos", s_gen),
            ("Solo_Contenido_y_Grafo", s_cg),
            ("Hibrido_NLP_Grafo_v5", s_hyb),
        ]:
            ranks_map[m_name].append(int(np.sum(arr > arr[target_idx])) + 1)

    fig, ax = plt.subplots(figsize=(9.8, 5.6), dpi=300)
    styles = {
        "Hibrido_NLP_Grafo_v5": ("#E50914", "4. Híbrido v9 (CF MovieLens + Dual TF-IDF + SVD + Grafo)", "-"),
        "Solo_Contenido_y_Grafo": ("#2a9d8f", "3. Contenido + Grafo de Actores 2-Hop", "--"),
        "Baseline_Popularidad": ("#ff9f1c", "2. Baseline Popularidad Global", "-."),
        "Baseline_Solo_Generos": ("#6c757d", "1. Baseline Solo Géneros", ":"),
    }
    out = {"k_grid": k_grid, "n_users": len(valid_sessions), "pool_titles": len(df_eval), "models": {}}
    for m_name, (col, lbl, ls) in styles.items():
        r_arr = np.array(ranks_map[m_name], dtype=np.float64)
        map_pr_auc = float(np.mean(1.0 / r_arr))
        rec_c = [round(float(np.mean(r_arr <= k)) * 100.0, 2) for k in k_grid]
        prec_c = [round(float(np.mean(r_arr <= k) / k) * 100.0, 3) for k in k_grid]
        out["models"][m_name] = {
            "map_pr_auc": round(map_pr_auc, 5),
            "recall_at_10_pct": rec_c[k_grid.index(10)],
            "recall_at_50_pct": rec_c[k_grid.index(50)],
            "recall_at_100_pct": rec_c[k_grid.index(100)],
        }
        ax.plot(rec_c, prec_c, color=col, linestyle=ls, linewidth=2.3, marker="o", markersize=4, label=f"{lbl} | MAP (PR-AUC)={map_pr_auc:.4f}")

    ax.set_title("Curva Precision-Recall (@ K=1..100) del Recomendador de Películas (400 Usuarios MovieLens)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall@K (% de Favoritos Ocultos Recuperados)")
    ax.set_ylabel("Precision@K (% de Aciertos en el Top-K)")
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "9_curva_pr_auc_recomendador_usuarios.png")
    plt.close(fig)
    return out


# ==============================================================================
# ORQUESTACIÓN PRINCIPAL DE LAS 4 ETAPAS METODOLÓGICAS
# ==============================================================================

def run_investment_ml_pipeline() -> dict:
    t0 = time.time()
    print("=" * 80)
    print("PIPELINE ML SENIOR: MODELO 1 (ÉXITO) + MODELO 2 (INTERNACIONALIZACIÓN) + PAÍSES")
    print("=" * 80)

    df_raw, archive_records, market_lookup = load_raw_modeling_corpus()

    # Verificar que NINGUNA columna prohibida post-estreno entre a la matriz X
    raw_feature_cols = [
        "tconst", "primaryTitle", "titleType", "startYear", "runtimeMinutes",
        "genres", "primary_genre", "secondary_genre", "domestic_region",
        "actors_str", "directors_str"
    ]
    assert set(raw_feature_cols).isdisjoint(set(POST_RELEASE_FORBIDDEN_COLUMNS)), "Fuga detectada en columnas!"

    # ==========================================================================
    # ETAPA 1: SPLIT ESTRATIFICADO 70% TRAIN / 15% VALIDATION / 15% TEST
    #          ANTES DE APLICAR CUALQUIER TRANSFORMACIÓN
    # ==========================================================================
    joint_strat = df_raw["y_success"].values * 2 + df_raw["y_intl"].values

    idx_all = np.arange(len(df_raw))
    idx_train, idx_temp = train_test_split(
        idx_all, test_size=0.30, stratify=joint_strat, random_state=42
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, stratify=joint_strat[idx_temp], random_state=42
    )

    df_train_full = df_raw.iloc[idx_train].reset_index(drop=True)
    df_val_full = df_raw.iloc[idx_val].reset_index(drop=True)
    df_test_full = df_raw.iloc[idx_test].reset_index(drop=True)

    # X_train incluye únicamente las etiquetas internas de Train para el acumulador ex-ante (< startYear)
    X_train = df_train_full[raw_feature_cols].copy()
    X_train["train_only_y_succ"] = df_train_full["y_success"].values
    X_train["train_only_y_intl"] = df_train_full["y_intl"].values

    X_val = df_val_full[raw_feature_cols].copy()
    X_test = df_test_full[raw_feature_cols].copy()

    y1_train, y1_val, y1_test = df_train_full["y_success"].values, df_val_full["y_success"].values, df_test_full["y_success"].values
    y2_train, y2_val, y2_test = df_train_full["y_intl"].values, df_val_full["y_intl"].values, df_test_full["y_intl"].values

    print(
        f"[Etapa 1] Split Estratificado Sin Fuga completado sobre {len(df_raw):,} obras:\n"
        f"  -> Train (70%):      {len(X_train):,} filas | Éxito={y1_train.mean()*100:.2f}% | Internacional={y2_train.mean()*100:.2f}%\n"
        f"  -> Validation (15%): {len(X_val):,} filas | Éxito={y1_val.mean()*100:.2f}% | Internacional={y2_val.mean()*100:.2f}%\n"
        f"  -> Test (15%):       {len(X_test):,} filas | Éxito={y1_test.mean()*100:.2f}% | Internacional={y2_test.mean()*100:.2f}%"
    )

    # ==========================================================================
    # ETAPA 2: DETECCIÓN Y TRATAMIENTO DE OUTLIERS (SOLO EN TRAIN) + VERIFICACIÓN EN VALIDATION
    # ==========================================================================
    print("\n[Etapa 2] Analizando outliers (IQR y Z-Score) exclusivamente sobre Train (70%)...")
    outlier_diagnostics = analyze_outliers_on_train_only(X_train, archive_records, market_lookup)

    # Verificación empírica en Validation: Pipeline SIN tratar outliers vs. Pipeline CON tratamiento diferenciado
    pipe_raw_lr = Pipeline([
        ("prep", build_preprocessing_pipeline(archive_records, market_lookup, treat_outliers=False, scale_for_linear=True)),
        ("clf", LogisticRegression(C=0.6, max_iter=600, random_state=42)),
    ])
    pipe_clean_lr = Pipeline([
        ("prep", build_preprocessing_pipeline(archive_records, market_lookup, treat_outliers=True, scale_for_linear=True)),
        ("clf", LogisticRegression(C=0.6, max_iter=600, random_state=42)),
    ])
    pipe_raw_lr.fit(X_train, y1_train)
    pipe_clean_lr.fit(X_train, y1_train)

    p_val_raw = pipe_raw_lr.predict_proba(X_val)[:, 1]
    p_val_clean = pipe_clean_lr.predict_proba(X_val)[:, 1]
    outlier_impact_val = {
        "without_outlier_treatment": _evaluate_predictions(y1_val, p_val_raw, _compute_optimal_threshold(y1_val, p_val_raw)),
        "with_outlier_treatment": _evaluate_predictions(y1_val, p_val_clean, _compute_optimal_threshold(y1_val, p_val_clean)),
    }
    print(
        f"  -> Impacto verificado en Validation (Regresión Logística - Modelo 1):\n"
        f"     SIN tratar outliers: PR-AUC={outlier_impact_val['without_outlier_treatment']['pr_auc']:.4f} | Log-Loss={outlier_impact_val['without_outlier_treatment']['log_loss']:.4f}\n"
        f"     CON tratamiento IQR+log1p+RobustScaler: PR-AUC={outlier_impact_val['with_outlier_treatment']['pr_auc']:.4f} | Log-Loss={outlier_impact_val['with_outlier_treatment']['log_loss']:.4f}"
    )

    # ==========================================================================
    # ETAPA 3: ENTRENAMIENTO Y COMPARACIÓN DE LAS FAMILIAS DE MODELOS EN VALIDATION
    # ==========================================================================
    print("\n[Etapa 3] Entrenando 5 modelos (LogReg, DecisionTree, RandomForest, XGBoost, LightGBM) para Modelo 1 y Modelo 2...")

    # Pre-ajustar los dos preprocesadores (lineal con escalado y arbóreo) EXCLUSIVAMENTE en X_train
    # y encapsular cada modelo en su objeto `Pipeline(steps=[('preprocessor', ...), ('classifier', ...)])` completo.
    val_results = {"model_1_success": {}, "model_2_internationalization": {}}
    val_curves = {"model_1_success": {}, "model_2_internationalization": {}}
    fitted_pipelines = {"model_1_success": {}, "model_2_internationalization": {}}
    optimal_thresholds = {"model_1_success": {}, "model_2_internationalization": {}}

    for task_key, y_tr, y_va, task_label in [
        ("model_1_success", y1_train, y1_val, "Modelo 1 (Predicción de Éxito)"),
        ("model_2_internationalization", y2_train, y2_val, "Modelo 2 (Predicción de Internacionalización)"),
    ]:
        print(f"  -> Evaluando familias en Validation para {task_label}...")
        candidates = build_candidate_models(random_state=42)
        for m_name, (needs_scaling, estimator) in candidates.items():
            full_pipe = Pipeline([
                ("preprocessor", build_preprocessing_pipeline(
                    archive_records=archive_records,
                    market_lookup=market_lookup,
                    treat_outliers=True,
                    scale_for_linear=needs_scaling,
                )),
                ("classifier", estimator),
            ])
            # Ajuste EXCLUSIVO sobre Train (70%)
            full_pipe.fit(X_train, y_tr)

            # Umbral F1 seleccionado usando Validation (sin tocar jamás Test!)
            val_probs = full_pipe.predict_proba(X_val)[:, 1]
            opt_thr = _compute_optimal_threshold(y_va, val_probs)
            metrics_va = _evaluate_predictions(y_va, val_probs, opt_thr)

            val_results[task_key][m_name] = metrics_va
            val_curves[task_key][m_name] = val_probs
            fitted_pipelines[task_key][m_name] = full_pipe
            optimal_thresholds[task_key][m_name] = opt_thr
            print(
                f"     {m_name:<32} | PR-AUC={metrics_va['pr_auc']:.4f} | ROC-AUC={metrics_va['roc_auc']:.4f} "
                f"| F1={metrics_va['f1_score']:.4f} | LogLoss={metrics_va['log_loss']:.4f}"
            )

    # Gráfico 5: Barras Agrupadas por Métrica en Validation (Modelo 1 y Modelo 2)
    fig_bars, (ax_b1, ax_b2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)
    metric_keys = ["roc_auc", "pr_auc", "f1_score", "precision", "recall"]
    metric_labels = ["ROC-AUC", "PR-AUC", "F1-Score", "Precision", "Recall"]

    for ax_b, task_key, title_b in [
        (ax_b1, "model_1_success", "A. Comparación de Familias en Validation — Modelo 1 (Éxito)"),
        (ax_b2, "model_2_internationalization", "B. Comparación de Familias en Validation — Modelo 2 (Internacionalización)"),
    ]:
        rows_plot = []
        for m_name, m_dict in val_results[task_key].items():
            short_m = m_name.split(". ")[1].split(" (")[0]
            for mk, ml in zip(metric_keys, metric_labels):
                rows_plot.append({"Modelo": short_m, "Métrica": ml, "Valor": m_dict[mk]})
        df_plot = pd.DataFrame(rows_plot)
        sns.barplot(
            data=df_plot, x="Métrica", y="Valor", hue="Modelo",
            palette=["#ff9f1c", "#adb5bd", "#2a9d8f", "#457b9d", "#E50914"],
            edgecolor="black", linewidth=0.6, ax=ax_b
        )
        ax_b.set_title(title_b, fontsize=11.5, fontweight="bold")
        ax_b.set_ylim(0.0, 1.0)
        ax_b.set_ylabel("Puntaje en Validation (15%)")
        ax_b.legend(loc="lower right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig_bars.savefig(FIGURES_DIR / "5_comparacion_modelos_barras_metricas.png")
    plt.close(fig_bars)

    # Gráfico 6: Curvas ROC y Precision-Recall Superpuestas en Validation (Panel 2x2)
    fig_curves, axes_c = plt.subplots(2, 2, figsize=(14.8, 11.2), dpi=300)
    model_colors = {
        "1. Logistic Regression (L2)": ("#ff9f1c", "-."),
        "2. Decision Tree (CART)": ("#8d99ae", ":"),
        "3. Random Forest (Bagging)": ("#2a9d8f", "--"),
        "4. XGBoost (Gradient Boosting)": ("#1d3557", "--"),
        "5. LightGBM (Leaf-Wise GBDT)": ("#E50914", "-"),
    }

    for row_i, (task_key, y_va, t_title) in enumerate([
        ("model_1_success", y1_val, "Modelo 1: Predicción de Éxito"),
        ("model_2_internationalization", y2_val, "Modelo 2: Predicción de Internacionalización"),
    ]):
        ax_roc = axes_c[row_i, 0]
        ax_pr = axes_c[row_i, 1]
        base_prev = float(np.mean(y_va))

        for m_name, probs_va in val_curves[task_key].items():
            col_c, ls_c = model_colors[m_name]
            lw_c = 2.6 if ("LightGBM" in m_name or "XGBoost" in m_name) else 1.8
            fpr, tpr, _ = roc_curve(y_va, probs_va)
            prec_c, rec_c, _ = precision_recall_curve(y_va, probs_va)
            m_info = val_results[task_key][m_name]
            short_n = m_name.split(". ")[1]

            ax_roc.plot(fpr, tpr, color=col_c, linestyle=ls_c, linewidth=lw_c, label=f"{short_n} (AUC={m_info['roc_auc']:.4f})")
            ax_pr.plot(rec_c, prec_c, color=col_c, linestyle=ls_c, linewidth=lw_c, label=f"{short_n} (PR-AUC={m_info['pr_auc']:.4f})")

        ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Azar (0.5000)")
        ax_roc.set_title(f"Curvas ROC Superpuestas (Validation) — {t_title}", fontsize=11.5, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate (1 - Especificidad)")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.legend(loc="lower right", frameon=True, fontsize=8.5)

        ax_pr.axhline(base_prev, color="black", linestyle=":", linewidth=1.2, label=f"Prevalencia Base ({base_prev:.4f})")
        ax_pr.set_title(f"Curvas Precision-Recall Superpuestas (Validation) — {t_title}", fontsize=11.5, fontweight="bold")
        ax_pr.set_xlabel("Recall (Sensibilidad)")
        ax_pr.set_ylabel("Precision (Valor Predictivo Positivo)")
        ax_pr.set_xlim(0.0, 1.0)
        ax_pr.set_ylim(0.0, 1.02)
        ax_pr.legend(loc="upper right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig_curves.savefig(FIGURES_DIR / "6_curvas_roc_y_pr_validation.png")
    plt.close(fig_curves)

    # ==========================================================================
    # ETAPA 4: SELECCIÓN FINAL EN VALIDATION Y EVALUACIÓN ÚNICA SOBRE TEST (15%)
    # ==========================================================================
    champ1_name = max(val_results["model_1_success"].items(), key=lambda kv: (kv[1]["pr_auc"], -kv[1]["log_loss"]))[0]
    champ2_name = max(val_results["model_2_internationalization"].items(), key=lambda kv: (kv[1]["pr_auc"], -kv[1]["log_loss"]))[0]

    champ1_pipe = fitted_pipelines["model_1_success"][champ1_name]
    champ2_pipe = fitted_pipelines["model_2_internationalization"][champ2_name]
    thr1_val = optimal_thresholds["model_1_success"][champ1_name]
    thr2_val = optimal_thresholds["model_2_internationalization"][champ2_name]

    print(f"\n[Etapa 4] Campeones seleccionados por PR-AUC en Validation:")
    print(f"  -> Campeón Modelo 1 (Éxito):                {champ1_name} (umbral Val = {thr1_val:.3f})")
    print(f"  -> Campeón Modelo 2 (Internacionalización): {champ2_name} (umbral Val = {thr2_val:.3f})")
    print("  -> Ejecutando EVALUACIÓN ÚNICA sobre el conjunto reservado Test (15%)...")

    test_probs_m1 = champ1_pipe.predict_proba(X_test)[:, 1]
    test_probs_m2 = champ2_pipe.predict_proba(X_test)[:, 1]

    test_metrics_m1 = _evaluate_predictions(y1_test, test_probs_m1, thr1_val)
    test_metrics_m2 = _evaluate_predictions(y2_test, test_probs_m2, thr2_val)

    cm_m1 = confusion_matrix(y1_test, (test_probs_m1 >= thr1_val).astype(int))
    cm_m2 = confusion_matrix(y2_test, (test_probs_m2 >= thr2_val).astype(int))

    print(f"  -> TEST FINAL Modelo 1 ({champ1_name}): PR-AUC={test_metrics_m1['pr_auc']:.4f} | ROC-AUC={test_metrics_m1['roc_auc']:.4f} | F1={test_metrics_m1['f1_score']:.4f} | LogLoss={test_metrics_m1['log_loss']:.4f}")
    print(f"  -> TEST FINAL Modelo 2 ({champ2_name}): PR-AUC={test_metrics_m2['pr_auc']:.4f} | ROC-AUC={test_metrics_m2['roc_auc']:.4f} | F1={test_metrics_m2['f1_score']:.4f} | LogLoss={test_metrics_m2['log_loss']:.4f}")

    # Extraer Importancia de Variables de ambos modelos campeones
    def _extract_top_features(pipe_obj: Pipeline, top_n: int = 12) -> list[dict]:
        prep = pipe_obj.named_steps["preprocessor"].named_steps["column_prep"]
        clf = pipe_obj.named_steps["classifier"]
        try:
            fnames = [n.split("__")[-1] for n in prep.get_feature_names_out()]
            if hasattr(clf, "feature_importances_"):
                imps = np.asarray(clf.feature_importances_, dtype=float)
                imps = imps / max(1e-8, imps.sum())
                pairs = sorted(zip(fnames, imps), key=lambda x: x[1], reverse=True)[:top_n]
                return [{"feature": k, "importance_share": round(float(v), 4)} for k, v in pairs]
        except Exception:
            pass
        return []

    top_feats_m1 = _extract_top_features(champ1_pipe, 12)
    top_feats_m2 = _extract_top_features(champ2_pipe, 12)

    # Gráfico 7: Matrices de Confusión y Curvas de Calibración en Test (Panel 2x2)
    fig_test, axes_t = plt.subplots(2, 2, figsize=(14.2, 10.8), dpi=300)

    sns.heatmap(
        cm_m1, annot=True, fmt=",d", cmap="Reds", cbar=False, ax=axes_t[0, 0],
        xticklabels=["Pred: No Éxito (0)", "Pred: Éxito (1)"],
        yticklabels=["Real: No Éxito (0)", "Real: Éxito (1)"],
        annot_kws={"size": 12, "weight": "bold"},
    )
    axes_t[0, 0].set_title(f"A. Matriz de Confusión en Test (15%) — Modelo 1 Éxito\n({champ1_name.split('. ')[1]}, τ={thr1_val:.3f})", fontsize=11, fontweight="bold")

    sns.heatmap(
        cm_m2, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axes_t[0, 1],
        xticklabels=["Pred: Local (0)", "Pred: Internacional (1)"],
        yticklabels=["Real: Local (0)", "Real: Internacional (1)"],
        annot_kws={"size": 12, "weight": "bold"},
    )
    axes_t[0, 1].set_title(f"B. Matriz de Confusión en Test (15%) — Modelo 2 Internacionalización\n({champ2_name.split('. ')[1]}, τ={thr2_val:.3f})", fontsize=11, fontweight="bold")

    # Curvas de Calibración en Test
    prob_true_1, prob_pred_1 = calibration_curve(y1_test, test_probs_m1, n_bins=10, strategy="quantile")
    prob_true_2, prob_pred_2 = calibration_curve(y2_test, test_probs_m2, n_bins=10, strategy="quantile")

    axes_t[1, 0].plot([0, 1], [0, 1], "k--", linewidth=1.3, label="Calibración Ideal Perfecta")
    axes_t[1, 0].plot(prob_pred_1, prob_true_1, "o-", color="#E50914", linewidth=2.5, label=f"Modelo 1 en Test (Brier={test_metrics_m1['brier_score']:.4f})")
    axes_t[1, 0].plot(prob_pred_2, prob_true_2, "s-", color="#1d3557", linewidth=2.5, label=f"Modelo 2 en Test (Brier={test_metrics_m2['brier_score']:.4f})")
    axes_t[1, 0].set_title("C. Curvas de Calibración en Test (Predicción vs. Realidad Empírica)", fontsize=11, fontweight="bold")
    axes_t[1, 0].set_xlabel("Probabilidad Media Predicha por el Modelo")
    axes_t[1, 0].set_ylabel("Frecuencia Real Observada en Test (15%)")
    axes_t[1, 0].legend(loc="upper left", frameon=True, fontsize=9.5)

    # Curvas Precision-Recall Finales en Test
    p1_te, r1_te, _ = precision_recall_curve(y1_test, test_probs_m1)
    p2_te, r2_te, _ = precision_recall_curve(y2_test, test_probs_m2)
    axes_t[1, 1].plot(r1_te, p1_te, color="#E50914", linewidth=2.6, label=f"Modelo 1 Éxito en Test (PR-AUC={test_metrics_m1['pr_auc']:.4f} vs Base {y1_test.mean():.3f})")
    axes_t[1, 1].plot(r2_te, p2_te, color="#1d3557", linewidth=2.6, label=f"Modelo 2 Internacional en Test (PR-AUC={test_metrics_m2['pr_auc']:.4f} vs Base {y2_test.mean():.3f})")
    axes_t[1, 1].axhline(float(y1_test.mean()), color="#E50914", linestyle=":", alpha=0.6)
    axes_t[1, 1].axhline(float(y2_test.mean()), color="#1d3557", linestyle=":", alpha=0.6)
    axes_t[1, 1].set_title("D. Curvas Precision-Recall Finales sobre Test Reservado (15%)", fontsize=11, fontweight="bold")
    axes_t[1, 1].set_xlabel("Recall en Test")
    axes_t[1, 1].set_ylabel("Precision en Test")
    axes_t[1, 1].legend(loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()
    fig_test.savefig(FIGURES_DIR / "7_matrices_confusion_y_calibracion_test.png")
    plt.close(fig_test)

    # ==========================================================================
    # MOTOR 3: SISTEMA DE RECOMENDACIÓN DE INVERSIÓN POR PAÍS Y CONTRASTE EN TEST
    # ==========================================================================
    print("\n[Motor 3] Combinando P(Éxito) * P(Internacionalización) + Variables de Mercado en Test (15%)...")
    df_eval_countries = df_test_full.copy()
    df_eval_countries["pred_p_success"] = test_probs_m1
    df_eval_countries["pred_p_intl"] = test_probs_m2
    # Puntaje conjunto esperado de éxito internacional a nivel película: E[Hit Internacional_i] = P_1(i) * P_2(i)
    df_eval_countries["pred_joint_intl_hit"] = df_eval_countries["pred_p_success"] * df_eval_countries["pred_p_intl"]
    df_eval_countries["actual_joint_intl_hit"] = ((df_eval_countries["y_success"] == 1) & (df_eval_countries["y_intl"] == 1)).astype(np.int32)

    cost_map = market_lookup["cost_map"]
    bias_map = market_lookup["bias_map"]
    inet_map = market_lookup["inet_map"]

    country_ranking_rows = []
    # Evaluar hubs internacionales no anglosajones con muestra representativa en Test (>= 18 títulos en el 15% Test)
    for c_code, grp in df_eval_countries.groupby("domestic_region"):
        if c_code in ("US", "GB", "UNKNOWN") or len(grp) < 18:
            continue

        joint_probs = np.sort(grp["pred_joint_intl_hit"].values)[::-1]
        top_k_slate = max(5, int(math.ceil(len(joint_probs) * 0.30)))
        top_slate_expected = float(np.mean(joint_probs[:top_k_slate]))
        mean_joint_prob = float(np.mean(joint_probs))
        std_risk = float(np.std(joint_probs[:top_k_slate]))

        # Retorno esperado ajustado por riesgo (media - penalización por dispersión) + variables estructurales del mercado
        risk_adj_prob = max(0.01, top_slate_expected - 0.15 * std_risk)
        unit_cost_m = float(cost_map.get(c_code, 6.0 if c_code in ("JP", "FR", "DE", "KR", "ES", "IT") else 3.5))
        cap_efficiency_factor = math.log1p(22.0 / max(1.2, unit_cost_m)) / math.log1p(22.0 / 3.5)
        bias_factor = float(bias_map.get(c_code, 1.08))
        market_scale_factor = min(1.20, max(0.85, math.log10(10.0 + float(inet_map.get(c_code, 20.0))) / 2.0))
        reg_factor = 0.0 if c_code in RESTRICTED_SVOD_MARKETS else 1.0

        raw_inv_index = risk_adj_prob * (0.65 + 0.35 * cap_efficiency_factor) * bias_factor * market_scale_factor * reg_factor * 260.0
        investment_score = round(min(98.5, raw_inv_index), 2)

        # Métricas REALES observadas en el conjunto Test reservado para auditar predicción vs. realidad
        real_top_slate_df = grp.sort_values(by="pred_joint_intl_hit", ascending=False).head(top_k_slate)
        real_joint_rate_all = float(grp["actual_joint_intl_hit"].mean()) * 100.0
        real_joint_rate_selected = float(real_top_slate_df["actual_joint_intl_hit"].mean()) * 100.0
        real_succ_rate_all = float(grp["y_success"].mean()) * 100.0
        real_intl_rate_all = float(grp["y_intl"].mean()) * 100.0
        real_test_top10_hours_m = float(grp["netflix_horas_vistas"].sum()) / 1e6

        country_ranking_rows.append({
            "codigo_pais": str(c_code),
            "pais": formatear_pais(str(c_code)),
            "titulos_en_test_15pct": int(len(grp)),
            "pred_p_exito_media_pct": round(float(grp["pred_p_success"].mean()) * 100.0, 2),
            "pred_p_intl_media_pct": round(float(grp["pred_p_intl"].mean()) * 100.0, 2),
            "pred_exito_intl_conjunto_pct": round(mean_joint_prob * 100.0, 2),
            "pred_top30_slate_conjunto_pct": round(top_slate_expected * 100.0, 2),
            "costo_mediano_usd2024_m": round(unit_cost_m, 2),
            "ml_investment_recommendation_score": investment_score,
            "real_test_exito_pct": round(real_succ_rate_all, 2),
            "real_test_intl_pct": round(real_intl_rate_all, 2),
            "real_test_exito_intl_conjunto_pct": round(real_joint_rate_all, 2),
            "real_test_top30_seleccionado_exito_intl_pct": round(real_joint_rate_selected, 2),
            "real_test_horas_netflix_top10_m": round(real_test_top10_hours_m, 1),
            "restringido_svod": c_code in RESTRICTED_SVOD_MARKETS,
        })

    df_country_rank = pd.DataFrame(country_ranking_rows).sort_values(
        by="ml_investment_recommendation_score", ascending=False
    ).reset_index(drop=True)
    df_country_rank["ranking_ml"] = np.arange(1, len(df_country_rank) + 1)

    df_open_countries = df_country_rank[~df_country_rank["restringido_svod"]].copy()
    spearman_pred_vs_real = round(
        float(
            df_open_countries["pred_exito_intl_conjunto_pct"].corr(
                df_open_countries["real_test_exito_intl_conjunto_pct"], method="spearman"
            )
        ),
        3,
    )

    df_country_rank.to_parquet(
        PARQUET_DIR / "country_ml_greenlight_scores.parquet", engine="pyarrow", compression="snappy", index=False
    )

    # Gráfico 8: Contraste Visual entre Países Recomendados por el Sistema y Casos Reales del Test Set
    top12_open = df_open_countries.head(12).iloc[::-1]
    fig_real, (ax_r1, ax_r2) = plt.subplots(1, 2, figsize=(15.2, 6.4), dpi=300)

    y_pos = np.arange(len(top12_open))
    bar_h = 0.37
    ax_r1.barh(
        y_pos + bar_h / 2, top12_open["pred_top30_slate_conjunto_pct"], height=bar_h,
        color="#E50914", edgecolor="black", label="Predicción Ex-Ante Modelo Dual (Top 30% Cartera)"
    )
    ax_r1.barh(
        y_pos - bar_h / 2, top12_open["real_test_top30_seleccionado_exito_intl_pct"], height=bar_h,
        color="#2a9d8f", edgecolor="black", label="Realidad Observada en Test Reservado (15%)"
    )
    ax_r1.set_yticks(y_pos)
    ax_r1.set_yticklabels(top12_open["pais"], fontsize=9.5, fontweight="bold")
    ax_r1.set_xlabel("% de Películas con Éxito + Internacionalización Conjunta")
    ax_r1.set_title("A. Top 12 Países Recomendados: Predicción ML vs. Realidad en Test", fontsize=11.5, fontweight="bold")
    ax_r1.legend(loc="lower right", frameon=True, fontsize=8.8)

    ax_r2.scatter(
        df_open_countries["pred_exito_intl_conjunto_pct"],
        df_open_countries["real_test_exito_intl_conjunto_pct"],
        s=np.maximum(55, df_open_countries["ml_investment_recommendation_score"] * 2.2),
        c=df_open_countries["ml_investment_recommendation_score"],
        cmap="Reds", edgecolors="black", alpha=0.88
    )
    max_lim = max(
        float(df_open_countries["pred_exito_intl_conjunto_pct"].max()),
        float(df_open_countries["real_test_exito_intl_conjunto_pct"].max())
    ) * 1.12
    ax_r2.plot([0, max_lim], [0, max_lim], "k--", linewidth=1.2, label="Identidad Perfecta (Predicción = Realidad)")
    for _, r_c in df_open_countries.head(10).iterrows():
        ax_r2.annotate(
            r_c["codigo_pais"],
            (r_c["pred_exito_intl_conjunto_pct"], r_c["real_test_exito_intl_conjunto_pct"]),
            xytext=(4, 4), textcoords="offset points", fontsize=8.5, fontweight="bold"
        )
    ax_r2.set_title(f"B. Coherencia País Predicho vs. Real en Test (Spearman ρ = {spearman_pred_vs_real})", fontsize=11.5, fontweight="bold")
    ax_r2.set_xlabel("Tasa Conjunta Predicha por Modelo 1 × Modelo 2 (%)")
    ax_r2.set_ylabel("Tasa Conjunta Real Observada en Test Reservado (%)")
    ax_r2.legend(loc="upper left", frameon=True, fontsize=9)

    plt.tight_layout()
    fig_real.savefig(FIGURES_DIR / "8_contraste_inversion_paises_test_vs_realidad.png")
    plt.close(fig_real)

    # Curva PR-AUC adicional del recomendador de películas a usuarios (MovieLens)
    rec_pr_auc = compute_recommender_pr_auc_summary()

    # ==========================================================================
    # ABLACIÓN ANTI-OVERFITTING: PAÍS ANONIMIZADO (COUNTRY-BLIND) VS. CON ID PAÍS
    # ==========================================================================
    print("\n[Ablación Anti-Overfitting] Evaluando País Anonimizado (Country-Blind) vs. Con ID de País...")
    pipe_with_id = Pipeline([
        ("preprocessor", build_preprocessing_pipeline(archive_records, market_lookup, treat_outliers=True, scale_for_linear=False, anonymize_country=False)),
        ("classifier", LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=31, min_child_samples=30, verbose=-1, random_state=42)),
    ])
    pipe_anon = Pipeline([
        ("preprocessor", build_preprocessing_pipeline(archive_records, market_lookup, treat_outliers=True, scale_for_linear=False, anonymize_country=True)),
        ("classifier", LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=31, min_child_samples=30, verbose=-1, random_state=42)),
    ])
    pipe_with_id.fit(X_train, y1_train)
    pipe_anon.fit(X_train, y1_train)

    tr_pr_id = float(average_precision_score(y1_train, pipe_with_id.predict_proba(X_train)[:, 1]))
    va_pr_id = float(average_precision_score(y1_val, pipe_with_id.predict_proba(X_val)[:, 1]))
    tr_pr_an = float(average_precision_score(y1_train, pipe_anon.predict_proba(X_train)[:, 1]))
    va_pr_an = float(average_precision_score(y1_val, pipe_anon.predict_proba(X_val)[:, 1]))

    # Evaluación Leave-Countries-Out (GroupKFold por país: prediciendo sobre países NUNCA VISTOS en Train)
    gkf = GroupKFold(n_splits=5)
    groups_c = df_train_full["domestic_region"].values
    unseen_c_probs_id = np.zeros(len(df_train_full), dtype=np.float64)
    unseen_c_probs_an = np.zeros(len(df_train_full), dtype=np.float64)
    for g_tr, g_te in gkf.split(X_train, y1_train, groups=groups_c):
        X_gtr = X_train.iloc[g_tr].copy()
        X_gte = X_train.iloc[g_te].drop(columns=["train_only_y_succ", "train_only_y_intl"]).copy()
        y_gtr = y1_train[g_tr]

        p_id = Pipeline([
            ("prep", build_preprocessing_pipeline(archive_records, market_lookup, treat_outliers=True, scale_for_linear=False, anonymize_country=False)),
            ("clf", LGBMClassifier(n_estimators=160, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=42)),
        ])
        p_an = Pipeline([
            ("prep", build_preprocessing_pipeline(archive_records, market_lookup, treat_outliers=True, scale_for_linear=False, anonymize_country=True)),
            ("clf", LGBMClassifier(n_estimators=160, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=42)),
        ])
        p_id.fit(X_gtr, y_gtr)
        p_an.fit(X_gtr, y_gtr)
        unseen_c_probs_id[g_te] = p_id.predict_proba(X_gte)[:, 1]
        unseen_c_probs_an[g_te] = p_an.predict_proba(X_gte)[:, 1]

    country_anonymization_ablation = {
        "explicit_country_id_model": {
            "train_pr_auc": round(tr_pr_id, 4),
            "val_pr_auc": round(va_pr_id, 4),
            "overfitting_gap_pr_auc": round(tr_pr_id - va_pr_id, 4),
            "unseen_countries_groupkfold_pr_auc": round(float(average_precision_score(y1_train, unseen_c_probs_id)), 4),
            "unseen_countries_groupkfold_logloss": round(float(log_loss(y1_train, np.clip(unseen_c_probs_id, 1e-6, 1 - 1e-6))), 4),
        },
        "anonymized_country_blind_model": {
            "train_pr_auc": round(tr_pr_an, 4),
            "val_pr_auc": round(va_pr_an, 4),
            "overfitting_gap_pr_auc": round(tr_pr_an - va_pr_an, 4),
            "unseen_countries_groupkfold_pr_auc": round(float(average_precision_score(y1_train, unseen_c_probs_an)), 4),
            "unseen_countries_groupkfold_logloss": round(float(log_loss(y1_train, np.clip(unseen_c_probs_an, 1e-6, 1 - 1e-6))), 4),
        },
    }
    print("  -> Ablación País Anonimizado:", json.dumps(country_anonymization_ablation, indent=2))

    # Sub-muestrear curvas para gráficos interactivos Plotly en la interfaz web (65 puntos limpios por curva)
    def _downsample_xy(x_arr: np.ndarray, y_arr: np.ndarray, n_pts: int = 65) -> dict:
        if len(x_arr) <= n_pts:
            idxs = np.arange(len(x_arr))
        else:
            idxs = np.unique(np.linspace(0, len(x_arr) - 1, n_pts).astype(int))
        return {
            "x": [round(float(v), 4) for v in x_arr[idxs]],
            "y": [round(float(v), 4) for v in y_arr[idxs]],
        }

    interactive_curves = {
        "validation_roc": {"model_1_success": {}, "model_2_internationalization": {}},
        "validation_pr": {"model_1_success": {}, "model_2_internationalization": {}},
        "test_calibration": {
            "model_1_success": {"pred": [round(float(v), 4) for v in prob_pred_1], "real": [round(float(v), 4) for v in prob_true_1]},
            "model_2_internationalization": {"pred": [round(float(v), 4) for v in prob_pred_2], "real": [round(float(v), 4) for v in prob_true_2]},
        },
        "test_pr": {
            "model_1_success": _downsample_xy(r1_te, p1_te, 75),
            "model_2_internationalization": _downsample_xy(r2_te, p2_te, 75),
        },
    }
    for task_key, y_va in [("model_1_success", y1_val), ("model_2_internationalization", y2_val)]:
        for m_name, probs_va in val_curves[task_key].items():
            fpr_v, tpr_v, _ = roc_curve(y_va, probs_va)
            prec_v, rec_v, _ = precision_recall_curve(y_va, probs_va)
            interactive_curves["validation_roc"][task_key][m_name] = _downsample_xy(fpr_v, tpr_v, 65)
            interactive_curves["validation_pr"][task_key][m_name] = _downsample_xy(rec_v, prec_v, 65)

    # Guardar bundle ligero (~500 KB, sin listas históricas pesadas) para el simulador en vivo web y CI (<2 ms)
    try:
        sim_bundle = {
            "champ1_name": champ1_name,
            "champ2_name": champ2_name,
            "col_prep_1": champ1_pipe.named_steps["preprocessor"].named_steps["column_prep"],
            "clf_1": champ1_pipe.named_steps["classifier"],
            "col_prep_2": champ2_pipe.named_steps["preprocessor"].named_steps["column_prep"],
            "clf_2": champ2_pipe.named_steps["classifier"],
            "cost_map": market_lookup.get("cost_map", {}),
            "bias_map": market_lookup.get("bias_map", {}),
        }
        (DATA_DIR / "ml_greenlight_simulator.pkl").write_bytes(
            pickle.dumps(sim_bundle, protocol=pickle.HIGHEST_PROTOCOL)
        )
    except Exception as e:
        print(f"  -> Aviso guardando bundle ligero de simulador ML: {e}")

    summary_payload = {
        "methodology_version": "v11.0 — Country-Blind (País Anonimizado Anti-Overfitting) Dual ML & Risk-Adjusted Country Engine",
        "country_anonymized_in_features": True,
        "forbidden_post_release_columns_dropped": POST_RELEASE_FORBIDDEN_COLUMNS,
        "stratified_split": {
            "total_corpus_2015_2023": int(len(df_raw)),
            "train_70_pct_rows": int(len(X_train)),
            "validation_15_pct_rows": int(len(X_val)),
            "test_15_pct_rows": int(len(X_test)),
            "y_success_prevalence_pct": {
                "train": round(float(y1_train.mean()) * 100.0, 2),
                "validation": round(float(y1_val.mean()) * 100.0, 2),
                "test": round(float(y1_test.mean()) * 100.0, 2),
            },
            "y_intl_prevalence_pct": {
                "train": round(float(y2_train.mean()) * 100.0, 2),
                "validation": round(float(y2_val.mean()) * 100.0, 2),
                "test": round(float(y2_test.mean()) * 100.0, 2),
            },
        },
        "stage2_outliers_train_diagnostics": outlier_diagnostics,
        "stage2_outlier_treatment_validation_ablation": outlier_impact_val,
        "country_anonymization_ablation": country_anonymization_ablation,
        "stage3_validation_comparison": val_results,
        "stage4_selected_champions": {
            "model_1_success": {
                "selected_algorithm": champ1_name,
                "validation_metrics": val_results["model_1_success"][champ1_name],
                "test_final_metrics": test_metrics_m1,
                "test_confusion_matrix": cm_m1.tolist(),
                "top_features": top_feats_m1,
            },
            "model_2_internationalization": {
                "selected_algorithm": champ2_name,
                "validation_metrics": val_results["model_2_internationalization"][champ2_name],
                "test_final_metrics": test_metrics_m2,
                "test_confusion_matrix": cm_m2.tolist(),
                "top_features": top_feats_m2,
            },
        },
        "country_investment_engine_test_contrast": {
            "spearman_predicted_vs_real_in_test": spearman_pred_vs_real,
            "top_15_recommended_countries": df_open_countries.head(15).to_dict(orient="records"),
        },
        "interactive_curves": interactive_curves,
        "user_recommender_pr_auc_movielens": rec_pr_auc,
        "generated_figures": [
            "output/figures/4_analisis_y_tratamiento_outliers_train.png",
            "output/figures/5_comparacion_modelos_barras_metricas.png",
            "output/figures/6_curvas_roc_y_pr_validation.png",
            "output/figures/7_matrices_confusion_y_calibracion_test.png",
            "output/figures/8_contraste_inversion_paises_test_vs_realidad.png",
            "output/figures/9_curva_pr_auc_recomendador_usuarios.png",
        ],
    }

    (REPORTS_DIR / "investment_ml_metrics.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n[✓] Pipeline ML Dual (Country-Blind) + Motor de Inversión por País completado en {time.time() - t0:.2f}s.")
    print(f"    Correlación de Spearman Predicción vs. Realidad en Test por País: ρ = {spearman_pred_vs_real}")
    return summary_payload


_CHAMPIONS_MEM_CACHE: dict | None = None


class _SafeModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name in globals():
            return globals()[name]
        return super().find_class(module, name)


def predict_project_live(params: dict) -> dict:
    """
    Evalúa en tiempo real (< 2 ms) un proyecto candidato ex-ante SIN usar identidad geográfica,
    empleando los dos clasificadores campeones entrenados (`Modelo 1: Éxito` y `Modelo 2: Internacionalización`),
    y simula en qué países abiertos rinde mejor dicho proyecto por eficiencia de capital.
    """
    global _CHAMPIONS_MEM_CACHE
    import io
    sim_pkl = DATA_DIR / "ml_greenlight_simulator.pkl"
    legacy_pkl = CACHE_DIR / "ml_investment_champions_v11.pkl"

    if _CHAMPIONS_MEM_CACHE is None:
        if sim_pkl.exists():
            _CHAMPIONS_MEM_CACHE = _SafeModelUnpickler(io.BytesIO(sim_pkl.read_bytes())).load()
        elif legacy_pkl.exists():
            raw_c = _SafeModelUnpickler(io.BytesIO(legacy_pkl.read_bytes())).load()
            _CHAMPIONS_MEM_CACHE = {
                "champ1_name": raw_c["champ1_name"],
                "champ2_name": raw_c["champ2_name"],
                "col_prep_1": raw_c["champ1_pipe"].named_steps["preprocessor"].named_steps["column_prep"],
                "clf_1": raw_c["champ1_pipe"].named_steps["classifier"],
                "col_prep_2": raw_c["champ2_pipe"].named_steps["preprocessor"].named_steps["column_prep"],
                "clf_2": raw_c["champ2_pipe"].named_steps["classifier"],
                "cost_map": raw_c.get("market_lookup", {}).get("cost_map", {}),
                "bias_map": raw_c.get("market_lookup", {}).get("bias_map", {}),
            }

    if _CHAMPIONS_MEM_CACHE is None:
        return {"error": "Modelos ML no inicializados en caché."}

    cost_map = _CHAMPIONS_MEM_CACHE.get("cost_map", {})
    bias_map = _CHAMPIONS_MEM_CACHE.get("bias_map", {})

    title_type = str(params.get("titleType") or "tvSeries")
    primary_genre = str(params.get("primary_genre") or "Thriller")
    secondary_genre = str(params.get("secondary_genre") or "Drama")
    runtime_min = float(params.get("runtimeMinutes") or 55.0)
    budget_m = float(params.get("budget_usd_m") or 6.0)
    dir_exp = str(params.get("director_tier") or "proven")
    cast_exp = str(params.get("cast_tier") or "proven")

    # Construir la fila transformada directamente en el espacio Country-Blind (sin nombre de país)
    dir_map = {
        "debut": (0.0, np.nan, np.nan),
        "emerging": (2.0, 0.22, 0.42),
        "proven": (6.0, 0.44, 0.65),
        "auteur_hitmaker": (14.0, 0.68, 0.84),
    }
    cast_map = {
        "newcomers": (0.0, np.nan, np.nan, 2.0),
        "local_stars": (5.0, 0.28, 0.48, 4.0),
        "proven": (12.0, 0.46, 0.68, 4.0),
        "global_stars": (28.0, 0.66, 0.86, 4.0),
    }
    d_n, d_sr, d_ir = dir_map.get(dir_exp, dir_map["proven"])
    a_n, a_sr, a_ir, a_cnt = cast_map.get(cast_exp, cast_map["proven"])

    genres_combined = f"{primary_genre},{secondary_genre}" if secondary_genre and secondary_genre != "None" else primary_genre
    genre_flags = {f"g_{g.lower().replace('-', '_')}": (1.0 if g.lower() in genres_combined.lower() else 0.0) for g in TOP_GENRES_FLAGS}

    df_feat = pd.DataFrame([{
        "runtimeMinutes": runtime_min,
        "est_budget_usd2024_m": budget_m,
        "dir_prior_titles": d_n,
        "cast_prior_max_titles": a_n,
        "country_prior_volume": 0.0,
        "country_internet_users_m": 25.0,
        "dir_prior_succ_rate": d_sr,
        "dir_prior_intl_rate": d_ir,
        "cast_prior_succ_rate": a_sr,
        "cast_prior_intl_rate": a_ir,
        "country_prior_succ_rate": np.nan,
        "country_prior_intl_rate": np.nan,
        "country_genre_prior_succ_rate": 0.24,
        "country_genre_prior_intl_rate": 0.48,
        "startYear": 2024.0,
        "cast_listed_count": a_cnt,
        "genre_count": 2.0 if (secondary_genre and secondary_genre != "None") else 1.0,
        "is_non_anglo": 1.0,
        "is_restricted_svod": 0.0,
        "domestic_region": "ANON",
        "primary_genre": primary_genre,
        "secondary_genre": secondary_genre if secondary_genre != "None" else np.nan,
        "titleType": title_type,
        **genre_flags,
    }])

    # Ejecutar únicamente `column_prep` + `classifier` (ya estamos en el espacio de features Country-Blind)
    X_1 = _CHAMPIONS_MEM_CACHE["col_prep_1"].transform(df_feat)
    X_2 = _CHAMPIONS_MEM_CACHE["col_prep_2"].transform(df_feat)

    p_succ = float(_CHAMPIONS_MEM_CACHE["clf_1"].predict_proba(X_1)[0, 1])
    p_intl = float(_CHAMPIONS_MEM_CACHE["clf_2"].predict_proba(X_2)[0, 1])
    p_joint = p_succ * p_intl

    # Rankear en qué países abiertos rinde mejor producir este guion dado el presupuesto disponible
    candidate_hubs = ["KR", "IN", "AR", "ES", "TR", "JP", "PL", "DK", "MX", "BR", "RO", "CO"]
    best_hubs = []
    for c_code in candidate_hubs:
        c_cost = float(cost_map.get(c_code, 5.0))
        b_mult = float(bias_map.get(c_code, 1.10))
        # Cuántas producciones similares o capítulos financia un bloque de USD 20M en ese país
        n_units_per_20m = round(20.0 / max(1.5, c_cost), 1)
        expected_hits_per_20m = round(n_units_per_20m * p_joint * b_mult, 2)
        best_hubs.append({
            "codigo_pais": c_code,
            "pais": formatear_pais(c_code),
            "costo_local_usd_m": round(c_cost, 2),
            "unidades_por_20m_usd": n_units_per_20m,
            "exitos_internacionales_esperados_por_20m": expected_hits_per_20m,
        })
    best_hubs.sort(key=lambda x: x["exitos_internacionales_esperados_por_20m"], reverse=True)

    return {
        "country_blind_mode": True,
        "model_1_champion": _CHAMPIONS_MEM_CACHE["champ1_name"],
        "model_2_champion": _CHAMPIONS_MEM_CACHE["champ2_name"],
        "prob_success_pct": round(p_succ * 100.0, 1),
        "prob_international_pct": round(p_intl * 100.0, 1),
        "prob_joint_global_hit_pct": round(p_joint * 100.0, 1),
        "verdict": (
            "GREENLIGHT PRIORITARIO (Alta Convicción)"
            if p_joint >= 0.22
            else ("CO-PRODUCCIÓN / LICENCIA SELECTIVA" if p_joint >= 0.10 else "RIESGO ELEVADO — REVISAR GUION/ELENCO")
        ),
        "recommended_hubs_for_project": best_hubs[:5],
    }


if __name__ == "__main__":
    run_investment_ml_pipeline()
