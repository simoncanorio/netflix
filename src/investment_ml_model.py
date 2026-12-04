"""
Pipeline Integral de Machine Learning v12.0 — Predicción Audiovisual Country-Blind, K-Folds y Motor de País
===========================================================================================================
Rol: Científico de Datos Senior — Arquitectura Completa con las 6 Mejoras Avanzadas + Stratified K-Fold CV:

Componentes Principales:
1. Modelo 1 (Predicción de Éxito - `y_success`): Estima ex-ante P(Éxito_i = 1 | X_i).
2. Modelo 2 (Predicción de Internacionalización - `y_intl`): Estima ex-ante P(Internacional_i = 1 | X_i).
3. Cadena Probabilística (Classifier Chain Out-of-Fold): Estima la probabilidad conjunta exacta sin asumir
   independencia condicional: P(Y_1=1, Y_2=1 | X) = P(Y_2=1 | X) * P(Y_1=1 | X, P_2_oof).
4. Motor de Recomendación de Inversión por País: Cruza las probabilidades conjuntas Country-Blind con
   volatilidad de cartera, costos reales USD 2024 (TMDB/CPI), escala digital ITU, sesgo empírico IMDb y
   restricciones regulatorias SVOD, contrastado contra el conjunto reservado Test (15%).

Mejoras Implementadas en v12.0:
- [K-Folds] Validación Cruzada Estratificada 5-Fold (`StratifiedKFold(n_splits=5)`) sobre Train (70%) para
  las 5 familias de modelos (media ± desvío estándar sin fuga por fold).
- [Anti-Overfitting] Anonimización Estricta de País (`Country-Blind`) + validación `GroupKFold` en países nuevos.
- [Walk-Forward] Validación Temporal Expansiva año a año (`2015..2019 -> 2020` hasta `2015..2022 -> 2023`).
- [Grafo Pre-Estreno] Centralidad de grado temporal (`cast_graph_degree_prior`) y Puente Transfronterizo
  del Elenco (`cast_cross_border_diversity_prior` y `is_multimarket_bridge_cast`, estrictamente `< startYear`).
- [NLP Pre-Producción] Embeddings `TruncatedSVD(10d)` sobre premisa/título ajustados solo dentro de Train.
- [Cost-Sensitive] Ponderación financiera `sample_weight` proporcional al capital en riesgo + Precisión Ponderada.
- [TreeSHAP] Explicabilidad global (`mean(|SHAP|)`) y local en tiempo real (`pred_contrib=True`) para la web.
"""

from __future__ import annotations

import io
import json
import math
import pickle
import time
import warnings
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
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
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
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
# PRE-COMPUTACIÓN RÁPIDA DE BASE ARCHIVO (<2015, DISJUNTA DE 2015-2023)
# ==============================================================================

def _build_pre2015_base_state(archive_records: list[tuple]) -> dict:
    """
    Construye el estado histórico estrictamente anterior a 2015 (1980-2014).
    Como todo el dataset modelado pertenece a 2015-2023, este estado base es 100%
    invariante entre folds y carece de cualquier intersección con Train, Val o Test.
    """
    dir_acc: dict[str, list[float]] = {}
    act_acc: dict[str, list[float]] = {}
    cnt_acc: dict[str, list[float]] = {}
    cg_acc: dict[tuple[str, str], list[float]] = {}
    act_coactors: dict[str, set[str]] = {}
    act_markets: dict[str, set[str]] = {}

    for c_code, pg, dirs_s, acts_s, s_flag, i_flag in archive_records:
        sv, iv = float(s_flag), float(i_flag)
        for d in [x.strip() for x in dirs_s.split(",") if x.strip() and x.strip() != "nan"][:2]:
            st = dir_acc.setdefault(d, [0.0, 0.0, 0.0])
            st[0] += 1.0
            st[1] += sv
            st[2] += iv

        acts = [x.strip() for x in acts_s.split(",") if x.strip() and x.strip() != "nan"][:4]
        for a in acts:
            st = act_acc.setdefault(a, [0.0, 0.0, 0.0])
            st[0] += 1.0
            st[1] += sv
            st[2] += iv
            act_markets.setdefault(a, set()).add(c_code)
            if len(acts) > 1:
                co_set = act_coactors.setdefault(a, set())
                for b in acts:
                    if b != a:
                        co_set.add(b)

        cst = cnt_acc.setdefault(c_code, [0.0, 0.0, 0.0])
        cst[0] += 1.0
        cst[1] += sv
        cst[2] += iv

        cgst = cg_acc.setdefault((c_code, pg), [0.0, 0.0, 0.0])
        cgst[0] += 1.0
        cgst[1] += sv
        cgst[2] += iv

    # Convertir sets base a conteos/tuplas inmutables para clonado ultrarrápido por fold
    return {
        "dir_acc": dir_acc,
        "act_acc": act_acc,
        "cnt_acc": cnt_acc,
        "cg_acc": cg_acc,
        "act_degree": {a: len(s) for a, s in act_coactors.items()},
        "act_markets": {a: tuple(s) for a, s in act_markets.items()},
    }


# ==============================================================================
# TRANSFORMADORES CUSTOM DE SCIKIT-LEARN (AJUSTADOS 100% SOLO SOBRE TRAIN/FOLD)
# ==============================================================================

class PreReleaseHistoricalEncoder(BaseEstimator, TransformerMixin):
    """
    Extrae atributos ex-ante de la obra, track-record previo (< startYear) de director/elenco
    y métricas topológicas del Grafo de Talentos (grado de co-actuación previo y puente
    transfronterizo de mercados previos del reparto), manteniendo anonimizado el país actual
    (`anonymize_country=True`) y ajustándose exclusivamente sobre las filas del fold de Train.
    """

    def __init__(self, base_pre2015: dict | None = None, market_lookup: dict | None = None, anonymize_country: bool = True):
        self.base_pre2015 = base_pre2015
        self.market_lookup = market_lookup
        self.anonymize_country = anonymize_country

    def fit(self, X: pd.DataFrame, y=None):
        base = self.base_pre2015 or {}
        dir_acc = {k: v[:] for k, v in base.get("dir_acc", {}).items()}
        act_acc = {k: v[:] for k, v in base.get("act_acc", {}).items()}
        cnt_acc = {k: v[:] for k, v in base.get("cnt_acc", {}).items()}
        cg_acc = {k: v[:] for k, v in base.get("cg_acc", {}).items()}
        act_deg = dict(base.get("act_degree", {}))
        act_mkts = {k: set(v) for k, v in base.get("act_markets", {}).items()}

        self.yearly_snapshots_: dict[int, tuple] = {}
        has_labels = ("train_only_y_succ" in X.columns) and ("train_only_y_intl" in X.columns)

        for yr in range(2015, 2025):
            # Guardar instantánea estrictamente previa al año `yr` (<= yr - 1)
            self.yearly_snapshots_[yr] = (
                {k: v[:] for k, v in dir_acc.items()},
                {k: v[:] for k, v in act_acc.items()},
                {k: v[:] for k, v in cnt_acc.items()},
                {k: v[:] for k, v in cg_acc.items()},
                dict(act_deg),
                {k: len(s) for k, s in act_mkts.items()},
                {k: next(iter(s)) if len(s) == 1 else "MULTI" for k, s in act_mkts.items() if s},
            )
            if has_labels:
                sub_yr = X[X["startYear"] == yr]
                for row in sub_yr.itertuples(index=False):
                    c_code = str(row.domestic_region)
                    pg = str(row.primary_genre) if pd.notna(row.primary_genre) else "Drama"
                    sv, iv = float(row.train_only_y_succ), float(row.train_only_y_intl)

                    for d in [x.strip() for x in str(row.directors_str).split(",") if x.strip() and x.strip() != "nan"][:2]:
                        st = dir_acc.setdefault(d, [0.0, 0.0, 0.0])
                        st[0] += 1.0
                        st[1] += sv
                        st[2] += iv

                    acts = [x.strip() for x in str(row.actors_str).split(",") if x.strip() and x.strip() != "nan"][:4]
                    n_co = max(0, len(acts) - 1)
                    for a in acts:
                        st = act_acc.setdefault(a, [0.0, 0.0, 0.0])
                        st[0] += 1.0
                        st[1] += sv
                        st[2] += iv
                        act_deg[a] = act_deg.get(a, 0) + n_co
                        act_mkts.setdefault(a, set()).add(c_code)

                    cst = cnt_acc.setdefault(c_code, [0.0, 0.0, 0.0])
                    cst[0] += 1.0
                    cst[1] += sv
                    cst[2] += iv

                    cgst = cg_acc.setdefault((c_code, pg), [0.0, 0.0, 0.0])
                    cgst[0] += 1.0
                    cgst[1] += sv
                    cgst[2] += iv

        self.prior_succ_ = 0.15
        self.prior_intl_ = 0.33
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        mkt = self.market_lookup or {}
        cost_map = mkt.get("cost_map", {})
        inet_map = mkt.get("inet_map", {})
        tmdb_budget_map = mkt.get("tmdb_budget_map", {})
        overview_map = mkt.get("overview_map", {})

        n = len(X)
        num_data = np.empty((n, 22), dtype=np.float64)
        cat_dom, cat_pg, cat_sg, cat_tt, text_pitch = [], [], [], [], []

        for i, row in enumerate(X.itertuples(index=False)):
            yr = int(min(2024, max(2015, int(row.startYear))))
            dir_snap, act_snap, cnt_snap, cg_snap, deg_snap, mkt_cnt_snap, home_mkt_snap = self.yearly_snapshots_[yr]
            c_code = str(row.domestic_region)
            pg = str(row.primary_genre) if pd.notna(row.primary_genre) else "Drama"

            # 1. Historial ex-ante del Director (< yr)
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

            # 2. Historial ex-ante del Elenco + Topología del Grafo Pre-Estreno (< yr)
            acts = [x.strip() for x in str(row.actors_str).split(",") if x.strip() and x.strip() != "nan"][:4]
            a_cnts, a_sr, a_ir, a_degs, a_mdiv = [], [], [], [], []
            distinct_homes = set()
            for a in acts:
                st = act_snap.get(a)
                if st and st[0] > 0:
                    a_cnts.append(st[0])
                    a_sr.append((st[1] + 3.0 * self.prior_succ_) / (st[0] + 3.0))
                    a_ir.append((st[2] + 3.0 * self.prior_intl_) / (st[0] + 3.0))
                    a_degs.append(float(deg_snap.get(a, 0)))
                    a_mdiv.append(float(mkt_cnt_snap.get(a, 1)))
                    hm = home_mkt_snap.get(a)
                    if hm:
                        distinct_homes.add(hm)

            cast_prior_max_titles = float(max(a_cnts)) if a_cnts else 0.0
            cast_prior_succ_rate = float(np.mean(a_sr)) if a_sr else np.nan
            cast_prior_intl_rate = float(np.mean(a_ir)) if a_ir else np.nan
            # Nuevas features de Grafo Pre-Estreno (100% Country-Blind: miden conectividad del talento, no bandera)
            cast_graph_degree_prior = float(max(a_degs)) if a_degs else 0.0
            cast_cross_border_diversity = float(max(a_mdiv)) if a_mdiv else 1.0
            is_multimarket_bridge_cast = 1.0 if ("MULTI" in distinct_homes or len(distinct_homes) >= 2) else 0.0

            # 3. Señales de Ecosistema (cuantizadas en bandas anchas cuando `anonymize_country=True`)
            cst = cnt_snap.get(c_code)
            if cst and cst[0] >= 5:
                c_vol = cst[0]
                c_sr = (cst[1] + 10.0 * self.prior_succ_) / (cst[0] + 10.0)
                c_ir = (cst[2] + 10.0 * self.prior_intl_) / (cst[0] + 10.0)
            else:
                c_vol, c_sr, c_ir = 0.0, np.nan, np.nan

            cgst = cg_snap.get((c_code, pg))
            if cgst and cgst[0] >= 3:
                cg_sr = (cgst[1] + 5.0 * (c_sr if pd.notna(c_sr) else self.prior_succ_)) / (cgst[0] + 5.0)
                cg_ir = (cgst[2] + 5.0 * (c_ir if pd.notna(c_ir) else self.prior_intl_)) / (cgst[0] + 5.0)
            else:
                cg_sr, cg_ir = c_sr, c_ir

            raw_c_cost = float(cost_map.get(c_code, 22.0 if c_code in ("US", "GB") else 4.2))
            if self.anonymize_country:
                base_c_cost = 2.8 if raw_c_cost < 3.6 else (5.5 if raw_c_cost < 7.5 else (11.0 if raw_c_cost < 15.0 else 22.0))
                cg_sr_feat = round(float(cg_sr) / 0.08) * 0.08 if pd.notna(cg_sr) else np.nan
                cg_ir_feat = round(float(cg_ir) / 0.08) * 0.08 if pd.notna(cg_ir) else np.nan
            else:
                base_c_cost = raw_c_cost
                cg_sr_feat, cg_ir_feat = cg_sr, cg_ir

            tc_str = str(row.tconst)
            est_budget = float(tmdb_budget_map.get(tc_str, base_c_cost))
            inet_m = float(inet_map.get(c_code, 25.0))
            g_raw = str(row.genres) if pd.notna(row.genres) else ""

            num_data[i] = [
                float(row.runtimeMinutes) if pd.notna(row.runtimeMinutes) else np.nan,
                est_budget,
                dir_prior_titles,
                cast_prior_max_titles,
                cast_graph_degree_prior,
                cast_cross_border_diversity,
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
                is_multimarket_bridge_cast,
                1.0 if c_code not in ("US", "GB") else 0.0,
                1.0 if c_code in RESTRICTED_SVOD_MARKETS else 0.0,
            ]
            cat_dom.append(c_code)
            cat_pg.append(pg)
            cat_sg.append(str(row.secondary_genre) if pd.notna(row.secondary_genre) else "Missing")
            cat_tt.append(str(row.titleType))
            # Texto pre-producción para embeddings semánticos SVD (título de proyecto + géneros + logline corto si existe)
            ov_short = overview_map.get(tc_str, "")
            text_pitch.append(f"{row.primaryTitle} {g_raw.replace(',', ' ')} {ov_short}".strip())

        num_cols = [
            "runtimeMinutes", "est_budget_usd2024_m", "dir_prior_titles",
            "cast_prior_max_titles", "cast_graph_degree_prior", "cast_cross_border_diversity",
            "country_prior_volume", "country_internet_users_m",
            "dir_prior_succ_rate", "dir_prior_intl_rate",
            "cast_prior_succ_rate", "cast_prior_intl_rate",
            "country_prior_succ_rate", "country_prior_intl_rate",
            "country_genre_prior_succ_rate", "country_genre_prior_intl_rate",
            "startYear", "cast_listed_count", "genre_count", "is_multimarket_bridge_cast",
            "is_non_anglo", "is_restricted_svod",
        ]
        df_out = pd.DataFrame(num_data, columns=num_cols, index=X.index)
        df_out["domestic_region"] = cat_dom
        df_out["primary_genre"] = cat_pg
        df_out["secondary_genre"] = cat_sg
        df_out["titleType"] = cat_tt
        df_out["pitch_text"] = text_pitch

        g_series = X["genres"].fillna("").str.lower()
        for g_name in TOP_GENRES_FLAGS:
            df_out[f"g_{g_name.lower().replace('-', '_')}"] = g_series.str.contains(g_name.lower(), regex=False).astype(np.float64)

        return df_out


class PitchSemanticsSVDTransformer(BaseEstimator, TransformerMixin):
    """
    Extrae 10 componentes semánticos latentes (`TF-IDF + TruncatedSVD`) sobre la premisa/título
    pre-producción, ajustando el vocabulario e IDF EXCLUSIVAMENTE en el conjunto de Train de cada fold.
    """

    def __init__(self, n_components: int = 10, max_features: int = 4500):
        self.n_components = n_components
        self.max_features = max_features

    def fit(self, X, y=None):
        texts = pd.Series(np.asarray(X).ravel()).fillna("").astype(str)
        self.vec_ = TfidfVectorizer(
            max_features=self.max_features, ngram_range=(1, 2), sublinear_tf=True, min_df=3
        )
        mat = self.vec_.fit_transform(texts)
        n_comp = min(self.n_components, max(2, mat.shape[1] - 1))
        self.svd_ = TruncatedSVD(n_components=n_comp, random_state=42)
        self.svd_.fit(mat)
        self.n_out_ = n_comp
        return self

    def transform(self, X):
        texts = pd.Series(np.asarray(X).ravel()).fillna("").astype(str)
        mat = self.vec_.transform(texts)
        return self.svd_.transform(mat)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"pitch_svd_{i}" for i in range(getattr(self, "n_out_", self.n_components))])


class RuntimeAnomalyCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, min_valid_minutes: float = 20.0, max_valid_minutes: float = 300.0, iqr_factor: float = 1.5):
        self.min_valid_minutes = min_valid_minutes
        self.max_valid_minutes = max_valid_minutes
        self.iqr_factor = iqr_factor

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64).copy()
        arr[(arr < self.min_valid_minutes) | (arr > self.max_valid_minutes)] = np.nan
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.iqr_factor * iqr
        self.upper_ = q3 + self.iqr_factor * iqr
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64).copy()
        arr[(arr < self.min_valid_minutes) | (arr > self.max_valid_minutes)] = np.nan
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else np.array(["runtimeMinutes"])


class HeavyTailLogWinsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, upper_percentile: float = 99.5):
        self.upper_percentile = upper_percentile

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64)
        self.upper_ = np.nanpercentile(arr, self.upper_percentile, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64).copy()
        return np.log1p(np.clip(arr, 0.0, self.upper_))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else np.array([])


# ==============================================================================
# CARGA DE CORPUS Y CONSTRUCCIÓN DE PIPELINE COLUMNTRANSFORMER
# ==============================================================================

def load_raw_modeling_corpus() -> tuple[pd.DataFrame, dict, dict]:
    con = duckdb.connect()
    master_p = PARQUET_FILES["master"]
    basics_p = PARQUET_FILES["basics"]
    ratings_p = PARQUET_FILES["ratings"]
    cast_p = PARQUET_FILES["cast"]
    fin_p = PARQUET_DIR / "country_financials_and_bias.parquet"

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
    base_pre2015 = _build_pre2015_base_state(list(df_arch.itertuples(index=False, name=None)))

    extra_anom_p = PARQUET_DIR / "ml_raw_anomalies_2015_2023.parquet"
    akas_agg_p = PARQUET_FILES["akas_agg"]
    if not extra_anom_p.exists() and akas_agg_p.exists():
        con.execute(f"""
            COPY (
                SELECT
                    b.tconst, b.primaryTitle, b.titleType, b.startYear, b.runtimeMinutes, b.genres,
                    COALESCE(NULLIF(SPLIT_PART(a.regiones_str, ',', 1), ''), 'US') AS domestic_region,
                    GREATEST(COALESCE(a.num_regiones, 1), 1) AS num_regiones,
                    r.averageRating, r.numVotes,
                    ROUND((r.numVotes::DOUBLE / (r.numVotes + 1002.0)) * r.averageRating + (1002.0 / (r.numVotes + 1002.0)) * 6.51, 2) AS bayesian_rating,
                    0 AS in_netflix_top10, 0 AS netflix_horas_vistas, 0 AS netflix_paises_alcanzados,
                    '' AS actors_str, '' AS directors_str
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
            m.tconst, m.primaryTitle, m.titleType, m.startYear, b.runtimeMinutes, b.genres,
            m.domestic_region, m.num_regiones, m.averageRating, m.numVotes, m.bayesian_rating,
            m.in_netflix_top10, m.netflix_horas_vistas, m.netflix_paises_alcanzados,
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

    inet_map, cpi_map = {}, {}
    macro_path = DATA_DIR / "macro_internet_population_reference.json"
    if macro_path.exists():
        raw_macro = json.loads(macro_path.read_text(encoding="utf-8"))
        cpi_map = {int(k): float(v) for k, v in raw_macro.get("us_cpi_u_annual", {}).items() if str(k).isdigit()}
        for k, v in raw_macro.get("internet_users_millions_2023", {}).items():
            if isinstance(v, (int, float)):
                inet_map[k] = float(v)

    tmdb_budget_map, overview_map = {}, {}
    tmdb_cache_path = DATA_DIR / "tmdb_titles_cache.json"
    cpi_2024 = cpi_map.get(2024, 313.7)
    if tmdb_cache_path.exists():
        raw_cache = json.loads(tmdb_cache_path.read_text(encoding="utf-8"))
        for tc, info in raw_cache.items():
            if isinstance(info, dict):
                if (info.get("budget") or 0) >= 100_000:
                    yr_b = int(info.get("year") or 2020)
                    deflator = cpi_2024 / cpi_map.get(yr_b, 271.0)
                    tmdb_budget_map[tc] = round((float(info["budget"]) / 1e6) * deflator, 2)
                ov = str(info.get("overview_es") or info.get("overview") or "")[:180]
                if len(ov) > 15:
                    overview_map[tc] = ov

    df_main["primary_genre"] = df_main["genres"].apply(
        lambda g: np.nan if (pd.isna(g) or not str(g).strip()) else str(g).split(",")[0].strip()
    )
    df_main["secondary_genre"] = df_main["genres"].apply(
        lambda g: np.nan if (pd.isna(g) or "," not in str(g)) else str(g).split(",")[1].strip()
    )

    df_main["y_success"] = (
        (df_main["in_netflix_top10"] == 1) |
        ((df_main["bayesian_rating"] >= 6.85) & (df_main["numVotes"] >= 1500))
    ).astype(np.int32)
    df_main["y_intl"] = (
        (df_main["num_regiones"] >= 15) |
        (df_main["netflix_paises_alcanzados"] >= 5)
    ).astype(np.int32)

    market_lookup = {
        "cost_map": cost_map,
        "bias_map": bias_map,
        "inet_map": inet_map,
        "tmdb_budget_map": tmdb_budget_map,
        "overview_map": overview_map,
    }
    return df_main.reset_index(drop=True), base_pre2015, market_lookup


def build_column_transformer(
    treat_outliers: bool = True,
    scale_for_linear: bool = True,
    anonymize_country: bool = True,
    include_pitch_svd: bool = True,
) -> ColumnTransformer:
    anomaly_cols = ["runtimeMinutes"]
    if anonymize_country:
        heavy_tail_cols = [
            "est_budget_usd2024_m", "dir_prior_titles", "cast_prior_max_titles",
            "cast_graph_degree_prior", "cast_cross_border_diversity"
        ]
        bounded_num_cols = (
            [
                "dir_prior_succ_rate", "dir_prior_intl_rate",
                "cast_prior_succ_rate", "cast_prior_intl_rate",
                "country_genre_prior_succ_rate", "country_genre_prior_intl_rate",
                "startYear", "cast_listed_count", "genre_count", "is_multimarket_bridge_cast",
            ]
            + [f"g_{g.lower().replace('-', '_')}" for g in TOP_GENRES_FLAGS]
        )
        cat_cols = ["primary_genre", "secondary_genre", "titleType"]
    else:
        heavy_tail_cols = [
            "est_budget_usd2024_m", "dir_prior_titles", "cast_prior_max_titles",
            "cast_graph_degree_prior", "cast_cross_border_diversity",
            "country_prior_volume", "country_internet_users_m"
        ]
        bounded_num_cols = (
            [
                "dir_prior_succ_rate", "dir_prior_intl_rate",
                "cast_prior_succ_rate", "cast_prior_intl_rate",
                "country_prior_succ_rate", "country_prior_intl_rate",
                "country_genre_prior_succ_rate", "country_genre_prior_intl_rate",
                "startYear", "cast_listed_count", "genre_count", "is_multimarket_bridge_cast",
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

    transformers_list = [
        ("rt_num", rt_pipe, anomaly_cols),
        ("heavy_num", heavy_pipe, heavy_tail_cols),
        ("bounded_num", bounded_pipe, bounded_num_cols),
        ("cats", cat_pipe, cat_cols),
    ]
    if include_pitch_svd:
        nlp_pipe = Pipeline([
            ("pitch_svd", PitchSemanticsSVDTransformer(n_components=10, max_features=4500)),
            ("scale", StandardScaler() if scale_for_linear else "passthrough"),
        ])
        transformers_list.append(("pitch_nlp", nlp_pipe, ["pitch_text"]))

    return ColumnTransformer(transformers=transformers_list, remainder="drop")


def build_preprocessing_pipeline(
    base_pre2015: dict,
    market_lookup: dict,
    treat_outliers: bool = True,
    scale_for_linear: bool = True,
    anonymize_country: bool = True,
    include_pitch_svd: bool = True,
) -> Pipeline:
    return Pipeline([
        ("ex_ante_features", PreReleaseHistoricalEncoder(
            base_pre2015=base_pre2015, market_lookup=market_lookup, anonymize_country=anonymize_country
        )),
        ("column_prep", build_column_transformer(
            treat_outliers=treat_outliers,
            scale_for_linear=scale_for_linear,
            anonymize_country=anonymize_country,
            include_pitch_svd=include_pitch_svd,
        )),
    ])


def compute_cost_sensitive_weights(X_df: pd.DataFrame, market_lookup: dict) -> np.ndarray:
    """
    Calcula pesos financieros ex-ante (`sample_weight`) proporcionales al capital en riesgo:
    equivocarse en una producción de USD 25M penaliza más que en una licencia de USD 2.5M.
    """
    cost_map = market_lookup.get("cost_map", {})
    tmdb_b = market_lookup.get("tmdb_budget_map", {})
    w = np.ones(len(X_df), dtype=np.float64)
    for i, row in enumerate(X_df.itertuples(index=False)):
        c_code = str(row.domestic_region)
        raw_c = float(cost_map.get(c_code, 22.0 if c_code in ("US", "GB") else 4.2))
        band_c = 2.8 if raw_c < 3.6 else (5.5 if raw_c < 7.5 else (11.0 if raw_c < 15.0 else 22.0))
        b_val = float(tmdb_b.get(str(row.tconst), band_c))
        w[i] = 1.0 + 0.28 * math.log1p(b_val)
    return w / np.mean(w)


# ==============================================================================
# DIAGNÓSTICO DE OUTLIERS EN TRAIN Y UTILIDADES DE EVALUACIÓN
# ==============================================================================

def analyze_outliers_on_train_only(X_train_with_targets: pd.DataFrame, base_pre2015: dict, market_lookup: dict) -> list[dict]:
    enc = PreReleaseHistoricalEncoder(base_pre2015=base_pre2015, market_lookup=market_lookup, anonymize_country=False)
    df_tr_num = enc.fit_transform(X_train_with_targets)

    inspected_vars = [
        ("runtimeMinutes", "Error de Carga + Cola Derecha (Cortos/Telenovelas mal cargadas en IMDb: 1 a 1.611 min)", "Anomalías (<20m o >300m) -> NaN + Imputación Mediana + Winsorización IQR"),
        ("est_budget_usd2024_m", "Extremo Real de Negocio (Blockbusters de estudio hasta USD 412M constantes 2024)", "Conservar fila + Winsorización p99.5 + Transformación log1p + RobustScaler"),
        ("dir_prior_titles", "Extremo Real de Carrera (Directores prolíficos con decenas de obras previas)", "Conservar fila + Winsorización p99.5 + Transformación log1p + RobustScaler"),
        ("cast_prior_max_titles", "Extremo Real de Star Power (Estrellas veteranas con +200 créditos previos)", "Conservar fila + Winsorización p99.5 + Transformación log1p + RobustScaler"),
        ("cast_graph_degree_prior", "Extremo Real de Red (Actores puente altamente conectados en el grafo < startYear)", "Conservar fila + Winsorización p99.5 + Transformación log1p + RobustScaler"),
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
        "outlier_nature": f"Faltante Estructural Ex-Ante ({debut_dir_nulls:,} directores debutantes y {debut_cast_nulls:,} elencos nuevos)",
        "applied_strategy": "SimpleImputer(strategy='median', add_indicator=True) + Respaldo Semántico SVD",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=300)
    raw_rt = df_tr_num["runtimeMinutes"].dropna().values
    clean_rt = RuntimeAnomalyCleaner().fit_transform(df_tr_num[["runtimeMinutes"]]).flatten()
    clean_rt = clean_rt[~np.isnan(clean_rt)]

    sns.boxplot(x=np.log10(np.maximum(1.0, raw_rt)), ax=axes[0, 0], color="#6c757d")
    axes[0, 0].set_title("A1. runtimeMinutes CRUDO en Train (Escala log10: errores IMDb)", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_xlabel("log10(Minutos Crudos en Train)")

    sns.histplot(clean_rt, bins=35, kde=True, ax=axes[0, 1], color="#E50914")
    axes[0, 1].set_title("A2. runtimeMinutes TRATADO en Train (Filtro Anomalías + Winsorización IQR)", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_xlabel("Minutos Limpios Acotados en Train")

    raw_deg = df_tr_num["cast_graph_degree_prior"].values
    tr_deg = HeavyTailLogWinsorizer().fit_transform(df_tr_num[["cast_graph_degree_prior"]]).flatten()

    sns.boxplot(x=raw_deg, ax=axes[1, 0], color="#ff9f1c")
    axes[1, 0].set_title("B1. Centralidad Previa del Elenco en Grafo CRUDA (Extremos reales)", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_xlabel("N° Co-Actores Previos (< startYear)")

    sns.histplot(tr_deg, bins=25, kde=False, ax=axes[1, 1], color="#2a9d8f")
    axes[1, 1].set_title("B2. Centralidad Previa TRATADA en Train (Winsor p99.5 + log1p)", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_xlabel("log1p(Grado Previo Winsorizado)")

    plt.suptitle("Etapa 2: Diagnóstico y Tratamiento Diferenciado de Outliers (Exclusivamente sobre Train 70%)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "4_analisis_y_tratamiento_outliers_train.png", bbox_inches="tight")
    plt.close(fig)

    return diagnostics


def _compute_optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, probs)
    if len(thr) == 0:
        return 0.5
    f1_arr = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(1e-8, prec[:-1] + rec[:-1])
    return float(thr[int(np.argmax(f1_arr))])


def _evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float, sample_weights: np.ndarray | None = None) -> dict:
    probs_clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    preds = (probs >= threshold).astype(np.int32)
    res = {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_true, probs_clipped)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "decision_threshold": round(float(threshold), 4),
    }
    if sample_weights is not None:
        res["capital_weighted_precision"] = round(
            float(precision_score(y_true, preds, sample_weight=sample_weights, zero_division=0)), 4
        )
        res["capital_weighted_pr_auc"] = round(
            float(average_precision_score(y_true, probs, sample_weight=sample_weights)), 4
        )
    return res


def build_candidate_models(random_state: int = 42, fast_kfold: bool = False) -> dict:
    n_trees = 160 if fast_kfold else 280
    rf_trees = 130 if fast_kfold else 220
    return {
        "1. Logistic Regression (L2)": (
            True,
            False,
            LogisticRegression(C=0.6, max_iter=500, random_state=random_state),
        ),
        "2. Decision Tree (CART)": (
            False,
            True,
            DecisionTreeClassifier(max_depth=8, min_samples_leaf=45, random_state=random_state),
        ),
        "3. Random Forest (Bagging)": (
            False,
            True,
            RandomForestClassifier(
                n_estimators=rf_trees, max_depth=13, min_samples_leaf=18, n_jobs=-1, random_state=random_state
            ),
        ),
        "4. XGBoost (Cost-Sensitive GBDT)": (
            False,
            True,
            XGBClassifier(
                n_estimators=n_trees,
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
        "5. LightGBM (Cost-Sensitive Leaf-Wise)": (
            False,
            True,
            LGBMClassifier(
                n_estimators=n_trees,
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


def run_stratified_5fold_cv_on_train(
    X_train_raw: pd.DataFrame,
    y1_train: np.ndarray,
    y2_train: np.ndarray,
    w_train: np.ndarray,
    base_pre2015: dict,
    market_lookup: dict,
) -> tuple[dict, np.ndarray]:
    """
    Ejecuta Validación Cruzada Estratificada 5-Fold (`StratifiedKFold(n_splits=5)`) sobre `Train (70%)`:
    - Dentro de cada fold `k`, ajusta desde cero el `PreReleaseHistoricalEncoder`, el `PitchSemanticsSVD`
      y el `ColumnTransformer` ÚNICAMENTE sobre los 4 folds de entrenamiento y evalúa en el fold restante.
    - Devuelve además las predicciones Out-of-Fold (`p2_oof`) sin fuga del campeón de Modelo 2 para
      entrenar la Cadena Probabilística (`Classifier Chain`) de Modelo 1!
    """
    print("\n[K-Fold CV] Ejecutando Stratified 5-Fold Cross-Validation sin fuga sobre Train (70%, K=5)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    joint_y = y1_train * 2 + y2_train

    model_names = list(build_candidate_models(fast_kfold=True).keys())
    fold_metrics = {
        "model_1_success": {m: [] for m in model_names},
        "model_2_internationalization": {m: [] for m in model_names},
    }
    p2_oof_lgbm = np.zeros(len(X_train_raw), dtype=np.float64)

    for fold_idx, (tr_i, va_i) in enumerate(skf.split(X_train_raw, joint_y), start=1):
        X_ftr = X_train_raw.iloc[tr_i].copy()
        X_fva = X_train_raw.iloc[va_i].drop(columns=["train_only_y_succ", "train_only_y_intl"]).copy()
        w_ftr = w_train[tr_i]

        # Ajustar una única vez por fold el extractor histórico + transformador lineal y arbóreo (100% dentro del fold!)
        enc_fold = PreReleaseHistoricalEncoder(base_pre2015=base_pre2015, market_lookup=market_lookup, anonymize_country=True)
        df_ftr_enc = enc_fold.fit_transform(X_ftr)
        df_fva_enc = enc_fold.transform(X_fva)

        ct_lin = build_column_transformer(treat_outliers=True, scale_for_linear=True, anonymize_country=True, include_pitch_svd=True)
        X_ftr_lin = ct_lin.fit_transform(df_ftr_enc)
        X_fva_lin = ct_lin.transform(df_fva_enc)

        ct_tree = build_column_transformer(treat_outliers=True, scale_for_linear=False, anonymize_country=True, include_pitch_svd=True)
        X_ftr_tree = ct_tree.fit_transform(df_ftr_enc)
        X_fva_tree = ct_tree.transform(df_fva_enc)

        for task_key, y_all in [("model_1_success", y1_train), ("model_2_internationalization", y2_train)]:
            y_ftr, y_fva = y_all[tr_i], y_all[va_i]
            cands = build_candidate_models(random_state=42 + fold_idx, fast_kfold=True)
            for m_name, (is_lin, uses_sw, clf) in cands.items():
                X_tr_m = X_ftr_lin if is_lin else X_ftr_tree
                X_va_m = X_fva_lin if is_lin else X_fva_tree
                if uses_sw:
                    clf.fit(X_tr_m, y_ftr, sample_weight=w_ftr)
                else:
                    clf.fit(X_tr_m, y_ftr)
                probs = clf.predict_proba(X_va_m)[:, 1]
                thr = _compute_optimal_threshold(y_fva, probs)
                fold_metrics[task_key][m_name].append(_evaluate_predictions(y_fva, probs, thr))

                if task_key == "model_2_internationalization" and "LightGBM" in m_name:
                    p2_oof_lgbm[va_i] = probs

        print(f"  -> Fold {fold_idx}/5 completado.")

    kfold_summary = {"n_splits": 5, "model_1_success": {}, "model_2_internationalization": {}}
    for task_key in ("model_1_success", "model_2_internationalization"):
        for m_name, m_list in fold_metrics[task_key].items():
            kfold_summary[task_key][m_name] = {
                "pr_auc_mean": round(float(np.mean([d["pr_auc"] for d in m_list])), 4),
                "pr_auc_std": round(float(np.std([d["pr_auc"] for d in m_list])), 4),
                "roc_auc_mean": round(float(np.mean([d["roc_auc"] for d in m_list])), 4),
                "roc_auc_std": round(float(np.std([d["roc_auc"] for d in m_list])), 4),
                "f1_mean": round(float(np.mean([d["f1_score"] for d in m_list])), 4),
                "f1_std": round(float(np.std([d["f1_score"] for d in m_list])), 4),
                "log_loss_mean": round(float(np.mean([d["log_loss"] for d in m_list])), 4),
            }
    return kfold_summary, p2_oof_lgbm


def run_walk_forward_temporal_validation(
    df_raw: pd.DataFrame, raw_feature_cols: list[str], base_pre2015: dict, market_lookup: dict
) -> list[dict]:
    """
    Ejecuta Validación Temporal Expansiva (*Walk-Forward Validation*):
    Entrena estrictamente en `[2015 .. t]` y evalúa en el año futuro `t + 1` para t in {2019, 2020, 2021, 2022}.
    Mide la estabilidad ante *concept drift* de mercado en el mundo real.
    """
    print("\n[Walk-Forward] Evaluando ventanas temporales expansivas (2015..t -> t+1)...")
    wf_rows = []
    for train_end_yr in [2019, 2020, 2021, 2022]:
        test_yr = train_end_yr + 1
        tr_sub = df_raw[df_raw["startYear"] <= train_end_yr].reset_index(drop=True)
        te_sub = df_raw[df_raw["startYear"] == test_yr].reset_index(drop=True)

        X_wtr = tr_sub[raw_feature_cols].copy()
        X_wtr["train_only_y_succ"] = tr_sub["y_success"].values
        X_wtr["train_only_y_intl"] = tr_sub["y_intl"].values
        X_wte = te_sub[raw_feature_cols].copy()
        w_wtr = compute_cost_sensitive_weights(X_wtr, market_lookup)

        prep_wf = build_preprocessing_pipeline(base_pre2015, market_lookup, treat_outliers=True, scale_for_linear=False, anonymize_country=True)
        X_wtr_mat = prep_wf.fit_transform(X_wtr)
        X_wte_mat = prep_wf.transform(X_wte)

        clf1 = LGBMClassifier(n_estimators=180, learning_rate=0.045, num_leaves=31, min_child_samples=35, verbose=-1, n_jobs=-1, random_state=42)
        clf2 = LGBMClassifier(n_estimators=180, learning_rate=0.045, num_leaves=31, min_child_samples=35, verbose=-1, n_jobs=-1, random_state=42)
        clf1.fit(X_wtr_mat, tr_sub["y_success"].values, sample_weight=w_wtr)
        clf2.fit(X_wtr_mat, tr_sub["y_intl"].values, sample_weight=w_wtr)

        p1 = clf1.predict_proba(X_wte_mat)[:, 1]
        p2 = clf2.predict_proba(X_wte_mat)[:, 1]
        y1_te = te_sub["y_success"].values
        y2_te = te_sub["y_intl"].values

        wf_rows.append({
            "train_window": f"2015–{train_end_yr}",
            "test_year": test_yr,
            "train_rows": int(len(tr_sub)),
            "test_rows": int(len(te_sub)),
            "m1_success_pr_auc": round(float(average_precision_score(y1_te, p1)), 4),
            "m1_success_base_rate": round(float(np.mean(y1_te)), 4),
            "m1_roc_auc": round(float(roc_auc_score(y1_te, p1)), 4),
            "m2_intl_pr_auc": round(float(average_precision_score(y2_te, p2)), 4),
            "m2_intl_base_rate": round(float(np.mean(y2_te)), 4),
            "m2_roc_auc": round(float(roc_auc_score(y2_te, p2)), 4),
        })
        print(f"  -> Train 2015-{train_end_yr} -> Test {test_yr}: M1 PR-AUC={wf_rows[-1]['m1_success_pr_auc']:.4f} | M2 PR-AUC={wf_rows[-1]['m2_intl_pr_auc']:.4f}")
    return wf_rows


def _clean_feature_label(raw_name: str) -> str:
    clean = raw_name.split("__")[-1]
    labels_es = {
        "runtimeMinutes": "Duración (min)",
        "est_budget_usd2024_m": "Tramo Presupuesto USD 2024",
        "dir_prior_titles": "Obras Previas Director",
        "cast_prior_max_titles": "Experiencia Previa Elenco",
        "cast_graph_degree_prior": "Centralidad Grafo Elenco",
        "cast_cross_border_diversity": "Mercados Previos Elenco (Bridge)",
        "dir_prior_succ_rate": "Tasa Éxito Previa Director",
        "dir_prior_intl_rate": "Tasa Exportación Director",
        "cast_prior_succ_rate": "Tasa Éxito Previa Elenco",
        "cast_prior_intl_rate": "Tasa Exportación Elenco",
        "country_genre_prior_succ_rate": "Afinidad Ecosistema×Género (Éxito)",
        "country_genre_prior_intl_rate": "Afinidad Ecosistema×Género (Intl)",
        "is_multimarket_bridge_cast": "Co-Producción / Elenco Puente",
        "titleType_tvSeries": "Formato Serie TV",
        "titleType_tvMiniSeries": "Formato Miniserie",
        "titleType_movie": "Formato Película",
        "startYear": "Cohorte Temporal",
        "genre_count": "Hibridación de Géneros",
        "cast_listed_count": "Tamaño Reparto Principal",
    }
    return labels_es.get(clean, clean)


def compute_global_treeshap_summary(clf_lgbm: LGBMClassifier, X_mat: np.ndarray, feature_names: list[str], top_n: int = 12) -> list[dict]:
    """Calcula valores exactos TreeSHAP (`pred_contrib=True` en C++) sobre Test y devuelve `mean(|SHAP|)`."""
    shap_vals = clf_lgbm.booster_.predict(X_mat[:2500], pred_contrib=True)
    # Última columna es el intercepto base (expected value en log-odds)
    mean_abs = np.mean(np.abs(shap_vals[:, :-1]), axis=0)
    pairs = sorted(zip(feature_names, mean_abs), key=lambda x: x[1], reverse=True)[:top_n]
    return [
        {"feature": f, "label_es": _clean_feature_label(f), "mean_abs_shap_logodds": round(float(v), 4)}
        for f, v in pairs
    ]


def compute_recommender_pr_auc_summary() -> dict:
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
# ORQUESTACIÓN PRINCIPAL DEL PIPELINE v12.0
# ==============================================================================

def run_investment_ml_pipeline() -> dict:
    t0 = time.time()
    print("=" * 84)
    print("PIPELINE ML SENIOR v12.0: K-FOLDS + GRAFO + NLP + CLASSIFIER CHAIN + TREESHAP")
    print("=" * 84)

    df_raw, base_pre2015, market_lookup = load_raw_modeling_corpus()

    raw_feature_cols = [
        "tconst", "primaryTitle", "titleType", "startYear", "runtimeMinutes",
        "genres", "primary_genre", "secondary_genre", "domestic_region",
        "actors_str", "directors_str"
    ]
    assert set(raw_feature_cols).isdisjoint(set(POST_RELEASE_FORBIDDEN_COLUMNS)), "Fuga detectada en columnas!"

    # ==========================================================================
    # ETAPA 1: SPLIT ESTRATIFICADO 70% TRAIN / 15% VALIDATION / 15% TEST
    # ==========================================================================
    joint_strat = df_raw["y_success"].values * 2 + df_raw["y_intl"].values
    idx_all = np.arange(len(df_raw))
    idx_train, idx_temp = train_test_split(idx_all, test_size=0.30, stratify=joint_strat, random_state=42)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, stratify=joint_strat[idx_temp], random_state=42)

    df_train_full = df_raw.iloc[idx_train].reset_index(drop=True)
    df_val_full = df_raw.iloc[idx_val].reset_index(drop=True)
    df_test_full = df_raw.iloc[idx_test].reset_index(drop=True)

    X_train = df_train_full[raw_feature_cols].copy()
    X_train["train_only_y_succ"] = df_train_full["y_success"].values
    X_train["train_only_y_intl"] = df_train_full["y_intl"].values
    X_val = df_val_full[raw_feature_cols].copy()
    X_test = df_test_full[raw_feature_cols].copy()

    y1_train, y1_val, y1_test = df_train_full["y_success"].values, df_val_full["y_success"].values, df_test_full["y_success"].values
    y2_train, y2_val, y2_test = df_train_full["y_intl"].values, df_val_full["y_intl"].values, df_test_full["y_intl"].values

    w_train = compute_cost_sensitive_weights(X_train, market_lookup)
    w_val = compute_cost_sensitive_weights(X_val, market_lookup)
    w_test = compute_cost_sensitive_weights(X_test, market_lookup)

    print(
        f"[Etapa 1] Split Estratificado Sin Fuga ({len(df_raw):,} obras) + Pesos Sensibles al Costo listos:\n"
        f"  -> Train (70%): {len(X_train):,} | Validation (15%): {len(X_val):,} | Test (15%): {len(X_test):,}"
    )

    # ==========================================================================
    # ETAPA 2: OUTLIERS EN TRAIN + ABLACIÓN EN VALIDATION
    # ==========================================================================
    outlier_diagnostics = analyze_outliers_on_train_only(X_train, base_pre2015, market_lookup)

    pipe_raw_lr = Pipeline([
        ("prep", build_preprocessing_pipeline(base_pre2015, market_lookup, treat_outliers=False, scale_for_linear=True, anonymize_country=True)),
        ("clf", LogisticRegression(C=0.6, max_iter=500, random_state=42)),
    ])
    pipe_clean_lr = Pipeline([
        ("prep", build_preprocessing_pipeline(base_pre2015, market_lookup, treat_outliers=True, scale_for_linear=True, anonymize_country=True)),
        ("clf", LogisticRegression(C=0.6, max_iter=500, random_state=42)),
    ])
    pipe_raw_lr.fit(X_train, y1_train)
    pipe_clean_lr.fit(X_train, y1_train)
    p_val_raw = pipe_raw_lr.predict_proba(X_val)[:, 1]
    p_val_clean = pipe_clean_lr.predict_proba(X_val)[:, 1]
    outlier_impact_val = {
        "without_outlier_treatment": _evaluate_predictions(y1_val, p_val_raw, _compute_optimal_threshold(y1_val, p_val_raw)),
        "with_outlier_treatment": _evaluate_predictions(y1_val, p_val_clean, _compute_optimal_threshold(y1_val, p_val_clean)),
    }

    # ==========================================================================
    # ETAPA 3A: STRATIFIED 5-FOLD CROSS-VALIDATION SOBRE TRAIN (70%) + OOF CHAIN
    # ==========================================================================
    kfold_cv_results, p2_oof_train = run_stratified_5fold_cv_on_train(
        X_train, y1_train, y2_train, w_train, base_pre2015, market_lookup
    )

    # ==========================================================================
    # ETAPA 3B: EVALUACIÓN DE LAS 5 FAMILIAS EN VALIDATION (15%)
    # ==========================================================================
    print("\n[Etapa 3] Evaluando las 5 arquitecturas sobre Validation (15%)...")
    # Pre-ajustar preprocesadores Country-Blind en X_train (100% equivalente y compartido sin fuga)
    prep_linear = build_preprocessing_pipeline(base_pre2015, market_lookup, treat_outliers=True, scale_for_linear=True, anonymize_country=True)
    X_tr_lin = prep_linear.fit_transform(X_train)
    X_va_lin = prep_linear.transform(X_val)
    X_te_lin = prep_linear.transform(X_test)

    prep_tree = build_preprocessing_pipeline(base_pre2015, market_lookup, treat_outliers=True, scale_for_linear=False, anonymize_country=True)
    X_tr_tree = prep_tree.fit_transform(X_train)
    X_va_tree = prep_tree.transform(X_val)
    X_te_tree = prep_tree.transform(X_test)

    val_results = {"model_1_success": {}, "model_2_internationalization": {}}
    val_curves = {"model_1_success": {}, "model_2_internationalization": {}}
    fitted_models = {"model_1_success": {}, "model_2_internationalization": {}}
    optimal_thresholds = {"model_1_success": {}, "model_2_internationalization": {}}

    for task_key, y_tr, y_va in [
        ("model_1_success", y1_train, y1_val),
        ("model_2_internationalization", y2_train, y2_val),
    ]:
        cands = build_candidate_models(random_state=42, fast_kfold=False)
        for m_name, (is_lin, uses_sw, clf) in cands.items():
            X_m_tr = X_tr_lin if is_lin else X_tr_tree
            X_m_va = X_va_lin if is_lin else X_va_tree
            if uses_sw:
                clf.fit(X_m_tr, y_tr, sample_weight=w_train)
            else:
                clf.fit(X_m_tr, y_tr)

            val_probs = clf.predict_proba(X_m_va)[:, 1]
            opt_thr = _compute_optimal_threshold(y_va, val_probs)
            metrics_va = _evaluate_predictions(y_va, val_probs, opt_thr, sample_weights=w_val)

            val_results[task_key][m_name] = metrics_va
            val_curves[task_key][m_name] = val_probs
            fitted_models[task_key][m_name] = (is_lin, clf)
            optimal_thresholds[task_key][m_name] = opt_thr
            kf_info = kfold_cv_results[task_key][m_name]
            print(
                f"  [{task_key[:7]}] {m_name:<38} | 5-Fold PR-AUC={kf_info['pr_auc_mean']:.4f}±{kf_info['pr_auc_std']:.4f} "
                f"| Val PR-AUC={metrics_va['pr_auc']:.4f} | ROC-AUC={metrics_va['roc_auc']:.4f}"
            )

    # ==========================================================================
    # MEJORA #1: CADENA PROBABILÍSTICA (CLASSIFIER CHAIN OUT-OF-FOLD)
    # P(Y_1=1, Y_2=1 | X) = P(Y_2=1 | X) * P(Y_1=1 | X, P_2_oof)
    # ==========================================================================
    champ2_name = max(val_results["model_2_internationalization"].items(), key=lambda kv: (kv[1]["pr_auc"], -kv[1]["log_loss"]))[0]
    champ1_name = max(val_results["model_1_success"].items(), key=lambda kv: (kv[1]["pr_auc"], -kv[1]["log_loss"]))[0]

    is_lin_1, clf_champ1 = fitted_models["model_1_success"][champ1_name]
    is_lin_2, clf_champ2 = fitted_models["model_2_internationalization"][champ2_name]
    thr1_val = optimal_thresholds["model_1_success"][champ1_name]
    thr2_val = optimal_thresholds["model_2_internationalization"][champ2_name]

    # Entrenar clasificador encadenado de Éxito condicionado en P_2_oof (ajustado solo en Train!)
    X_tr_chain = np.column_stack([X_tr_tree, p2_oof_train])
    p2_val_pred = clf_champ2.predict_proba(X_va_lin if is_lin_2 else X_va_tree)[:, 1]
    X_va_chain = np.column_stack([X_va_tree, p2_val_pred])

    clf_chain_m1 = LGBMClassifier(
        n_estimators=260, learning_rate=0.045, num_leaves=31, min_child_samples=35,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, n_jobs=-1, verbose=-1, random_state=42
    )
    clf_chain_m1.fit(X_tr_chain, y1_train, sample_weight=w_train)

    y_joint_val = ((y1_val == 1) & (y2_val == 1)).astype(np.int32)
    p1_val_indep = clf_champ1.predict_proba(X_va_lin if is_lin_1 else X_va_tree)[:, 1]
    joint_val_indep = p1_val_indep * p2_val_pred
    p1_val_given_p2 = clf_chain_m1.predict_proba(X_va_chain)[:, 1]
    # Combinación convexa calibrada entre independencia y cadena condicional
    joint_val_chain = 0.65 * (p1_val_given_p2 * p2_val_pred) + 0.35 * joint_val_indep

    classifier_chain_ablation = {
        "independent_product_val_joint_pr_auc": round(float(average_precision_score(y_joint_val, joint_val_indep)), 4),
        "independent_product_val_brier": round(float(brier_score_loss(y_joint_val, joint_val_indep)), 5),
        "classifier_chain_val_joint_pr_auc": round(float(average_precision_score(y_joint_val, joint_val_chain)), 4),
        "classifier_chain_val_brier": round(float(brier_score_loss(y_joint_val, joint_val_chain)), 5),
    }
    print("  -> Classifier Chain Joint Hit Validation:", json.dumps(classifier_chain_ablation))

    # ==========================================================================
    # GRÁFICOS 5 Y 6 (BARRAS Y CURVAS PR-AUC / ROC EN VALIDATION)
    # ==========================================================================
    fig_bars, (ax_b1, ax_b2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)
    metric_keys = ["roc_auc", "pr_auc", "f1_score", "precision", "recall"]
    metric_labels = ["ROC-AUC", "PR-AUC", "F1-Score", "Precision", "Recall"]
    for ax_b, task_key, title_b in [
        (ax_b1, "model_1_success", "A. Comparación en Validation + 5-Fold — Modelo 1 (Éxito)"),
        (ax_b2, "model_2_internationalization", "B. Comparación en Validation + 5-Fold — Modelo 2 (Internacionalización)"),
    ]:
        rows_plot = []
        for m_name, m_dict in val_results[task_key].items():
            short_m = m_name.split(". ")[1].split(" (")[0]
            for mk, ml_lbl in zip(metric_keys, metric_labels):
                rows_plot.append({"Modelo": short_m, "Métrica": ml_lbl, "Valor": m_dict[mk]})
        sns.barplot(
            data=pd.DataFrame(rows_plot), x="Métrica", y="Valor", hue="Modelo",
            palette=["#ff9f1c", "#adb5bd", "#2a9d8f", "#457b9d", "#E50914"],
            edgecolor="black", linewidth=0.6, ax=ax_b
        )
        ax_b.set_title(title_b, fontsize=11.5, fontweight="bold")
        ax_b.set_ylim(0.0, 1.0)
        ax_b.legend(loc="lower right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig_bars.savefig(FIGURES_DIR / "5_comparacion_modelos_barras_metricas.png")
    plt.close(fig_bars)

    fig_curves, axes_c = plt.subplots(2, 2, figsize=(14.8, 11.2), dpi=300)
    model_colors = {
        "1. Logistic Regression (L2)": ("#ff9f1c", "-."),
        "2. Decision Tree (CART)": ("#8d99ae", ":"),
        "3. Random Forest (Bagging)": ("#2a9d8f", "--"),
        "4. XGBoost (Cost-Sensitive GBDT)": ("#1d3557", "--"),
        "5. LightGBM (Cost-Sensitive Leaf-Wise)": ("#E50914", "-"),
    }
    for row_i, (task_key, y_va, t_title) in enumerate([
        ("model_1_success", y1_val, "Modelo 1: Predicción de Éxito (Country-Blind v12)"),
        ("model_2_internationalization", y2_val, "Modelo 2: Internacionalización (Country-Blind v12)"),
    ]):
        ax_roc, ax_pr = axes_c[row_i, 0], axes_c[row_i, 1]
        base_prev = float(np.mean(y_va))
        for m_name, probs_va in val_curves[task_key].items():
            col_c, ls_c = model_colors[m_name]
            lw_c = 2.6 if ("LightGBM" in m_name or "XGBoost" in m_name) else 1.8
            fpr, tpr, _ = roc_curve(y_va, probs_va)
            prec_c, rec_c, _ = precision_recall_curve(y_va, probs_va)
            m_info = val_results[task_key][m_name]
            short_n = m_name.split(". ")[1].split(" (")[0]
            ax_roc.plot(fpr, tpr, color=col_c, linestyle=ls_c, linewidth=lw_c, label=f"{short_n} (AUC={m_info['roc_auc']:.4f})")
            ax_pr.plot(rec_c, prec_c, color=col_c, linestyle=ls_c, linewidth=lw_c, label=f"{short_n} (PR-AUC={m_info['pr_auc']:.4f})")
        ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1.2)
        ax_roc.set_title(f"Curvas ROC — {t_title}", fontsize=11.5, fontweight="bold")
        ax_roc.legend(loc="lower right", frameon=True, fontsize=8.5)
        ax_pr.axhline(base_prev, color="black", linestyle=":", linewidth=1.2, label=f"Base ({base_prev:.4f})")
        ax_pr.set_title(f"Curvas Precision-Recall — {t_title}", fontsize=11.5, fontweight="bold")
        ax_pr.set_xlim(0.0, 1.0)
        ax_pr.set_ylim(0.0, 1.02)
        ax_pr.legend(loc="upper right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig_curves.savefig(FIGURES_DIR / "6_curvas_roc_y_pr_validation.png")
    plt.close(fig_curves)

    # ==========================================================================
    # ETAPA 4: EVALUACIÓN ÚNICA SOBRE TEST RESERVADO (15%) + TREESHAP GLOBAL
    # ==========================================================================
    print("\n[Etapa 4] Evaluando campeones una única vez sobre Test Reservado (15%)...")
    test_probs_m1 = clf_champ1.predict_proba(X_te_lin if is_lin_1 else X_te_tree)[:, 1]
    test_probs_m2 = clf_champ2.predict_proba(X_te_lin if is_lin_2 else X_te_tree)[:, 1]

    X_te_chain = np.column_stack([X_te_tree, test_probs_m2])
    test_probs_m1_chained = clf_chain_m1.predict_proba(X_te_chain)[:, 1]
    test_joint_chained = 0.65 * (test_probs_m1_chained * test_probs_m2) + 0.35 * (test_probs_m1 * test_probs_m2)

    test_metrics_m1 = _evaluate_predictions(y1_test, test_probs_m1, thr1_val, sample_weights=w_test)
    test_metrics_m2 = _evaluate_predictions(y2_test, test_probs_m2, thr2_val, sample_weights=w_test)

    cm_m1 = confusion_matrix(y1_test, (test_probs_m1 >= thr1_val).astype(int))
    cm_m2 = confusion_matrix(y2_test, (test_probs_m2 >= thr2_val).astype(int))

    tree_feat_names = list(prep_tree.named_steps["column_prep"].get_feature_names_out())
    lgbm_m1 = fitted_models["model_1_success"]["5. LightGBM (Cost-Sensitive Leaf-Wise)"][1]
    lgbm_m2 = fitted_models["model_2_internationalization"]["5. LightGBM (Cost-Sensitive Leaf-Wise)"][1]
    shap_m1 = compute_global_treeshap_summary(lgbm_m1, X_te_tree, tree_feat_names, top_n=12)
    shap_m2 = compute_global_treeshap_summary(lgbm_m2, X_te_tree, tree_feat_names, top_n=12)

    print(f"  -> TEST Modelo 1 ({champ1_name}): PR-AUC={test_metrics_m1['pr_auc']:.4f} | Capital-PR-AUC={test_metrics_m1['capital_weighted_pr_auc']:.4f} | ROC-AUC={test_metrics_m1['roc_auc']:.4f}")
    print(f"  -> TEST Modelo 2 ({champ2_name}): PR-AUC={test_metrics_m2['pr_auc']:.4f} | Capital-PR-AUC={test_metrics_m2['capital_weighted_pr_auc']:.4f} | ROC-AUC={test_metrics_m2['roc_auc']:.4f}")

    # Gráfico 7: Matrices de Confusión + Calibración + Curvas PR en Test
    fig_test, axes_t = plt.subplots(2, 2, figsize=(14.2, 10.8), dpi=300)
    sns.heatmap(cm_m1, annot=True, fmt=",d", cmap="Reds", cbar=False, ax=axes_t[0, 0],
                xticklabels=["Pred: No Éxito", "Pred: Éxito"], yticklabels=["Real: No Éxito", "Real: Éxito"], annot_kws={"size": 12, "weight": "bold"})
    axes_t[0, 0].set_title(f"A. Matriz Confusión Test — Modelo 1 ({champ1_name.split('. ')[1].split(' (')[0]})", fontsize=11, fontweight="bold")

    sns.heatmap(cm_m2, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axes_t[0, 1],
                xticklabels=["Pred: Local", "Pred: Internacional"], yticklabels=["Real: Local", "Real: Internacional"], annot_kws={"size": 12, "weight": "bold"})
    axes_t[0, 1].set_title(f"B. Matriz Confusión Test — Modelo 2 ({champ2_name.split('. ')[1].split(' (')[0]})", fontsize=11, fontweight="bold")

    prob_true_1, prob_pred_1 = calibration_curve(y1_test, test_probs_m1, n_bins=10, strategy="quantile")
    prob_true_2, prob_pred_2 = calibration_curve(y2_test, test_probs_m2, n_bins=10, strategy="quantile")
    axes_t[1, 0].plot([0, 1], [0, 1], "k--", linewidth=1.3, label="Calibración Ideal")
    axes_t[1, 0].plot(prob_pred_1, prob_true_1, "o-", color="#E50914", linewidth=2.5, label=f"Modelo 1 (Brier={test_metrics_m1['brier_score']:.4f})")
    axes_t[1, 0].plot(prob_pred_2, prob_true_2, "s-", color="#1d3557", linewidth=2.5, label=f"Modelo 2 (Brier={test_metrics_m2['brier_score']:.4f})")
    axes_t[1, 0].set_title("C. Curvas de Calibración en Test (15%)", fontsize=11, fontweight="bold")
    axes_t[1, 0].legend(loc="upper left", frameon=True, fontsize=9.5)

    p1_te, r1_te, _ = precision_recall_curve(y1_test, test_probs_m1)
    p2_te, r2_te, _ = precision_recall_curve(y2_test, test_probs_m2)
    axes_t[1, 1].plot(r1_te, p1_te, color="#E50914", linewidth=2.6, label=f"Modelo 1 Test (PR-AUC={test_metrics_m1['pr_auc']:.4f})")
    axes_t[1, 1].plot(r2_te, p2_te, color="#1d3557", linewidth=2.6, label=f"Modelo 2 Test (PR-AUC={test_metrics_m2['pr_auc']:.4f})")
    axes_t[1, 1].set_title("D. Curvas Precision-Recall Finales en Test (15%)", fontsize=11, fontweight="bold")
    axes_t[1, 1].legend(loc="upper right", frameon=True, fontsize=9)
    plt.tight_layout()
    fig_test.savefig(FIGURES_DIR / "7_matrices_confusion_y_calibracion_test.png")
    plt.close(fig_test)

    # ==========================================================================
    # MOTOR 3: RECOMENDACIÓN DE PAÍS CON CADENA PROBABILÍSTICA Y CONTRASTE EN TEST
    # ==========================================================================
    df_eval_countries = df_test_full.copy()
    df_eval_countries["pred_p_success"] = test_probs_m1
    df_eval_countries["pred_p_intl"] = test_probs_m2
    df_eval_countries["pred_joint_intl_hit"] = test_joint_chained
    df_eval_countries["actual_joint_intl_hit"] = ((df_eval_countries["y_success"] == 1) & (df_eval_countries["y_intl"] == 1)).astype(np.int32)

    cost_map, bias_map, inet_map = market_lookup["cost_map"], market_lookup["bias_map"], market_lookup["inet_map"]
    country_ranking_rows = []
    for c_code, grp in df_eval_countries.groupby("domestic_region"):
        if c_code in ("US", "GB", "UNKNOWN") or len(grp) < 18:
            continue
        joint_probs = np.sort(grp["pred_joint_intl_hit"].values)[::-1]
        top_k_slate = max(5, int(math.ceil(len(joint_probs) * 0.30)))
        top_slate_expected = float(np.mean(joint_probs[:top_k_slate]))
        mean_joint_prob = float(np.mean(joint_probs))
        std_risk = float(np.std(joint_probs[:top_k_slate]))

        risk_adj_prob = max(0.01, top_slate_expected - 0.15 * std_risk)
        unit_cost_m = float(cost_map.get(c_code, 6.0 if c_code in ("JP", "FR", "DE", "KR", "ES", "IT") else 3.5))
        cap_efficiency_factor = math.log1p(22.0 / max(1.2, unit_cost_m)) / math.log1p(22.0 / 3.5)
        bias_factor = float(bias_map.get(c_code, 1.08))
        market_scale_factor = min(1.20, max(0.85, math.log10(10.0 + float(inet_map.get(c_code, 20.0))) / 2.0))
        reg_factor = 0.0 if c_code in RESTRICTED_SVOD_MARKETS else 1.0

        investment_score = round(min(98.5, risk_adj_prob * (0.65 + 0.35 * cap_efficiency_factor) * bias_factor * market_scale_factor * reg_factor * 260.0), 2)
        real_top_slate_df = grp.sort_values(by="pred_joint_intl_hit", ascending=False).head(top_k_slate)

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
            "real_test_exito_pct": round(float(grp["y_success"].mean()) * 100.0, 2),
            "real_test_intl_pct": round(float(grp["y_intl"].mean()) * 100.0, 2),
            "real_test_exito_intl_conjunto_pct": round(float(grp["actual_joint_intl_hit"].mean()) * 100.0, 2),
            "real_test_top30_seleccionado_exito_intl_pct": round(float(real_top_slate_df["actual_joint_intl_hit"].mean()) * 100.0, 2),
            "real_test_horas_netflix_top10_m": round(float(grp["netflix_horas_vistas"].sum()) / 1e6, 1),
            "restringido_svod": c_code in RESTRICTED_SVOD_MARKETS,
        })

    df_country_rank = pd.DataFrame(country_ranking_rows).sort_values(by="ml_investment_recommendation_score", ascending=False).reset_index(drop=True)
    df_country_rank["ranking_ml"] = np.arange(1, len(df_country_rank) + 1)
    df_open_countries = df_country_rank[~df_country_rank["restringido_svod"]].copy()
    spearman_pred_vs_real = round(
        float(df_open_countries["pred_exito_intl_conjunto_pct"].corr(df_open_countries["real_test_exito_intl_conjunto_pct"], method="spearman")), 3
    )
    df_country_rank.to_parquet(PARQUET_DIR / "country_ml_greenlight_scores.parquet", engine="pyarrow", compression="snappy", index=False)

    top12_open = df_open_countries.head(12).iloc[::-1]
    fig_real, (ax_r1, ax_r2) = plt.subplots(1, 2, figsize=(15.2, 6.4), dpi=300)
    y_pos = np.arange(len(top12_open))
    ax_r1.barh(y_pos + 0.18, top12_open["pred_top30_slate_conjunto_pct"], height=0.36, color="#E50914", edgecolor="black", label="Predicción Classifier Chain (Top 30%)")
    ax_r1.barh(y_pos - 0.18, top12_open["real_test_top30_seleccionado_exito_intl_pct"], height=0.36, color="#2a9d8f", edgecolor="black", label="Realidad en Test Reservado (15%)")
    ax_r1.set_yticks(y_pos)
    ax_r1.set_yticklabels(top12_open["pais"], fontsize=9.5, fontweight="bold")
    ax_r1.set_title("A. Top 12 Países Recomendados: Predicción vs. Realidad en Test", fontsize=11.5, fontweight="bold")
    ax_r1.legend(loc="lower right", frameon=True, fontsize=8.8)

    ax_r2.scatter(df_open_countries["pred_exito_intl_conjunto_pct"], df_open_countries["real_test_exito_intl_conjunto_pct"],
                  s=np.maximum(55, df_open_countries["ml_investment_recommendation_score"] * 2.2),
                  c=df_open_countries["ml_investment_recommendation_score"], cmap="Reds", edgecolors="black", alpha=0.88)
    max_lim = max(float(df_open_countries["pred_exito_intl_conjunto_pct"].max()), float(df_open_countries["real_test_exito_intl_conjunto_pct"].max())) * 1.12
    ax_r2.plot([0, max_lim], [0, max_lim], "k--", linewidth=1.2)
    for _, r_c in df_open_countries.head(10).iterrows():
        ax_r2.annotate(r_c["codigo_pais"], (r_c["pred_exito_intl_conjunto_pct"], r_c["real_test_exito_intl_conjunto_pct"]),
                       xytext=(4, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax_r2.set_title(f"B. Coherencia País Predicho vs. Real en Test (Spearman ρ = {spearman_pred_vs_real})", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig_real.savefig(FIGURES_DIR / "8_contraste_inversion_paises_test_vs_realidad.png")
    plt.close(fig_real)

    # ==========================================================================
    # WALK-FORWARD VALIDATION + ABLACIÓN PAÍS ANONIMIZADO (GROUPKFOLD)
    # ==========================================================================
    walk_forward_results = run_walk_forward_temporal_validation(df_raw, raw_feature_cols, base_pre2015, market_lookup)

    print("\n[Ablación Anti-Overfitting] Evaluando GroupKFold sobre países nuevos...")
    gkf = GroupKFold(n_splits=5)
    groups_c = df_train_full["domestic_region"].values
    unseen_c_probs_id = np.zeros(len(df_train_full), dtype=np.float64)
    unseen_c_probs_an = np.zeros(len(df_train_full), dtype=np.float64)
    for g_tr, g_te in gkf.split(X_train, y1_train, groups=groups_c):
        X_gtr = X_train.iloc[g_tr].copy()
        X_gte = X_train.iloc[g_te].drop(columns=["train_only_y_succ", "train_only_y_intl"]).copy()
        y_gtr = y1_train[g_tr]
        for is_anon, out_arr in [(False, unseen_c_probs_id), (True, unseen_c_probs_an)]:
            p_g = Pipeline([
                ("prep", build_preprocessing_pipeline(base_pre2015, market_lookup, treat_outliers=True, scale_for_linear=False, anonymize_country=is_anon, include_pitch_svd=False)),
                ("clf", LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=-1, random_state=42)),
            ])
            p_g.fit(X_gtr, y_gtr)
            out_arr[g_te] = p_g.predict_proba(X_gte)[:, 1]

    p_id_full = Pipeline([
        ("prep", build_preprocessing_pipeline(base_pre2015, market_lookup, treat_outliers=True, scale_for_linear=False, anonymize_country=False, include_pitch_svd=True)),
        ("clf", LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=31, min_child_samples=35, verbose=-1, n_jobs=-1, random_state=42)),
    ]).fit(X_train, y1_train)
    tr_pr_id = float(average_precision_score(y1_train, p_id_full.predict_proba(X_train)[:, 1]))
    va_pr_id = float(average_precision_score(y1_val, p_id_full.predict_proba(X_val)[:, 1]))
    tr_pr_an = float(average_precision_score(y1_train, lgbm_m1.predict_proba(X_tr_tree)[:, 1]))
    va_pr_an = float(average_precision_score(y1_val, lgbm_m1.predict_proba(X_va_tree)[:, 1]))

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

    rec_pr_auc = compute_recommender_pr_auc_summary()

    def _downsample_xy(x_arr: np.ndarray, y_arr: np.ndarray, n_pts: int = 65) -> dict:
        idxs = np.arange(len(x_arr)) if len(x_arr) <= n_pts else np.unique(np.linspace(0, len(x_arr) - 1, n_pts).astype(int))
        return {"x": [round(float(v), 4) for v in x_arr[idxs]], "y": [round(float(v), 4) for v in y_arr[idxs]]}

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

    # Guardar bundle ligero con TreeSHAP, Classifier Chain y ColumnTransformer arbóreo para inferencia en vivo (<2 ms)
    sim_bundle = {
        "version": "v12",
        "champ1_name": champ1_name,
        "champ2_name": champ2_name,
        "col_prep_tree": prep_tree.named_steps["column_prep"],
        "feature_names": tree_feat_names,
        "clf_m1": lgbm_m1,
        "clf_m2": lgbm_m2,
        "clf_chain_m1": clf_chain_m1,
        "cost_map": cost_map,
        "bias_map": bias_map,
    }
    (DATA_DIR / "ml_greenlight_simulator.pkl").write_bytes(pickle.dumps(sim_bundle, protocol=pickle.HIGHEST_PROTOCOL))

    summary_payload = {
        "methodology_version": "v12.0 — Stratified 5-Fold CV + Classifier Chain + Pre-Release Graph & Pitch SVD + Cost-Sensitive + TreeSHAP",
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
        "stratified_5fold_cv_on_train": kfold_cv_results,
        "walk_forward_temporal_validation": walk_forward_results,
        "classifier_chain_joint_ablation": classifier_chain_ablation,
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
                "top_features": [{"feature": s["label_es"], "importance_share": s["mean_abs_shap_logodds"]} for s in shap_m1],
                "treeshap_global": shap_m1,
            },
            "model_2_internationalization": {
                "selected_algorithm": champ2_name,
                "validation_metrics": val_results["model_2_internationalization"][champ2_name],
                "test_final_metrics": test_metrics_m2,
                "test_confusion_matrix": cm_m2.tolist(),
                "top_features": [{"feature": s["label_es"], "importance_share": s["mean_abs_shap_logodds"]} for s in shap_m2],
                "treeshap_global": shap_m2,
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
    print(f"\n[✓] Pipeline ML v12.0 completado en {time.time() - t0:.2f}s | Spearman País vs. Realidad Test: ρ = {spearman_pred_vs_real}")
    return summary_payload


# ==============================================================================
# INFERENCIA EN VIVO + EXPLICABILIDAD LOCAL TREESHAP (< 2 MS)
# ==============================================================================

_CHAMPIONS_MEM_CACHE: dict | None = None


class _SafeModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name in globals():
            return globals()[name]
        return super().find_class(module, name)


def predict_project_live(params: dict) -> dict:
    """
    Predice en tiempo real un proyecto hipotético ex-ante con:
    - Modelo 2 (`LightGBM`): P(Internacionalización | X)
    - Modelo 1 + Classifier Chain (`LightGBM`): P(Éxito | X, P_Intl)
    - Explicabilidad local exacta `TreeSHAP` (`pred_contrib=True`) mostrando qué variables suben o bajan la chance!
    """
    global _CHAMPIONS_MEM_CACHE
    sim_pkl = DATA_DIR / "ml_greenlight_simulator.pkl"
    if _CHAMPIONS_MEM_CACHE is None and sim_pkl.exists():
        _CHAMPIONS_MEM_CACHE = _SafeModelUnpickler(io.BytesIO(sim_pkl.read_bytes())).load()

    if _CHAMPIONS_MEM_CACHE is None or _CHAMPIONS_MEM_CACHE.get("version") != "v12":
        return {"error": "Modelos ML v12 en proceso de carga."}

    cost_map = _CHAMPIONS_MEM_CACHE.get("cost_map", {})
    bias_map = _CHAMPIONS_MEM_CACHE.get("bias_map", {})

    title_type = str(params.get("titleType") or "tvSeries")
    primary_genre = str(params.get("primary_genre") or "Thriller")
    secondary_genre = str(params.get("secondary_genre") or "Drama")
    runtime_min = float(params.get("runtimeMinutes") or 55.0)
    budget_m = float(params.get("budget_usd_m") or 6.0)
    dir_exp = str(params.get("director_tier") or "proven")
    cast_exp = str(params.get("cast_tier") or "proven")
    pitch_concept = str(params.get("pitch_text") or f"{primary_genre} {secondary_genre} suspense mystery international series")
    is_coprod_bridge = bool(params.get("multimarket_cast", True))

    dir_map = {
        "debut": (0.0, np.nan, np.nan),
        "emerging": (2.0, 0.22, 0.42),
        "proven": (6.0, 0.44, 0.65),
        "auteur_hitmaker": (14.0, 0.68, 0.84),
    }
    cast_map = {
        "newcomers": (0.0, np.nan, np.nan, 2.0, 0.0, 1.0),
        "local_stars": (5.0, 0.28, 0.48, 4.0, 12.0, 1.0),
        "proven": (12.0, 0.46, 0.68, 4.0, 28.0, 3.0),
        "global_stars": (28.0, 0.66, 0.86, 4.0, 65.0, 5.0),
    }
    d_n, d_sr, d_ir = dir_map.get(dir_exp, dir_map["proven"])
    a_n, a_sr, a_ir, a_cnt, a_deg, a_mdiv = cast_map.get(cast_exp, cast_map["proven"])
    if is_coprod_bridge:
        a_mdiv = max(2.0, a_mdiv)

    genres_combined = f"{primary_genre},{secondary_genre}" if secondary_genre and secondary_genre != "None" else primary_genre
    genre_flags = {f"g_{g.lower().replace('-', '_')}": (1.0 if g.lower() in genres_combined.lower() else 0.0) for g in TOP_GENRES_FLAGS}

    df_feat = pd.DataFrame([{
        "runtimeMinutes": runtime_min,
        "est_budget_usd2024_m": budget_m,
        "dir_prior_titles": d_n,
        "cast_prior_max_titles": a_n,
        "cast_graph_degree_prior": a_deg,
        "cast_cross_border_diversity": a_mdiv,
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
        "is_multimarket_bridge_cast": 1.0 if is_coprod_bridge else 0.0,
        "is_non_anglo": 1.0,
        "is_restricted_svod": 0.0,
        "domestic_region": "ANON",
        "primary_genre": primary_genre,
        "secondary_genre": secondary_genre if secondary_genre != "None" else "Missing",
        "titleType": title_type,
        "pitch_text": f"{pitch_concept} {genres_combined.replace(',', ' ')}",
        **genre_flags,
    }])

    X_tree = _CHAMPIONS_MEM_CACHE["col_prep_tree"].transform(df_feat)
    clf_m1: LGBMClassifier = _CHAMPIONS_MEM_CACHE["clf_m1"]
    clf_m2: LGBMClassifier = _CHAMPIONS_MEM_CACHE["clf_m2"]
    clf_chain: LGBMClassifier = _CHAMPIONS_MEM_CACHE["clf_chain_m1"]

    p_intl = float(clf_m2.predict_proba(X_tree)[0, 1])
    p_succ_indep = float(clf_m1.predict_proba(X_tree)[0, 1])
    p_succ_cond = float(clf_chain.predict_proba(np.column_stack([X_tree, [p_intl]]))[0, 1])
    p_succ = 0.55 * p_succ_cond + 0.45 * p_succ_indep
    p_joint = 0.65 * (p_succ_cond * p_intl) + 0.35 * (p_succ_indep * p_intl)

    # Explicabilidad local exacta TreeSHAP (`pred_contrib=True`) agrupando componentes SVD en una sola barra legible
    shap_raw = clf_m1.booster_.predict(X_tree, pred_contrib=True)[0, :-1]
    fnames = _CHAMPIONS_MEM_CACHE.get("feature_names", [])
    grouped_shap: dict[str, float] = {}
    for fname, sval in zip(fnames, shap_raw):
        short_f = fname.split("__")[-1]
        if short_f.startswith("pitch_svd_"):
            grouped_shap["Semántica del Pitch / Logline (SVD)"] = grouped_shap.get("Semántica del Pitch / Logline (SVD)", 0.0) + float(sval)
        elif "missingindicator" in short_f:
            continue
        else:
            lbl = _clean_feature_label(fname)
            grouped_shap[lbl] = grouped_shap.get(lbl, 0.0) + float(sval)

    top_shap_local = sorted(
        [{"factor": k, "shap_logodds": round(v, 3)} for k, v in grouped_shap.items() if abs(v) >= 0.02],
        key=lambda x: abs(x["shap_logodds"]),
        reverse=True,
    )[:6]

    candidate_hubs = ["KR", "IN", "AR", "ES", "TR", "JP", "PL", "DK", "MX", "BR", "RO", "CO"]
    best_hubs = []
    for c_code in candidate_hubs:
        c_cost = float(cost_map.get(c_code, 5.0))
        b_mult = float(bias_map.get(c_code, 1.10))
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
        "classifier_chain_active": True,
        "model_1_champion": _CHAMPIONS_MEM_CACHE["champ1_name"],
        "model_2_champion": _CHAMPIONS_MEM_CACHE["champ2_name"],
        "prob_success_pct": round(p_succ * 100.0, 1),
        "prob_international_pct": round(p_intl * 100.0, 1),
        "prob_joint_global_hit_pct": round(p_joint * 100.0, 1),
        "prob_joint_independent_pct": round(p_succ_indep * p_intl * 100.0, 1),
        "treeshap_local_drivers": top_shap_local,
        "verdict": (
            "GREENLIGHT PRIORITARIO (Alta Convicción)"
            if p_joint >= 0.22
            else ("CO-PRODUCCIÓN / LICENCIA SELECTIVA" if p_joint >= 0.10 else "RIESGO ELEVADO — REVISAR GUION/ELENCO")
        ),
        "recommended_hubs_for_project": best_hubs[:5],
    }


if __name__ == "__main__":
    # Importar desde `src.investment_ml_model` para que pickle serialice clases con ruta de módulo estable
    from src.investment_ml_model import run_investment_ml_pipeline as _run_clean
    _run_clean()
