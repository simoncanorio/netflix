"""
ETAPA 5: Sistema Recomendador de Contenido Internacional (Cross-Border Affinity Engine v8.0).
Mejoras clave v8.0:
1. Doble Espacio Vectorial L2 Balanceado (Meta-TFIDF 100% cobertura + Sinopsis-TFIDF separado):
   Elimina la asimetría de longitud entre los ~1,300 títulos con sinopsis cacheada y los ~65,000 títulos
   del long-tail, garantizando norma unitaria idéntica en metadatos para todo el catálogo.
2. Embeddings Semánticos Latentes (TruncatedSVD 96d) + Diversificación MMR.
3. Índice invertido O(1) de actores -> filas y caché binaria sub-segundo en output/cache/.
"""

from pathlib import Path
import json
import pickle
import duckdb
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, PARQUET_DIR, PARQUET_FILES, CACHE_DIR
from src.paises import formatear_pais, obtener_nombre_pais
from src.actor_graph import ActorAffinityGraph
from src.tmdb_client import traducir_generos

SPANISH_STOP_WORDS = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un", "para",
    "con", "no", "una", "su", "al", "lo", "como", "más", "mas", "pero", "sus", "le", "ya",
    "o", "este", "sí", "si", "porque", "esta", "entre", "cuando", "muy", "sin", "sobre",
    "también", "tambien", "me", "hasta", "hay", "donde", "quien", "desde", "todo", "nos",
    "durante", "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos",
    "e", "esto", "mí", "antes", "algunos", "qué", "unos", "yo", "otro", "otras", "otra",
    "él", "tanto", "esa", "estos", "mucho", "quienes", "nada", "muchos", "cual", "poco",
    "ella", "estar", "estas", "algunas", "algo", "nosotros", "mi", "mis", "tú", "te", "ti",
    "tu", "tus", "ellas", "nosotras", "vosostros", "vosostras", "os", "mío", "mía", "míos",
    "es", "son", "fue", "era", "han", "ha", "ser", "tiene", "tras", "vida", "años", "historia"
}
BILINGUAL_STOP_WORDS = list(set(ENGLISH_STOP_WORDS).union(SPANISH_STOP_WORDS))


class CrossBorderRecommender:
    def __init__(self, master_parquet_path: Path | None = None, min_votes: int = 500, use_disk_cache: bool = True):
        self.path = master_parquet_path or PARQUET_FILES["master"]
        self.min_votes = min_votes
        self.df = None
        self.tconst_to_idx: dict[str, int] = {}
        self.actor_to_row_indices: dict[str, np.ndarray] = {}
        # Sub-espacio A: Metadatos estructurados (100% cobertura uniforme en los 66k títulos)
        self.meta_vectorizer: TfidfVectorizer | None = None
        self.meta_tfidf = None
        # Sub-espacio B: Sinopsis NLP bilingüe (bonus semántico sin diluir norma de joyas no cacheadas)
        self.syn_vectorizer: TfidfVectorizer | None = None
        self.syn_tfidf = None
        self.has_synopsis_mask: np.ndarray | None = None
        # Alias compatible, Embeddings Latentes SVD 96d y Filtrado Colaborativo Real (MovieLens 64d)
        self.tfidf_matrix = None
        self.vectorizer = None
        self.svd_model: TruncatedSVD | None = None
        self.lsa_matrix: np.ndarray | None = None
        self.cf_matrix: np.ndarray | None = None
        self.has_cf_mask: np.ndarray | None = None
        self.actor_graph = ActorAffinityGraph(use_disk_cache=use_disk_cache)
        self._load_and_index(use_disk_cache=use_disk_cache)

    def _load_and_index(self, use_disk_cache: bool = True):
        cast_p = PARQUET_FILES["cast"]
        has_cast = cast_p.exists()
        cf_p = PARQUET_DIR / "movielens_cf_embeddings.parquet"
        has_cf = cf_p.exists()
        tmdb_cache_path = DATA_DIR / "tmdb_titles_cache.json"

        sig = f"v9_{self.path.stat().st_mtime_ns}_{cast_p.stat().st_mtime_ns if has_cast else 0}_{cf_p.stat().st_mtime_ns if has_cf else 0}_{self.min_votes}"
        cache_file = CACHE_DIR / f"recommender_v9_{self.min_votes}.pkl"

        if use_disk_cache and cache_file.exists():
            try:
                cached = pickle.loads(cache_file.read_bytes())
                if cached.get("sig") == sig:
                    self.df = cached["df"]
                    self.tconst_to_idx = cached["tconst_to_idx"]
                    self.actor_to_row_indices = cached["actor_to_row_indices"]
                    self.meta_vectorizer = cached["meta_vectorizer"]
                    self.meta_tfidf = cached["meta_tfidf"]
                    self.syn_vectorizer = cached["syn_vectorizer"]
                    self.syn_tfidf = cached["syn_tfidf"]
                    self.has_synopsis_mask = cached["has_synopsis_mask"]
                    self.svd_model = cached["svd_model"]
                    self.lsa_matrix = cached["lsa_matrix"]
                    self.cf_matrix = cached.get("cf_matrix")
                    self.has_cf_mask = cached.get("has_cf_mask")
                    self.tfidf_matrix = self.meta_tfidf
                    self.vectorizer = self.meta_vectorizer
                    print(f"[Etapa 5] Motor Híbrido v9 (Dual TF-IDF + SVD + Filtrado Colaborativo MovieLens + Grafo O(1)) cargado desde caché ({len(self.df):,} títulos).")
                    return
            except Exception:
                pass

        print(f"\n[Etapa 5] Indexando motor recomendador v8 (Dual L2 sin sesgo de cobertura) desde {self.path.name}...")
        con = duckdb.connect()
        if has_cast:
            query = f"""
            SELECT 
                m.tconst, m.primaryTitle, m.titleType, m.startYear, m.runtimeMinutes,
                m.genres, m.domestic_region, m.num_regiones, m.bayesian_rating, m.numVotes,
                m.in_netflix_top10, m.netflix_horas_vistas,
                COALESCE(c.actors_str, '') AS actors_str,
                COALESCE(c.directors_str, '') AS directors_str
            FROM '{self.path.as_posix()}' m
            LEFT JOIN '{cast_p.as_posix()}' c ON m.tconst = c.tconst
            WHERE m.numVotes >= {self.min_votes}
              AND m.domestic_region NOT IN ('UNKNOWN', 'XWW', 'XWG')
            """
        else:
            query = f"""
            SELECT 
                tconst, primaryTitle, titleType, startYear, runtimeMinutes,
                genres, domestic_region, num_regiones, bayesian_rating, numVotes,
                in_netflix_top10, netflix_horas_vistas,
                '' AS actors_str, '' AS directors_str
            FROM '{self.path.as_posix()}'
            WHERE numVotes >= {self.min_votes}
              AND domestic_region NOT IN ('UNKNOWN', 'XWW', 'XWG')
            """
        self.df = con.execute(query).df().reset_index(drop=True)
        con.close()
        self.tconst_to_idx = dict(zip(self.df["tconst"], self.df.index))

        inv_map: dict[str, list[int]] = {}
        for row_idx, raw_act in enumerate(self.df["actors_str"].tolist()):
            if raw_act:
                for a in raw_act.split(","):
                    a_clean = a.strip().lower()
                    if a_clean and a_clean != "nan":
                        inv_map.setdefault(a_clean, []).append(row_idx)
        self.actor_to_row_indices = {k: np.array(v, dtype=np.int32) for k, v in inv_map.items()}

        # 1. Sub-espacio A: Metadatos Estructurados Uniformes (presentes al 100% en las 66,408 obras)
        actors_tokens = self.df["actors_str"].str.replace(", ", " ").str.replace(" ", "_")
        directors_tokens = self.df["directors_str"].str.replace(", ", " ").str.replace(" ", "_")
        decade_tokens = "dec_" + ((self.df["startYear"].fillna(2010).astype(int) // 10) * 10).astype(str)
        runtime_tokens = np.where(self.df["runtimeMinutes"].fillna(100) < 95, "rt_short", "rt_standard")

        meta_soup = (
            (self.df["genres"].fillna("").str.replace(",", " ") + " ") * 2 +
            self.df["titleType"].astype(str) + " " +
            "orig_" + self.df["domestic_region"].astype(str) + " " +
            decade_tokens + " " +
            pd.Series(runtime_tokens) + " " +
            actors_tokens.fillna("") + " " +
            directors_tokens.fillna("")
        )
        self.meta_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=30000,
            norm="l2",
            token_pattern=r"(?u)\b\w\w+\b"
        )
        self.meta_tfidf = self.meta_vectorizer.fit_transform(meta_soup)
        self.tfidf_matrix = self.meta_tfidf
        self.vectorizer = self.meta_vectorizer

        # 2. Sub-espacio B: Sinopsis NLP separada (no diluye la norma L2 de los títulos sin sinopsis en caché)
        synopsis_map = {}
        if tmdb_cache_path.exists():
            try:
                raw_cache = json.loads(tmdb_cache_path.read_text(encoding="utf-8"))
                for tc, info in raw_cache.items():
                    if isinstance(info, dict):
                        ov = info.get("overview_es") or info.get("overview") or ""
                        if ov:
                            synopsis_map[tc] = str(ov)
            except Exception:
                pass

        syn_series = self.df["tconst"].map(synopsis_map).fillna("")
        self.has_synopsis_mask = (syn_series.str.len() > 15).values
        self.syn_vectorizer = TfidfVectorizer(
            stop_words=BILINGUAL_STOP_WORDS,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=12000,
            norm="l2",
            token_pattern=r"(?u)\b\w\w+\b"
        )
        self.syn_tfidf = self.syn_vectorizer.fit_transform(
            syn_series + " " + self.df["genres"].fillna("").str.replace(",", " ")
        )

        # 3. Embeddings Latentes SVD 96d sobre el espacio uniforme para similitud conceptual y MMR
        n_comp = min(96, max(16, self.meta_tfidf.shape[1] - 2))
        self.svd_model = TruncatedSVD(n_components=n_comp, random_state=42)
        lsa_raw = self.svd_model.fit_transform(self.meta_tfidf).astype(np.float32)
        self.lsa_matrix = normalize(lsa_raw, norm="l2", axis=1)

        # 4. Cargar Embeddings de Filtrado Colaborativo Real (MovieLens 64d)
        if has_cf:
            try:
                cf_df = pd.read_parquet(cf_p)
                cf_cols = [c for c in cf_df.columns if c.startswith("cf_")]
                cf_dim = len(cf_cols)
                self.cf_matrix = np.zeros((len(self.df), cf_dim), dtype=np.float32)
                self.has_cf_mask = np.zeros(len(self.df), dtype=bool)
                cf_vals = cf_df[cf_cols].values.astype(np.float32)
                for tc, vec in zip(cf_df["tconst"].tolist(), cf_vals):
                    r_idx = self.tconst_to_idx.get(tc)
                    if r_idx is not None:
                        self.cf_matrix[r_idx] = vec
                        self.has_cf_mask[r_idx] = True
                print(f"  -> Filtrado Colaborativo Real integrado: {int(self.has_cf_mask.sum()):,} títulos con vectores de usuarios reales MovieLens ({cf_dim}d).")
            except Exception as e:
                print(f"  -> Aviso cargando CF MovieLens: {e}")

        print(f"  -> Dual TF-IDF (Meta {self.meta_tfidf.shape[1]:,} cols 100% uniforme + Sinopsis {int(self.has_synopsis_mask.sum()):,} obras) + SVD ({n_comp}d) listos.")

        if use_disk_cache:
            try:
                cache_file.write_bytes(pickle.dumps({
                    "sig": sig,
                    "df": self.df,
                    "tconst_to_idx": self.tconst_to_idx,
                    "actor_to_row_indices": self.actor_to_row_indices,
                    "meta_vectorizer": self.meta_vectorizer,
                    "meta_tfidf": self.meta_tfidf,
                    "syn_vectorizer": self.syn_vectorizer,
                    "syn_tfidf": self.syn_tfidf,
                    "has_synopsis_mask": self.has_synopsis_mask,
                    "svd_model": self.svd_model,
                    "lsa_matrix": self.lsa_matrix,
                    "cf_matrix": self.cf_matrix,
                    "has_cf_mask": self.has_cf_mask
                }, protocol=pickle.HIGHEST_PROTOCOL))
            except Exception:
                pass

    def _apply_mmr_diversification(self, final_scores: np.ndarray, top_k: int, lambda_param: float = 0.80) -> list[int]:
        pool_size = min(len(final_scores), max(top_k * 3, 45))
        cand_indices = np.argsort(final_scores)[::-1][:pool_size]
        cand_indices_valid = [int(idx) for idx in cand_indices if final_scores[idx] > -100.0]
        if len(cand_indices_valid) <= top_k or self.lsa_matrix is None:
            return cand_indices_valid[:top_k]

        cand_arr = np.array(cand_indices_valid, dtype=np.int32)
        rel_scores = final_scores[cand_arr].astype(np.float32)
        r_min, r_max = float(rel_scores.min()), float(rel_scores.max())
        rel_norm = (rel_scores - r_min) / (r_max - r_min) if (r_max - r_min > 1e-6) else np.ones_like(rel_scores)

        cand_vecs = self.lsa_matrix[cand_arr]
        selected_local = [0]
        remaining = set(range(1, len(cand_arr)))

        while len(selected_local) < top_k and remaining:
            rem_list = list(remaining)
            sim_to_selected = np.max(cand_vecs[rem_list] @ cand_vecs[selected_local].T, axis=1)
            mmr_vals = lambda_param * rel_norm[rem_list] - (1.0 - lambda_param) * sim_to_selected
            best_pos = rem_list[int(np.argmax(mmr_vals))]
            selected_local.append(best_pos)
            remaining.remove(best_pos)

        return [int(cand_arr[i]) for i in selected_local]

    def recommend(self, query_title: str, top_k: int = 5, force_cross_border: bool = True, diversify_mmr: bool = True) -> pd.DataFrame:
        q_clean = query_title.strip().lower()
        exact_matches = self.df[self.df["primaryTitle"].str.lower() == q_clean]
        matches = exact_matches if not exact_matches.empty else self.df[
            self.df["primaryTitle"].str.contains(query_title, case=False, na=False, regex=False)
        ]
        if matches.empty:
            return pd.DataFrame()

        seed = matches.sort_values(by="numVotes", ascending=False).iloc[0]
        seed_idx = int(seed.name)
        source_country_code = seed["domestic_region"]
        source_country_full = formatear_pais(source_country_code)

        meta_sim = cosine_similarity(self.meta_tfidf[seed_idx], self.meta_tfidf).flatten()
        latent_sim = np.clip(self.lsa_matrix @ self.lsa_matrix[seed_idx], 0.0, 1.0) if self.lsa_matrix is not None else meta_sim

        # Si el título semilla tiene sinopsis real, sumar similitud de trama únicamente entre pares con sinopsis sin castigar al resto
        if self.has_synopsis_mask is not None and self.has_synopsis_mask[seed_idx]:
            syn_sim = cosine_similarity(self.syn_tfidf[seed_idx], self.syn_tfidf).flatten()
            sim_scores = np.where(
                self.has_synopsis_mask,
                0.55 * meta_sim + 0.25 * latent_sim + 0.20 * syn_sim,
                0.70 * meta_sim + 0.30 * latent_sim
            )
        else:
            sim_scores = 0.70 * meta_sim + 0.30 * latent_sim

        # Integrar Filtrado Colaborativo Real (MovieLens) cuando la semilla y el candidato tienen historial de usuarios
        if self.cf_matrix is not None and self.has_cf_mask is not None and self.has_cf_mask[seed_idx]:
            cf_sim = np.clip(self.cf_matrix @ self.cf_matrix[seed_idx], 0.0, 1.0)
            sim_scores = np.where(self.has_cf_mask, 0.58 * sim_scores + 0.42 * cf_sim, sim_scores)

        if force_cross_border:
            same_country_mask = (self.df["domestic_region"] == source_country_code).values
            sim_scores[same_country_mask] *= 0.15

        sim_scores[seed_idx] = 0.0
        reach_factor = np.minimum(self.df["num_regiones"].values / 15.0, 1.0)
        netflix_boost = np.where(self.df["in_netflix_top10"] == 1, 0.04, 0.0)

        final_scores = (
            0.52 * sim_scores +
            0.34 * (self.df["bayesian_rating"].values / 10.0) +
            0.10 * reach_factor +
            netflix_boost
        )
        final_scores[seed_idx] = -999.0

        top_indices = (
            self._apply_mmr_diversification(final_scores, top_k=top_k, lambda_param=0.82)
            if diversify_mmr else list(np.argsort(final_scores)[::-1][:top_k])
        )

        rec_df = self.df.iloc[top_indices][
            ["tconst", "primaryTitle", "titleType", "domestic_region", "startYear", "runtimeMinutes", "genres", "bayesian_rating", "num_regiones", "in_netflix_top10", "netflix_horas_vistas", "actors_str"]
        ].copy()

        rec_df["pais_origen"] = rec_df["domestic_region"].apply(formatear_pais)
        rec_df["match_score"] = np.round(final_scores[top_indices], 3)
        rec_df["top10_netflix"] = rec_df["in_netflix_top10"].map({1: "★ Hit Global", 0: "Catálogo"})
        rec_df["explanation"] = f"Similar a '{seed['primaryTitle']}' ({source_country_full})"
        return rec_df

    def recommend_by_profile(self, user_profile: dict, top_k: int = 10, only_hidden_gems: bool = False, diversify_mmr: bool = True) -> pd.DataFrame:
        genres_profile = user_profile.get("genres", {})
        countries_profile = user_profile.get("countries", {})
        actors_profile = user_profile.get("actors", {})
        interacted_tconsts = set(user_profile.get("interacted_tconsts", []))
        disliked_tconsts = set(user_profile.get("disliked_tconsts", []))

        pos_genres = {g: w for g, w in genres_profile.items() if w > 0.2}
        neg_genres = {g: abs(w) for g, w in genres_profile.items() if w < -0.5}
        pos_countries = {c: w for c, w in countries_profile.items() if w > 0.2}
        pos_actors = {a: w for a, w in actors_profile.items() if w > 0.2}

        suggested_co_actors = self.actor_graph.propagate_actor_affinity(pos_actors, decay_hop=0.35, top_k_neighbors=8)

        query_tokens = []
        for g, w in sorted(pos_genres.items(), key=lambda x: x[1], reverse=True)[:5]:
            query_tokens.append((f"{g} ") * max(1, min(int(round(w)), 5)))
        for c, w in sorted(pos_countries.items(), key=lambda x: x[1], reverse=True)[:3]:
            query_tokens.append((f"orig_{c} ") * max(1, min(int(round(w)), 4)))
        for a, w in sorted(pos_actors.items(), key=lambda x: x[1], reverse=True)[:4]:
            query_tokens.append((f"{a.replace(' ', '_')} ") * max(1, min(int(round(w / 2.5)), 4)))
        for co_a in list(suggested_co_actors.keys())[:3]:
            query_tokens.append(f"{co_a.replace(' ', '_')} ")

        profile_query = " ".join(query_tokens).strip() or "Drama Crime Thriller"

        user_vec = self.meta_vectorizer.transform([profile_query])
        meta_sim = cosine_similarity(user_vec, self.meta_tfidf).flatten()

        if self.svd_model is not None and self.lsa_matrix is not None:
            user_lsa = self.svd_model.transform(user_vec).astype(np.float32)
            norm_val = np.linalg.norm(user_lsa)
            if norm_val > 1e-6:
                user_lsa = (user_lsa / norm_val).flatten()
                latent_sim = np.clip(self.lsa_matrix @ user_lsa, 0.0, 1.0)
                sim_scores = 0.72 * meta_sim + 0.28 * latent_sim
            else:
                sim_scores = meta_sim
        else:
            sim_scores = meta_sim

        # Señal de Filtrado Colaborativo Real (MovieLens) a partir de los títulos favoritos/guardados del usuario
        cf_boost = np.zeros(len(self.df), dtype=np.float32)
        if self.cf_matrix is not None and self.has_cf_mask is not None:
            positive_seed_ids = list(dict.fromkeys(
                list(user_profile.get("my_list", [])) +
                list(user_profile.get("liked_tconsts", [])) +
                list(interacted_tconsts)
            ))
            cf_seed_idxs = [
                self.tconst_to_idx[tc] for tc in positive_seed_ids
                if tc in self.tconst_to_idx and self.has_cf_mask[self.tconst_to_idx[tc]]
            ]
            if cf_seed_idxs:
                u_cf = self.cf_matrix[cf_seed_idxs].mean(axis=0)
                u_cf_norm = np.linalg.norm(u_cf)
                if u_cf_norm > 1e-6:
                    u_cf = u_cf / u_cf_norm
                    raw_cf = np.clip(self.cf_matrix @ u_cf, 0.0, 1.0)
                    max_cf = float(np.max(raw_cf))
                    cf_boost = (raw_cf / max_cf) if max_cf > 1e-6 else raw_cf

        actor_boost = np.zeros(len(self.df), dtype=np.float32)
        if pos_actors:
            for actor_name, weight in sorted(pos_actors.items(), key=lambda x: x[1], reverse=True)[:6]:
                row_idxs = self.actor_to_row_indices.get(actor_name.lower())
                if row_idxs is not None and len(row_idxs) > 0:
                    actor_boost[row_idxs] += min(0.40, weight * 0.06)

        if suggested_co_actors:
            for co_actor_name, info in suggested_co_actors.items():
                row_idxs = self.actor_to_row_indices.get(co_actor_name.lower())
                if row_idxs is not None and len(row_idxs) > 0:
                    actor_boost[row_idxs] += min(0.22, info["score"] * 0.04)

        neg_penalty = np.zeros(len(self.df), dtype=np.float32)
        for ng, nw in list(neg_genres.items())[:4]:
            n_mask = self.df["genres"].str.contains(ng, case=False, na=False, regex=False).values
            neg_penalty[n_mask] += min(0.25, nw * 0.03)

        excluded_all = interacted_tconsts.union(disliked_tconsts)
        if excluded_all:
            interacted_mask = self.df["tconst"].isin(excluded_all).values
            sim_scores[interacted_mask] = 0.0
            actor_boost[interacted_mask] = 0.0
            cf_boost[interacted_mask] = 0.0

        if only_hidden_gems:
            gem_mask = (self.df["bayesian_rating"] >= 6.8) & (self.df["numVotes"] <= 80_000)
            final_scores = (
                0.32 * sim_scores +
                0.36 * (self.df["bayesian_rating"].values / 10.0) +
                0.14 * actor_boost +
                0.08 * cf_boost +
                0.10 * np.where(gem_mask, 0.20, 0.0) -
                neg_penalty
            )
            final_scores[~gem_mask] *= 0.1
        else:
            reach_factor = np.minimum(self.df["num_regiones"].values / 15.0, 1.0)
            netflix_boost = np.where(self.df["in_netflix_top10"] == 1, 0.04, 0.0)
            final_scores = (
                0.36 * sim_scores +
                0.26 * (self.df["bayesian_rating"].values / 10.0) +
                0.16 * actor_boost +
                0.14 * cf_boost +
                0.04 * reach_factor +
                netflix_boost -
                neg_penalty
            )

        if excluded_all:
            ex_mask = self.df["tconst"].isin(excluded_all).values
            final_scores[ex_mask] = -999.0

        top_indices = (
            self._apply_mmr_diversification(final_scores, top_k=top_k, lambda_param=0.78)
            if diversify_mmr else list(np.argsort(final_scores)[::-1][:top_k])
        )

        rec_df = self.df.iloc[top_indices][
            ["tconst", "primaryTitle", "titleType", "domestic_region", "startYear", "runtimeMinutes", "genres", "bayesian_rating", "num_regiones", "in_netflix_top10", "netflix_horas_vistas", "actors_str"]
        ].copy()

        rec_df["pais_origen"] = rec_df["domestic_region"].apply(formatear_pais)
        rec_df["match_score"] = np.round(final_scores[top_indices], 3)
        rec_df["top10_netflix"] = rec_df["in_netflix_top10"].map({1: "★ Hit Global", 0: "Catálogo"})

        top_genre = max(pos_genres, key=pos_genres.get) if pos_genres else "Drama"
        top_genre_es = traducir_generos(top_genre)
        top_country_code = max(pos_countries, key=pos_countries.get) if pos_countries else ""
        top_country_name = obtener_nombre_pais(top_country_code) if top_country_code else ""

        explanations = []
        for _, row in rec_df.iterrows():
            cast = row.get("actors_str", "") or ""
            matched_direct_actor = None
            matched_graph_actor = None
            via_fav_actor = None

            if pos_actors:
                for act, w_act in sorted(pos_actors.items(), key=lambda x: x[1], reverse=True):
                    if w_act >= 6.0 and act.lower() in cast.lower():
                        matched_direct_actor = act
                        break

            if not matched_direct_actor and suggested_co_actors:
                for co_act, info in suggested_co_actors.items():
                    if info.get("score", 0) >= 2.5 and co_act.lower() in cast.lower():
                        matched_graph_actor = co_act
                        via_fav_actor = info["via_actor"]
                        break

            if matched_direct_actor:
                explanations.append(f"🎭 Porque te gusta {matched_direct_actor}")
            elif matched_graph_actor:
                explanations.append(f"🕸️ Red de {via_fav_actor}: actúa {matched_graph_actor}")
            elif only_hidden_gems:
                explanations.append(
                    f"💎 Joya oculta afín a {top_country_name}" if (top_country_name and top_country_name != "Desconocido")
                    else f"💎 Joya escondida crítica en {top_genre_es}"
                )
            else:
                explanations.append(
                    f"Porque exploraste {top_genre_es} de {top_country_name}" if (top_country_name and top_country_name != "Desconocido")
                    else f"Afinidad semántica SVD + {top_genre_es}"
                )

        rec_df["explanation"] = explanations
        return rec_df


def run_stage5():
    recommender = CrossBorderRecommender()
    for q in ["Dark", "Parasite", "Money Heist"]:
        recs = recommender.recommend(q, top_k=5, force_cross_border=True)
        if not recs.empty:
            print(recs[["primaryTitle", "pais_origen", "bayesian_rating", "match_score"]].to_string(index=False))
            print("-" * 75)


if __name__ == "__main__":
    run_stage5()
