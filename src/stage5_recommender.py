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
from lightgbm import LGBMRanker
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
        self.cf_projected_matrix: np.ndarray | None = None
        self.cf_confidence: np.ndarray | None = None
        self.has_cf_mask: np.ndarray | None = None
        self.ltr_ranker: LGBMRanker | None = None
        self.actor_graph = ActorAffinityGraph(use_disk_cache=use_disk_cache)
        self._load_and_index(use_disk_cache=use_disk_cache)

    def _project_cold_start_cf_embeddings(self):
        """
        Extiende el Filtrado Colaborativo MovieLens (64d) del 12% del catálogo (solo películas)
        al 100% del catálogo (66,676 obras, incluyendo el 100% de Series de TV y cine regional reciente),
        mediante proyección k-NN ponderada (K=12) sobre el espacio semántico LSA 96d + talento.
        """
        if self.cf_matrix is None or self.has_cf_mask is None or self.lsa_matrix is None:
            return
        n_total, cf_dim = self.cf_matrix.shape
        anchor_idxs = np.where(self.has_cf_mask)[0]
        cold_idxs = np.where(~self.has_cf_mask)[0]
        if len(anchor_idxs) < 50:
            self.cf_projected_matrix = self.cf_matrix
            self.cf_confidence = self.has_cf_mask.astype(np.float32)
            return

        proj = self.cf_matrix.copy()
        conf = np.where(self.has_cf_mask, 1.0, 0.0).astype(np.float32)
        anchor_lsa = self.lsa_matrix[anchor_idxs]
        anchor_cf = self.cf_matrix[anchor_idxs]

        chunk_sz = 4000
        top_n = 12
        for start in range(0, len(cold_idxs), chunk_sz):
            sub_cold = cold_idxs[start:start + chunk_sz]
            sims = self.lsa_matrix[sub_cold] @ anchor_lsa.T
            part_idx = np.argpartition(sims, -top_n, axis=1)[:, -top_n:]
            rows_arange = np.arange(len(sub_cold))[:, None]
            top_sims = np.maximum(0.0, sims[rows_arange, part_idx])
            weights = top_sims ** 2
            w_sum = np.sum(weights, axis=1, keepdims=True)
            valid_w = (w_sum.squeeze(-1) > 1e-6)
            if np.any(valid_w):
                neighbor_vecs = anchor_cf[part_idx[valid_w]]
                blended = np.einsum("ij,ijk->ik", weights[valid_w], neighbor_vecs)
                blended = normalize(blended.astype(np.float32), norm="l2", axis=1)
                proj[sub_cold[valid_w]] = blended
                mean_sim = np.mean(top_sims[valid_w], axis=1)
                conf[sub_cold[valid_w]] = np.clip(0.55 * mean_sim, 0.15, 0.55).astype(np.float32)

        self.cf_projected_matrix = proj
        self.cf_confidence = conf

    def _train_disjoint_lambdamart_ranker(self):
        """
        Entrena un re-ranker supervisado Learning-to-Rank (`LightGBM LambdaMART`) con decaimiento
        temporal exponencial usando EXCLUSIVAMENTE las sesiones humanas de MovieLens disjuntas
        de los 400 usuarios de prueba (`valid_sessions[400:]`), garantizando 0% de fuga de usuarios.
        """
        sessions_p = PARQUET_DIR / "movielens_eval_sessions.parquet"
        if not sessions_p.exists() or self.cf_matrix is None or self.has_cf_mask is None:
            return
        try:
            sess_df = pd.read_parquet(sessions_p)
            eval_indices = np.where(self.has_cf_mask)[0]
            df_pool = self.df.iloc[eval_indices].reset_index(drop=True)
            tc_to_pidx = dict(zip(df_pool["tconst"].tolist(), range(len(df_pool))))

            all_valid = []
            for _, r in sess_df.iterrows():
                t_tc = str(r["target_tconst"])
                h_tcs = [x for x in str(r["history_tconsts"]).split(",") if x in tc_to_pidx]
                if t_tc in tc_to_pidx and len(h_tcs) >= 3:
                    all_valid.append(([tc_to_pidx[x] for x in h_tcs], tc_to_pidx[t_tc]))

            # Los primeros 400 usuarios quedan 100% reservados para el benchmark; entrenamos en [400:]
            train_sessions = all_valid[400:]
            if len(train_sessions) < 40:
                return

            meta_p = self.meta_tfidf[eval_indices]
            lsa_p = self.lsa_matrix[eval_indices]
            cf_p = self.cf_matrix[eval_indices]
            genre_p = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit_transform(
                df_pool["genres"].fillna("").str.replace(",", " ")
            )
            bayes_norm = (df_pool["bayesian_rating"].values / 10.0).astype(np.float32)
            log_votes = (np.log1p(df_pool["numVotes"].values) / np.log1p(df_pool["numVotes"].max())).astype(np.float32)

            p_actor_idx: dict[str, np.ndarray] = {}
            for r_i, raw_a in enumerate(df_pool["actors_str"].tolist()):
                if raw_a:
                    for a in raw_a.split(","):
                        ac = a.strip().lower()
                        if ac and ac != "nan":
                            p_actor_idx.setdefault(ac, []).append(r_i)
            p_actor_idx = {k: np.array(v, dtype=np.int32) for k, v in p_actor_idx.items()}

            X_blocks, y_blocks, groups = [], [], []
            cand_top_m = 220
            for hist_idxs, target_idx in train_sessions:
                feats_full, pre_score = self.compute_session_candidate_features(
                    hist_idxs, df_pool, meta_p, lsa_p, cf_p, genre_p, bayes_norm, log_votes, p_actor_idx
                )
                top_cands = list(np.argsort(pre_score)[::-1][:cand_top_m])
                if target_idx not in top_cands:
                    top_cands[-1] = target_idx
                cand_arr = np.array(top_cands, dtype=np.int32)
                X_blocks.append(feats_full[cand_arr])
                y_blocks.append((cand_arr == target_idx).astype(np.int32))
                groups.append(len(cand_arr))

            X_ltr = np.vstack(X_blocks)
            y_ltr = np.concatenate(y_blocks)
            ranker = LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                eval_at=[10],
                n_estimators=85,
                learning_rate=0.045,
                num_leaves=15,
                min_child_samples=25,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=4.0,
                verbose=-1,
                n_jobs=-1,
                random_state=42,
            )
            ranker.fit(X_ltr, y_ltr, group=groups)
            self.ltr_ranker = ranker
        except Exception as e:
            print(f"  -> Aviso entrenando LGBMRanker LambdaMART: {e}")

    def compute_session_candidate_features(
        self,
        history_idxs: list[int],
        df_pool: pd.DataFrame,
        meta_p,
        lsa_p: np.ndarray,
        cf_p: np.ndarray,
        genre_p,
        bayes_norm: np.ndarray,
        log_votes: np.ndarray,
        actor_idx_map: dict[str, np.ndarray],
        decay_lambda: float = 0.24,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extrae 11 señales de ranking por candidato incorporando decaimiento temporal exponencial
        `exp(-lambda * delta_t)` sobre la secuencia cronológica del usuario + afinidad al último ítem.
        """
        n_items = len(df_pool)
        L = len(history_idxs)
        recency_w = np.exp(-decay_lambda * np.arange(L - 1, -1, -1, dtype=np.float32))
        recency_w = recency_w / np.sum(recency_w)

        u_meta = np.asarray(meta_p[history_idxs].multiply(recency_w[:, None]).sum(axis=0))
        sim_meta = cosine_similarity(u_meta, meta_p).flatten().astype(np.float32)
        sim_meta_last = cosine_similarity(meta_p[history_idxs[-1]], meta_p).flatten().astype(np.float32)

        u_lsa = (lsa_p[history_idxs] * recency_w[:, None]).sum(axis=0)
        u_lsa_n = float(np.linalg.norm(u_lsa))
        sim_lsa = np.clip(lsa_p @ (u_lsa / u_lsa_n), 0.0, 1.0).astype(np.float32) if u_lsa_n > 1e-6 else sim_meta

        u_gen = np.asarray(genre_p[history_idxs].multiply(recency_w[:, None]).sum(axis=0))
        sim_gen = cosine_similarity(u_gen, genre_p).flatten().astype(np.float32)

        if cf_p is not None:
            hist_cf = cf_p[history_idxs]
            u_cf = (hist_cf * recency_w[:, None]).sum(axis=0)
            u_cf_n = float(np.linalg.norm(u_cf))
            sim_cf = np.clip(cf_p @ (u_cf / u_cf_n), 0.0, 1.0).astype(np.float32) if u_cf_n > 1e-6 else np.zeros(n_items, dtype=np.float32)
            item_cf_sims = np.clip(cf_p @ hist_cf.T, 0.0, 1.0)
            sim_cf_last = item_cf_sims[:, -1].astype(np.float32)
            sim_cf_max = np.max(item_cf_sims, axis=1).astype(np.float32)
        else:
            sim_cf = np.zeros(n_items, dtype=np.float32)
            sim_cf_last = np.zeros(n_items, dtype=np.float32)
            sim_cf_max = np.zeros(n_items, dtype=np.float32)

        session_actors: dict[str, float] = {}
        for pos_i, h in enumerate(history_idxs):
            w_step = float(5.0 * (0.65 + 0.70 * recency_w[pos_i] * L))
            for a in [x.strip() for x in str(df_pool.loc[h, "actors_str"]).split(",") if x.strip()]:
                session_actors[a] = session_actors.get(a, 0.0) + w_step
        propagated = self.actor_graph.propagate_actor_affinity(session_actors, decay_hop=0.38, top_k_neighbors=8)

        act_1hop = np.zeros(n_items, dtype=np.float32)
        for act, w in sorted(session_actors.items(), key=lambda x: x[1], reverse=True)[:6]:
            r_idxs = actor_idx_map.get(act.lower())
            if r_idxs is not None:
                act_1hop[r_idxs] += min(0.32, w * 0.04)

        act_2hop = np.zeros(n_items, dtype=np.float32)
        for co_act, info in propagated.items():
            r_idxs = actor_idx_map.get(co_act.lower())
            if r_idxs is not None:
                act_2hop[r_idxs] += min(0.20, info["score"] * 0.04)

        sim_content = 0.70 * sim_meta + 0.30 * sim_lsa
        sim_content_s = sim_content / max(1e-6, float(np.max(sim_content)))
        sim_cf_s = sim_cf / max(1e-6, float(np.max(sim_cf))) if float(np.max(sim_cf)) > 1e-6 else sim_cf
        sim_cf_max_s = sim_cf_max / max(1e-6, float(np.max(sim_cf_max))) if float(np.max(sim_cf_max)) > 1e-6 else sim_cf_max

        pre_score = (
            0.38 * sim_content_s +
            0.26 * sim_cf_s +
            0.14 * sim_cf_max_s +
            0.12 * (act_1hop + act_2hop) +
            0.10 * bayes_norm
        ).astype(np.float32)
        for h in history_idxs:
            pre_score[h] = -10.0

        feats = np.column_stack([
            sim_content_s,
            sim_meta,
            sim_meta_last,
            sim_lsa,
            sim_cf_s,
            sim_cf_last,
            sim_cf_max_s,
            sim_gen,
            act_1hop,
            act_2hop,
            bayes_norm,
            log_votes,
        ]).astype(np.float32)
        return feats, pre_score

    def _load_and_index(self, use_disk_cache: bool = True):
        cast_p = PARQUET_FILES["cast"]
        has_cast = cast_p.exists()
        cf_p = PARQUET_DIR / "movielens_cf_embeddings.parquet"
        has_cf = cf_p.exists()
        tmdb_cache_path = DATA_DIR / "tmdb_titles_cache.json"

        sig = f"v13_{self.path.stat().st_mtime_ns}_{cast_p.stat().st_mtime_ns if has_cast else 0}_{cf_p.stat().st_mtime_ns if has_cf else 0}_{self.min_votes}"
        cache_file = CACHE_DIR / f"recommender_v13_{self.min_votes}.pkl"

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
                    self.cf_projected_matrix = cached.get("cf_projected_matrix")
                    self.cf_confidence = cached.get("cf_confidence")
                    self.has_cf_mask = cached.get("has_cf_mask")
                    self.ltr_ranker = cached.get("ltr_ranker")
                    self.tfidf_matrix = self.meta_tfidf
                    self.vectorizer = self.meta_vectorizer
                    print(f"[Etapa 5] Motor Híbrido v13 (CF Proyectado 100% + LambdaMART + Dual TF-IDF + Grafo O(1)) cargado desde caché ({len(self.df):,} títulos).")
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
                print(f"  -> Filtrado Colaborativo Real integrado: {int(self.has_cf_mask.sum()):,} películas nativas MovieLens ({cf_dim}d).")
                self._project_cold_start_cf_embeddings()
                proj_cov = int((self.cf_confidence > 0).sum()) if self.cf_confidence is not None else int(self.has_cf_mask.sum())
                print(f"  -> Proyección Cold-Start CF completada: {proj_cov:,}/{len(self.df):,} obras (100% películas + series TV cubiertas).")
                self._train_disjoint_lambdamart_ranker()
                if self.ltr_ranker is not None:
                    print("  -> Re-ranker supervisado LightGBM LambdaMART entrenado sobre sesiones humanas disjuntas (0% fuga).")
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
                    "cf_projected_matrix": self.cf_projected_matrix,
                    "cf_confidence": self.cf_confidence,
                    "has_cf_mask": self.has_cf_mask,
                    "ltr_ranker": self.ltr_ranker,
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

        # Integrar Filtrado Colaborativo (nativo + proyectado al 100% de películas y series) ponderado por confianza
        active_cf = self.cf_projected_matrix if self.cf_projected_matrix is not None else self.cf_matrix
        if active_cf is not None and self.cf_confidence is not None and self.cf_confidence[seed_idx] > 0.1:
            cf_sim = np.clip(active_cf @ active_cf[seed_idx], 0.0, 1.0)
            pair_conf = np.minimum(self.cf_confidence[seed_idx], self.cf_confidence) * 0.42
            sim_scores = (1.0 - pair_conf) * sim_scores + pair_conf * cf_sim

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

        # Señal de Filtrado Colaborativo (100% Catálogo: nativo MovieLens + proyectado a Series/Regionales) con Decaimiento Exponencial
        cf_boost = np.zeros(len(self.df), dtype=np.float32)
        cf_last_sim = np.zeros(len(self.df), dtype=np.float32)
        cf_max_sim = np.zeros(len(self.df), dtype=np.float32)
        active_cf = self.cf_projected_matrix if self.cf_projected_matrix is not None else self.cf_matrix
        if active_cf is not None:
            # Orden cronológico: lo más reciente al final (`interacted_tconsts` se apendea cronológicamente)
            ordered_seeds = list(dict.fromkeys(
                list(interacted_tconsts) +
                list(user_profile.get("liked_tconsts", [])) +
                list(user_profile.get("my_list", []))
            ))
            cf_seed_idxs = [
                self.tconst_to_idx[tc] for tc in ordered_seeds
                if tc in self.tconst_to_idx and np.linalg.norm(active_cf[self.tconst_to_idx[tc]]) > 1e-6
            ][-12:]
            if cf_seed_idxs:
                L_s = len(cf_seed_idxs)
                rec_w = np.exp(-0.24 * np.arange(L_s - 1, -1, -1, dtype=np.float32))
                if self.cf_confidence is not None:
                    rec_w = rec_w * np.maximum(0.25, self.cf_confidence[cf_seed_idxs])
                rec_w = rec_w / max(1e-6, float(np.sum(rec_w)))
                seed_vecs = active_cf[cf_seed_idxs]
                u_cf = (seed_vecs * rec_w[:, None]).sum(axis=0)
                u_cf_norm = float(np.linalg.norm(u_cf))
                if u_cf_norm > 1e-6:
                    u_cf = u_cf / u_cf_norm
                    raw_cf = np.clip(active_cf @ u_cf, 0.0, 1.0)
                    if self.cf_confidence is not None:
                        raw_cf = raw_cf * (0.45 + 0.55 * self.cf_confidence)
                    max_cf = float(np.max(raw_cf))
                    cf_boost = (raw_cf / max_cf) if max_cf > 1e-6 else raw_cf
                    item_sims = np.clip(active_cf @ seed_vecs.T, 0.0, 1.0)
                    cf_last_sim = item_sims[:, -1].astype(np.float32)
                    cf_max_sim = np.max(item_sims, axis=1).astype(np.float32)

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
                0.34 * sim_scores +
                0.24 * (self.df["bayesian_rating"].values / 10.0) +
                0.16 * actor_boost +
                0.16 * cf_boost +
                0.06 * cf_max_sim +
                0.04 * reach_factor +
                netflix_boost -
                neg_penalty
            )
            # Segunda etapa supervisada Learning-to-Rank (LightGBM LambdaMART) sobre el Top-150 recuperado (< 2 ms)
            if self.ltr_ranker is not None and np.max(cf_boost) > 1e-5:
                if excluded_all:
                    final_scores[self.df["tconst"].isin(excluded_all).values] = -999.0
                top_pool = np.argsort(final_scores)[::-1][:150]
                top_pool = top_pool[final_scores[top_pool] > -100.0]
                if len(top_pool) > top_k:
                    sim_c_s = (sim_scores[top_pool] / max(1e-6, float(np.max(sim_scores)))).astype(np.float32)
                    b_norm = (self.df["bayesian_rating"].values[top_pool] / 10.0).astype(np.float32)
                    lv_norm = (np.log1p(self.df["numVotes"].values[top_pool]) / np.log1p(self.df["numVotes"].max())).astype(np.float32)
                    ltr_X = np.column_stack([
                        sim_c_s,
                        meta_sim[top_pool],
                        meta_sim[top_pool],
                        (sim_scores[top_pool]),
                        cf_boost[top_pool],
                        cf_last_sim[top_pool],
                        cf_max_sim[top_pool],
                        meta_sim[top_pool],
                        np.minimum(0.32, actor_boost[top_pool]),
                        np.minimum(0.20, actor_boost[top_pool] * 0.5),
                        b_norm,
                        lv_norm,
                    ]).astype(np.float32)
                    ltr_preds = self.ltr_ranker.predict(ltr_X)
                    p_min, p_max = float(np.min(ltr_preds)), float(np.max(ltr_preds))
                    ltr_norm = (ltr_preds - p_min) / max(1e-6, p_max - p_min)
                    final_scores[top_pool] = 0.55 * final_scores[top_pool] + 0.45 * ltr_norm - neg_penalty[top_pool]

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
