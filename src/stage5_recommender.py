"""
ETAPA 5: Sistema Recomendador de Contenido Internacional (Cross-Border Affinity Engine v7.0).
Mejoras clave v7.0:
1. Caché binaria en disco (output/cache/) para arranque sub-segundo.
2. Índice invertido O(1) de actores -> filas (elimina escaneos lineales O(N) de texto en tiempo real).
3. Embeddings Semánticos Latentes (TruncatedSVD / LSA de 96 dimensiones) combinados con TF-IDF exacto.
4. Diversificación Maximal Marginal Relevance (MMR) para evitar recomendaciones repetitivas / clones.
5. Soporte de feedback explícito positivo (👍) y negativo (👎).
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
from config import DATA_DIR, PARQUET_FILES, CACHE_DIR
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
        self.tfidf_matrix = None
        self.vectorizer = None
        self.svd_model: TruncatedSVD | None = None
        self.lsa_matrix: np.ndarray | None = None
        self.actor_graph = ActorAffinityGraph(use_disk_cache=use_disk_cache)
        self._load_and_index(use_disk_cache=use_disk_cache)

    def _load_and_index(self, use_disk_cache: bool = True):
        cast_p = PARQUET_FILES["cast"]
        has_cast = cast_p.exists()
        tmdb_cache_path = DATA_DIR / "tmdb_titles_cache.json"

        sig_parts = [
            str(self.path.stat().st_mtime_ns),
            str(cast_p.stat().st_mtime_ns if has_cast else 0),
            str(self.min_votes)
        ]
        sig = "_".join(sig_parts)
        cache_file = CACHE_DIR / f"recommender_v7_{self.min_votes}.pkl"

        if use_disk_cache and cache_file.exists():
            try:
                cached = pickle.loads(cache_file.read_bytes())
                if cached.get("sig") == sig:
                    self.df = cached["df"]
                    self.tconst_to_idx = cached["tconst_to_idx"]
                    self.actor_to_row_indices = cached["actor_to_row_indices"]
                    self.vectorizer = cached["vectorizer"]
                    self.tfidf_matrix = cached["tfidf_matrix"]
                    self.svd_model = cached["svd_model"]
                    self.lsa_matrix = cached["lsa_matrix"]
                    print(f"[Etapa 5] Motor Híbrido v7 (TF-IDF + SVD 96d + Índice O(1)) cargado desde caché para {len(self.df):,} títulos.")
                    return
            except Exception:
                pass

        print(f"\n[Etapa 5] Indexando motor recomendador v7 desde {self.path.name}...")
        con = duckdb.connect()
        if has_cast:
            query = f"""
            SELECT 
                m.tconst,
                m.primaryTitle,
                m.titleType,
                m.startYear,
                m.runtimeMinutes,
                m.genres,
                m.domestic_region,
                m.num_regiones,
                m.bayesian_rating,
                m.numVotes,
                m.in_netflix_top10,
                m.netflix_horas_vistas,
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
        print(f"  -> {len(self.df):,} títulos indexados para recomendaciones cross-border.")

        # Construir índice invertido O(1): actor_lower -> np.ndarray de índices de fila
        inv_map: dict[str, list[int]] = {}
        for row_idx, raw_act in enumerate(self.df["actors_str"].tolist()):
            if raw_act:
                for a in raw_act.split(","):
                    a_clean = a.strip().lower()
                    if a_clean and a_clean != "nan":
                        inv_map.setdefault(a_clean, []).append(row_idx)
        self.actor_to_row_indices = {k: np.array(v, dtype=np.int32) for k, v in inv_map.items()}

        synopsis_map = {}
        if tmdb_cache_path.exists():
            try:
                raw_cache = json.loads(tmdb_cache_path.read_text(encoding="utf-8"))
                for tc, info in raw_cache.items():
                    ov = info.get("overview_es") or info.get("overview") or ""
                    if ov:
                        synopsis_map[tc] = str(ov)
            except Exception:
                pass

        self.df["synopsis_text"] = self.df["tconst"].map(synopsis_map).fillna("")
        actors_tokens = self.df["actors_str"].str.replace(", ", " ").str.replace(" ", "_")
        directors_tokens = self.df["directors_str"].str.replace(", ", " ").str.replace(" ", "_")
        decade_tokens = "dec_" + ((self.df["startYear"].fillna(2010).astype(int) // 10) * 10).astype(str)

        self.df["metadata_soup"] = (
            (self.df["genres"].fillna("").str.replace(",", " ") + " ") * 2 +
            self.df["titleType"].astype(str) + " " +
            "orig_" + self.df["domestic_region"].astype(str) + " " +
            decade_tokens + " " +
            actors_tokens.fillna("") + " " +
            directors_tokens.fillna("") + " " +
            self.df["synopsis_text"]
        )

        self.vectorizer = TfidfVectorizer(
            stop_words=BILINGUAL_STOP_WORDS,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=35000,
            token_pattern=r"(?u)\b\w\w+\b"
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["metadata_soup"])

        # Reducción dimensional semántica latente (LSA / TruncatedSVD de 96 dimensiones en float32)
        n_comp = min(96, max(16, self.tfidf_matrix.shape[1] - 2))
        self.svd_model = TruncatedSVD(n_components=n_comp, random_state=42)
        lsa_raw = self.svd_model.fit_transform(self.tfidf_matrix).astype(np.float32)
        self.lsa_matrix = normalize(lsa_raw, norm="l2", axis=1)

        # Liberar columnas intermedias pesadas de texto tras indexar
        self.df.drop(columns=["metadata_soup", "synopsis_text"], inplace=True, errors="ignore")
        print(f"  -> Matriz TF-IDF + Embeddings Latentes SVD ({n_comp}d) + Índice O(1) ({len(self.actor_to_row_indices):,} actores) listos.")

        if use_disk_cache:
            try:
                payload = {
                    "sig": sig,
                    "df": self.df,
                    "tconst_to_idx": self.tconst_to_idx,
                    "actor_to_row_indices": self.actor_to_row_indices,
                    "vectorizer": self.vectorizer,
                    "tfidf_matrix": self.tfidf_matrix,
                    "svd_model": self.svd_model,
                    "lsa_matrix": self.lsa_matrix
                }
                cache_file.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            except Exception:
                pass

    def _apply_mmr_diversification(self, final_scores: np.ndarray, top_k: int, lambda_param: float = 0.80) -> list[int]:
        """
        Maximal Marginal Relevance (MMR): selecciona iterativamente títulos que maximizan
        lambda * Relevancia(i) - (1 - lambda) * max_similitud_latente(i, seleccionados),
        evitando listas monótonas o clones repetidos.
        """
        pool_size = min(len(final_scores), max(top_k * 3, 45))
        cand_indices = np.argsort(final_scores)[::-1][:pool_size]
        cand_indices_valid = [int(idx) for idx in cand_indices if final_scores[idx] > -100.0]
        if len(cand_indices_valid) <= top_k or self.lsa_matrix is None:
            return cand_indices_valid[:top_k]

        cand_arr = np.array(cand_indices_valid, dtype=np.int32)
        rel_scores = final_scores[cand_arr].astype(np.float32)
        # Normalizar relevancia a [0, 1] dentro del pool candidato para una escala estable con coseno LSA
        r_min, r_max = float(rel_scores.min()), float(rel_scores.max())
        if r_max - r_min > 1e-6:
            rel_norm = (rel_scores - r_min) / (r_max - r_min)
        else:
            rel_norm = np.ones_like(rel_scores)

        cand_vecs = self.lsa_matrix[cand_arr]
        selected_local = [0]
        remaining = set(range(1, len(cand_arr)))

        while len(selected_local) < top_k and remaining:
            rem_list = list(remaining)
            sel_vecs = cand_vecs[selected_local]
            rem_vecs = cand_vecs[rem_list]
            # Similitud máxima de cada candidato restante contra los ya elegidos
            sim_to_selected = np.max(rem_vecs @ sel_vecs.T, axis=1)
            mmr_vals = lambda_param * rel_norm[rem_list] - (1.0 - lambda_param) * sim_to_selected
            best_pos = rem_list[int(np.argmax(mmr_vals))]
            selected_local.append(best_pos)
            remaining.remove(best_pos)

        return [int(cand_arr[i]) for i in selected_local]

    def recommend(self, query_title: str, top_k: int = 5, force_cross_border: bool = True, diversify_mmr: bool = True) -> pd.DataFrame:
        """Recomienda contrapartes internacionales combinando TF-IDF exacto + Embeddings Latentes SVD + MMR."""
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

        exact_sim = cosine_similarity(self.tfidf_matrix[seed_idx], self.tfidf_matrix).flatten()
        if self.lsa_matrix is not None:
            latent_sim = np.clip(self.lsa_matrix @ self.lsa_matrix[seed_idx], 0.0, 1.0)
            sim_scores = 0.68 * exact_sim + 0.32 * latent_sim
        else:
            sim_scores = exact_sim

        if force_cross_border:
            same_country_mask = (self.df["domestic_region"] == source_country_code).values
            sim_scores[same_country_mask] *= 0.15

        sim_scores[seed_idx] = 0.0
        reach_factor = np.minimum(self.df["num_regiones"].values / 15.0, 1.0)
        netflix_boost = np.where(self.df["in_netflix_top10"] == 1, 0.05, 0.0)

        final_scores = (
            0.52 * sim_scores +
            0.33 * (self.df["bayesian_rating"].values / 10.0) +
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
        """
        Recomienda títulos en < 5ms usando TF-IDF + Embeddings SVD + Índice O(1) de Grafo de Actores + MMR.
        """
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
            repeat = max(1, min(int(round(w)), 5))
            query_tokens.append((f"{g} ") * repeat)

        for c, w in sorted(pos_countries.items(), key=lambda x: x[1], reverse=True)[:3]:
            repeat = max(1, min(int(round(w)), 4))
            query_tokens.append((f"orig_{c} ") * repeat)

        for a, w in sorted(pos_actors.items(), key=lambda x: x[1], reverse=True)[:4]:
            repeat = max(1, min(int(round(w / 2.5)), 4))
            query_tokens.append((f"{a.replace(' ', '_')} ") * repeat)

        for co_a in list(suggested_co_actors.keys())[:3]:
            query_tokens.append(f"{co_a.replace(' ', '_')} ")

        profile_query = " ".join(query_tokens).strip() or "Drama Crime Thriller"

        user_vec = self.vectorizer.transform([profile_query])
        exact_sim = cosine_similarity(user_vec, self.tfidf_matrix).flatten()

        if self.svd_model is not None and self.lsa_matrix is not None:
            user_lsa = self.svd_model.transform(user_vec).astype(np.float32)
            norm_val = np.linalg.norm(user_lsa)
            if norm_val > 1e-6:
                user_lsa = (user_lsa / norm_val).flatten()
                latent_sim = np.clip(self.lsa_matrix @ user_lsa, 0.0, 1.0)
                sim_scores = 0.70 * exact_sim + 0.30 * latent_sim
            else:
                sim_scores = exact_sim
        else:
            sim_scores = exact_sim

        # Boost instantáneo O(1) mediante índice invertido de actores directos (1-hop) y co-estrellas (2-hop)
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

        if only_hidden_gems:
            gem_mask = (self.df["bayesian_rating"] >= 6.8) & (self.df["numVotes"] <= 80_000)
            final_scores = (
                0.35 * sim_scores +
                0.40 * (self.df["bayesian_rating"].values / 10.0) +
                0.15 * actor_boost +
                0.10 * np.where(gem_mask, 0.20, 0.0) -
                neg_penalty
            )
            final_scores[~gem_mask] *= 0.1
        else:
            reach_factor = np.minimum(self.df["num_regiones"].values / 15.0, 1.0)
            netflix_boost = np.where(self.df["in_netflix_top10"] == 1, 0.05, 0.0)
            final_scores = (
                0.42 * sim_scores +
                0.30 * (self.df["bayesian_rating"].values / 10.0) +
                0.18 * actor_boost +
                0.05 * reach_factor +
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
                if top_country_name and top_country_name != "Desconocido":
                    explanations.append(f"💎 Joya oculta afín a {top_country_name}")
                else:
                    explanations.append(f"💎 Joya escondida crítica en {top_genre_es}")
            else:
                if top_country_name and top_country_name != "Desconocido":
                    explanations.append(f"Porque exploraste {top_genre_es} de {top_country_name}")
                else:
                    explanations.append(f"Afinidad semántica SVD + {top_genre_es}")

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
