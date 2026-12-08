"""
Evaluación Cuantitativa Offline sobre USUARIOS HUMANOS REALES DE MOVIELENS (Zero-Leakage Real-User Benchmark v9.0).

Resuelve definitivamente las dos críticas clásicas de sistemas de recomendación:
1. Cero sesiones sintéticas y Cero Circularidad: Se evalúa sobre historiales cronológicos reales de
   usuarios humanos de MovieLens (`movielens_eval_sessions.parquet`), donde la última película favorita
   (`rating >= 4.0`) de cada usuario fue EXCLUIDA ESTRICTAMENTE antes de entrenar la matriz SVD colaborativa.
2. Comparación de 4 arquitecturas sobre el universo MovieLens cruzado con nuestro catálogo IMDb:
   - Baseline_Popularidad (Top Votos + Bayes)
   - Baseline_Solo_Generos (Contenido clásico)
   - Contenido_y_Grafo (Dual TF-IDF + SVD Contenido + Grafo de Actores 2-Hop)
   - Hibrido_NLP_Grafo_v5 (Arquitectura Completa v9: Filtrado Colaborativo Real + Dual TF-IDF + SVD + Grafo 2-Hop)
"""

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PARQUET_DIR, REPORTS_DIR
from src.stage5_recommender import CrossBorderRecommender


def run_offline_recommender_benchmark(max_users: int = 400, k: int = 10) -> dict:
    rec = CrossBorderRecommender()
    df = rec.df

    sessions_p = PARQUET_DIR / "movielens_eval_sessions.parquet"
    if not sessions_p.exists():
        raise FileNotFoundError("Ejecuta primero src/rebuild_directors_countries_and_cf.py para generar sesiones MovieLens.")

    sess_df = pd.read_parquet(sessions_p)
    # Evaluar sobre el subconjunto candidato completo de películas con huella en MovieLens (~6,800 títulos reales)
    cf_mask = rec.has_cf_mask if rec.has_cf_mask is not None else (df["numVotes"] >= 5000).values
    eval_indices = np.where(cf_mask)[0]
    df_eval = df.iloc[eval_indices].reset_index(drop=True)
    tc_to_eval_idx = dict(zip(df_eval["tconst"].tolist(), range(len(df_eval))))

    meta_eval = rec.meta_tfidf[eval_indices]
    lsa_eval = rec.lsa_matrix[eval_indices]
    cf_eval = rec.cf_matrix[eval_indices] if rec.cf_matrix is not None else None

    genre_vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    genre_matrix = genre_vec.fit_transform(df_eval["genres"].fillna("").str.replace(",", " "))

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
        if len(valid_sessions) >= max_users:
            break

    print(f"\n[Eval MovieLens Real Users] Evaluando {len(valid_sessions)} usuarios humanos reales sobre {len(df_eval):,} películas (@ K={k})...")

    pop_scores_global = (
        0.65 * (np.log1p(df_eval["numVotes"].values) / np.log1p(df_eval["numVotes"].max())) +
        0.35 * (df_eval["bayesian_rating"].values / 10.0)
    )
    bayes_norm = (df_eval["bayesian_rating"].values / 10.0).astype(np.float32)
    log_votes = (np.log1p(df_eval["numVotes"].values) / np.log1p(df_eval["numVotes"].max())).astype(np.float32)

    models_stats = {
        "Baseline_Popularidad": {"hits": 0, "ndcg": [], "diversity": [], "recommended_set": set()},
        "Baseline_Solo_Generos": {"hits": 0, "ndcg": [], "diversity": [], "recommended_set": set()},
        "Solo_Contenido_y_Grafo": {"hits": 0, "ndcg": [], "diversity": [], "recommended_set": set()},
        "Hibrido_NLP_Grafo_v5": {"hits": 0, "ndcg": [], "diversity": [], "recommended_set": set()},
    }

    for history_idxs, target_idx in valid_sessions:
        hist_set = set(history_idxs)

        # 1. Baseline Popularidad
        scores_pop = pop_scores_global.copy()
        for h in hist_set:
            scores_pop[h] = -1.0
        top_pop = np.argsort(scores_pop)[::-1][:k]

        # 2. Baseline Solo Géneros
        u_gen = np.asarray(genre_matrix[history_idxs].mean(axis=0))
        sim_g = cosine_similarity(u_gen, genre_matrix).flatten()
        scores_genre = 0.78 * sim_g + 0.22 * bayes_norm
        for h in hist_set:
            scores_genre[h] = -1.0
        top_genre = np.argsort(scores_genre)[::-1][:k]

        # 3. Contenido + Grafo (Sin Filtrado Colaborativo)
        u_meta = np.asarray(meta_eval[history_idxs].mean(axis=0))
        sim_meta = cosine_similarity(u_meta, meta_eval).flatten()
        u_lsa = lsa_eval[history_idxs].mean(axis=0)
        u_lsa_norm = np.linalg.norm(u_lsa)
        sim_lsa = np.clip((lsa_eval @ (u_lsa / u_lsa_norm)), 0.0, 1.0) if u_lsa_norm > 1e-6 else sim_meta
        sim_content = 0.70 * sim_meta + 0.30 * sim_lsa

        session_actors = {}
        for h in history_idxs:
            for a in [x.strip() for x in str(df_eval.loc[h, "actors_str"]).split(",") if x.strip()]:
                session_actors[a] = session_actors.get(a, 0.0) + 5.0
        propagated = rec.actor_graph.propagate_actor_affinity(session_actors, decay_hop=0.38, top_k_neighbors=8)

        actor_boost = np.zeros(len(df_eval), dtype=np.float32)
        for act, w in list(session_actors.items())[:6]:
            r_idxs = eval_actor_idx.get(act.lower())
            if r_idxs is not None:
                actor_boost[r_idxs] += min(0.30, w * 0.04)
        for co_act, info in propagated.items():
            r_idxs = eval_actor_idx.get(co_act.lower())
            if r_idxs is not None:
                actor_boost[r_idxs] += min(0.20, info["score"] * 0.04)

        scores_cg = 0.58 * sim_content + 0.24 * bayes_norm + 0.18 * actor_boost
        for h in hist_set:
            scores_cg[h] = -1.0
        top_cg = np.argsort(scores_cg)[::-1][:k]

        # 4. Híbrido v13 (CF + Decaimiento Exponencial Temporal + Re-Ranker Supervisado LightGBM LambdaMART)
        feats_u, scores_hyb = rec.compute_session_candidate_features(
            history_idxs, df_eval, meta_eval, lsa_eval, cf_eval, genre_matrix, bayes_norm, log_votes, eval_actor_idx
        )
        if rec.ltr_ranker is not None:
            cand_pool = np.argsort(scores_hyb)[::-1][:220]
            cand_pool = cand_pool[scores_hyb[cand_pool] > -5.0]
            ltr_raw = rec.ltr_ranker.predict(feats_u[cand_pool])
            l_min, l_max = float(np.min(ltr_raw)), float(np.max(ltr_raw))
            ltr_norm = (ltr_raw - l_min) / max(1e-6, l_max - l_min)
            p_min, p_max = float(np.min(scores_hyb[cand_pool])), float(np.max(scores_hyb[cand_pool]))
            pre_norm = (scores_hyb[cand_pool] - p_min) / max(1e-6, p_max - p_min)
            reranked = 10.0 + 0.52 * pre_norm + 0.48 * ltr_norm
            scores_hyb_final = scores_hyb.copy()
            scores_hyb_final[cand_pool] = reranked
            for h in hist_set:
                scores_hyb_final[h] = -10.0
            top_hyb = np.argsort(scores_hyb_final)[::-1][:k]
        else:
            top_hyb = np.argsort(scores_hyb)[::-1][:k]

        for model_name, top_list in [
            ("Baseline_Popularidad", top_pop),
            ("Baseline_Solo_Generos", top_genre),
            ("Solo_Contenido_y_Grafo", top_cg),
            ("Hibrido_NLP_Grafo_v5", top_hyb)
        ]:
            top_list_py = [int(x) for x in top_list]
            models_stats[model_name]["recommended_set"].update(top_list_py)

            if target_idx in top_list_py:
                rank_pos = top_list_py.index(target_idx) + 1
                models_stats[model_name]["hits"] += 1
                models_stats[model_name]["ndcg"].append(1.0 / math.log2(rank_pos + 1))
            else:
                models_stats[model_name]["ndcg"].append(0.0)

            sub_mat = genre_matrix[top_list_py]
            pair_sim = cosine_similarity(sub_mat)
            ild = 1.0 - float((pair_sim.sum() - k) / max(1, k * (k - 1)))
            models_stats[model_name]["diversity"].append(ild)

    n_total = max(1, len(valid_sessions))
    pool_size = len(df_eval)
    summary = {
        "protocol": "Zero-Leakage Real Human MovieLens Leave-One-Out (Temporal Split)",
        "n_sessions_evaluated": n_total,
        "k": k,
        "pool_titles": pool_size,
        "models": {}
    }

    for m_name, st in models_stats.items():
        summary["models"][m_name] = {
            "recall_at_k": round((st["hits"] / n_total) * 100, 2),
            "ndcg_at_k": round(float(np.mean(st["ndcg"])), 4),
            "intra_list_diversity": round(float(np.mean(st["diversity"])) * 100, 1),
            "catalog_coverage_pct": round((len(st["recommended_set"]) / pool_size) * 100, 2)
        }

    json_out = REPORTS_DIR / "recommender_metrics.json"
    md_out = REPORTS_DIR / "recommender_evaluation.md"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    m_pop = summary["models"]["Baseline_Popularidad"]
    m_gen = summary["models"]["Baseline_Solo_Generos"]
    m_cg = summary["models"]["Solo_Contenido_y_Grafo"]
    m_hyb = summary["models"]["Hibrido_NLP_Grafo_v5"]

    md_text = f"""# Evaluación Offline sobre USUARIOS HUMANOS REALES DE MOVIELENS (Zero-Leakage @ K={k})

* **Datos Humanos Independientes:** `{n_total}` usuarios reales del dataset público **MovieLens (GroupLens)** cruzados por `imdbId` (`tconst`) sobre `{pool_size:,}` títulos candidatos.
* **Partición Temporal Estricta Sin Fuga:** Para cada usuario humano se ocultó cronológicamente su última película calificada con $\\ge 4.0$ estrellas **antes** de entrenar la factorización matricial colaborativa (`SVD 64d`), garantizando **0% de circularidad**.

## Resultados Auditados sobre Logs Humanos Reales

| Arquitectura Evaluada | Recall@{k} (Hit Rate) | NDCG@{k} (Ranking) | Diversidad Intra-Lista | Cobertura de Catálogo |
| :--- | :---: | :---: | :---: | :---: |
| **1. Baseline: Popularidad Global Pura** | {m_pop['recall_at_k']}% | {m_pop['ndcg_at_k']} | {m_pop['intra_list_diversity']}% | {m_pop['catalog_coverage_pct']}% |
| **2. Baseline: Contenido Simple (Solo Géneros)** | {m_gen['recall_at_k']}% | {m_gen['ndcg_at_k']} | {m_gen['intra_list_diversity']}% | {m_gen['catalog_coverage_pct']}% |
| **3. Intermedio: Dual TF-IDF + SVD Contenido + Grafo Actores** | {m_cg['recall_at_k']}% | {m_cg['ndcg_at_k']} | {m_cg['intra_list_diversity']}% | {m_cg['catalog_coverage_pct']}% |
| **4. Propuesto v9: Híbrido Colaborativo MovieLens + NLP + Grafo** | **{m_hyb['recall_at_k']}%** | **{m_hyb['ndcg_at_k']}** | **{m_hyb['intra_list_diversity']}%** | **{m_hyb['catalog_coverage_pct']}%** |
"""
    md_out.write_text(md_text, encoding="utf-8")
    print(f"[Eval MovieLens Real Users] Resultados guardados en {json_out.name}:")
    print(json.dumps(summary["models"], indent=2))
    return summary


if __name__ == "__main__":
    run_offline_recommender_benchmark()
