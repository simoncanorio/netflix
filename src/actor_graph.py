"""
Módulo de Sistema de Grafos de Actores y Directores (Actor Collaboration & Affinity Graph v7.0).
Incluye serialización binaria ultrarrápida en disco (output/cache/) con invalidación automática por mtime,
reduciendo el tiempo de arranque del servidor de ~8s a <0.1s.
"""

import pickle
from pathlib import Path
import duckdb
import pandas as pd

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PARQUET_FILES, CACHE_DIR


class ActorAffinityGraph:
    def __init__(self, use_disk_cache: bool = True):
        # actor_name -> dict of {co_actor_name: edge_weight}
        self.co_actor_adj: dict[str, dict[str, float]] = {}
        # actor_name -> list of tconsts
        self.actor_to_titles: dict[str, list[str]] = {}
        # tconst -> {"actors": [str], "directors": [str]}
        self.title_to_cast: dict[str, dict] = {}
        # (actor_a, actor_b) -> shared representative title name
        self.shared_title_Bridge: dict[tuple[str, str], str] = {}
        self._build_or_load_graph(use_disk_cache=use_disk_cache)

    def _build_or_load_graph(self, use_disk_cache: bool = True):
        cast_p = PARQUET_FILES.get("cast")
        master_p = PARQUET_FILES.get("master")
        if not cast_p or not cast_p.exists() or not master_p or not master_p.exists():
            print("[ActorGraph] Advertencia: No se encontró movie_cast.parquet.")
            return

        sig = f"{cast_p.stat().st_mtime_ns}_{master_p.stat().st_mtime_ns}"
        cache_file = CACHE_DIR / "actor_graph_v7.pkl"

        if use_disk_cache and cache_file.exists():
            try:
                cached = pickle.loads(cache_file.read_bytes())
                if cached.get("sig") == sig:
                    self.co_actor_adj = cached["co_actor_adj"]
                    self.actor_to_titles = cached["actor_to_titles"]
                    self.title_to_cast = cached["title_to_cast"]
                    self.shared_title_Bridge = cached["shared_title_Bridge"]
                    print(f"[ActorGraph] Cargado instantáneamente desde caché ({len(self.actor_to_titles):,} actores).")
                    return
            except Exception:
                pass

        print("[ActorGraph] Construyendo Grafo de Colaboración de Actores y Directores...")
        con = duckdb.connect()
        query = f"""
        SELECT 
            c.tconst,
            m.primaryTitle,
            m.bayesian_rating,
            m.numVotes,
            c.actors_str,
            c.directors_str
        FROM '{cast_p.as_posix()}' c
        INNER JOIN '{master_p.as_posix()}' m ON c.tconst = m.tconst
        WHERE m.numVotes >= 1000
        """
        df = con.execute(query).df()
        con.close()

        edge_count = 0
        for row in df.itertuples(index=False):
            tconst = row.tconst
            title_name = row.primaryTitle
            rating_weight = float(row.bayesian_rating or 6.5) / 10.0

            actors_raw = str(row.actors_str) if pd.notna(row.actors_str) else ""
            directors_raw = str(row.directors_str) if pd.notna(row.directors_str) else ""

            actors = list(dict.fromkeys([a.strip() for a in actors_raw.split(",") if a.strip() and a.strip() != "nan"]))
            directors = list(dict.fromkeys([d.strip() for d in directors_raw.split(",") if d.strip() and d.strip() != "nan"]))

            self.title_to_cast[tconst] = {
                "actors": actors,
                "directors": directors
            }

            for act in actors:
                self.actor_to_titles.setdefault(act, []).append(tconst)

            n_act = len(actors)
            for i in range(n_act):
                u = actors[i]
                adj_u = self.co_actor_adj.setdefault(u, {})
                for j in range(i + 1, n_act):
                    v = actors[j]
                    adj_v = self.co_actor_adj.setdefault(v, {})
                    adj_u[v] = adj_u.get(v, 0.0) + rating_weight
                    adj_v[u] = adj_v.get(u, 0.0) + rating_weight
                    self.shared_title_Bridge[(u, v)] = title_name
                    self.shared_title_Bridge[(v, u)] = title_name
                    edge_count += 1

        print(f"  -> Grafo inicializado: {len(self.actor_to_titles):,} actores únicos y {edge_count:,} conexiones de co-actuación.")

        if use_disk_cache:
            try:
                payload = {
                    "sig": sig,
                    "co_actor_adj": self.co_actor_adj,
                    "actor_to_titles": self.actor_to_titles,
                    "title_to_cast": self.title_to_cast,
                    "shared_title_Bridge": self.shared_title_Bridge
                }
                cache_file.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            except Exception:
                pass

    def get_cast_for_title(self, tconst: str) -> dict:
        return self.title_to_cast.get(tconst, {"actors": [], "directors": []})

    def propagate_actor_affinity(self, direct_actors: dict, decay_hop: float = 0.35, top_k_neighbors: int = 8) -> dict:
        """
        Propaga el interés desde los actores favoritos (1-hop) hacia co-estrellas colaboradoras (2-hop).
        """
        if not direct_actors:
            return {}

        suggestions = {}
        sorted_favs = sorted(direct_actors.items(), key=lambda x: x[1], reverse=True)[:8]

        for fav_actor, user_weight in sorted_favs:
            if user_weight <= 0:
                continue
            neighbors = self.co_actor_adj.get(fav_actor, {})
            if not neighbors:
                continue

            for co_actor, collab_weight in sorted(neighbors.items(), key=lambda x: x[1], reverse=True)[:5]:
                if co_actor in direct_actors and direct_actors[co_actor] >= user_weight * 0.8:
                    continue

                propagated_score = round(user_weight * decay_hop * min(1.8, collab_weight), 2)
                bridge_movie = self.shared_title_Bridge.get((fav_actor, co_actor), "Colaboración previa")

                if co_actor not in suggestions or propagated_score > suggestions[co_actor]["score"]:
                    suggestions[co_actor] = {
                        "score": propagated_score,
                        "via_actor": fav_actor,
                        "shared_title": bridge_movie
                    }

        sorted_suggestions = dict(
            sorted(suggestions.items(), key=lambda item: item[1]["score"], reverse=True)[:top_k_neighbors]
        )
        return sorted_suggestions
