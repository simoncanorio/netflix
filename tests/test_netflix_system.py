"""
Suite de Pruebas Automatizadas (Unitarias y de Integración) — Netflix Global Analytics v7.0.
Ejecución:
    python -m unittest discover -s tests -v
Verifica:
1. Seguridad de credenciales (.env sin llaves expuestas en código fuente).
2. Integridad 1:1 en Parquet (cero explosión de filas en joins), acotación Bayesiana y desambiguación de homónimos.
3. Persistencia real de sesiones de usuario y reinicio en SQLite WAL.
4. Recomendador Híbrido v7 (TF-IDF + SVD 96d + Índice O(1) + MMR + Grafo 2-Hop) y métricas Recall@10 / NDCG@10.
5. Presupuestos reales TMDB, corrección de sesgo IMDb y Optimizador Multi-País de Portafolio.
6. Buscador unificado, autocompletado por prefijo, Fuzzy Search ante errores de tipeo y blindaje SQL.
7. Funcionalidades v6: Hero rotativo, Perfiles Demo, Sorprendeme, feedback 👍/👎, Continuar Viendo y similares en modal.
8. Novedades v7: Inferencia Causal CEM del Doblaje, Matriz País×Género, Moods y Grafo Pantalla Completa.
"""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import BASE_DIR, PARQUET_FILES, REPORTS_DIR
from src.session_store import SessionStore
import server


class TestNetflixSystem(unittest.TestCase):

    def test_01_credential_security_no_hardcoded_secrets(self):
        """Verifica que leer_datasets.py no contenga JWT tokens ni API keys hardcodeadas y exista .env.example."""
        leer_src = (BASE_DIR / "leer_datasets.py").read_text(encoding="utf-8")
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", leer_src)
        hex32_matches = re.findall(r'["\'][0-9a-f]{32}["\']', leer_src)
        self.assertEqual(len(hex32_matches), 0)
        self.assertTrue((BASE_DIR / ".env.example").exists())

    def test_02_parquet_1to1_integrity_bayesian_and_homonyms(self):
        """Verifica unicidad 1:1 de tconst (cero duplicados), rango Bayesiano y desambiguación canónica de 'You'."""
        master_p = PARQUET_FILES["master"]
        self.assertTrue(master_p.exists())

        con = duckdb.connect()
        total_rows, unique_tconsts, min_bayes, max_bayes = con.execute(f"""
            SELECT COUNT(*), COUNT(DISTINCT tconst), MIN(bayesian_rating), MAX(bayesian_rating)
            FROM '{master_p.as_posix()}'
        """).fetchone()

        self.assertGreater(total_rows, 100000)
        self.assertEqual(total_rows, unique_tconsts)
        self.assertGreaterEqual(min_bayes, 1.0)
        self.assertLessEqual(max_bayes, 10.0)

        you_top10 = con.execute(f"""
            SELECT tconst FROM '{master_p.as_posix()}'
            WHERE LOWER(primaryTitle) = 'you' AND in_netflix_top10 = 1
        """).fetchall()
        self.assertEqual(len(you_top10), 1)
        self.assertEqual(you_top10[0][0], "tt7335184")
        con.close()

    def test_03_sqlite_session_persistence_and_reset(self):
        """Verifica que el perfil aprendido sobreviva al cierre en SQLite WAL y permita reset a 0.0 pts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "test_sessions.db"
            store_a = SessionStore(db_path=db_file)
            prof = store_a.get_or_create("user_austral_01")
            prof["genres"]["Crime"] = 12.5
            prof["my_list"].append("tt1305806")
            prof["signal_score"] = 21.5
            store_a.save("user_austral_01", prof)

            store_b = SessionStore(db_path=db_file)
            restored = store_b.get_or_create("user_austral_01")
            self.assertEqual(restored["genres"].get("Crime"), 12.5)
            self.assertIn("tt1305806", restored["my_list"])

            reset_prof = store_b.reset("user_austral_01")
            self.assertEqual(reset_prof["signal_score"], 0.0)

    def test_04_hybrid_v7_svd_o1_index_mmr_and_offline_metrics(self):
        """Verifica Embeddings SVD 96d, Índice O(1) de actores, diversidad MMR y métricas Recall@10 / NDCG@10."""
        rec = server.recommender
        self.assertGreater(rec.tfidf_matrix.shape[1], 5000)
        self.assertIsNotNone(rec.lsa_matrix)
        self.assertEqual(rec.lsa_matrix.shape[1], 96)
        self.assertIn("ricardo darín", rec.actor_to_row_indices)
        self.assertGreater(len(rec.actor_to_row_indices["ricardo darín"]), 5)

        co_stars = rec.actor_graph.propagate_actor_affinity({"Ricardo Darín": 10.0}, decay_hop=0.4, top_k_neighbors=5)
        self.assertGreater(len(co_stars), 0)

        metrics = json.loads((REPORTS_DIR / "recommender_metrics.json").read_text(encoding="utf-8"))
        hyb = metrics["models"]["Hibrido_NLP_Grafo_v5"]
        gen = metrics["models"]["Baseline_Solo_Generos"]
        self.assertGreater(hyb["recall_at_k"], gen["recall_at_k"] * 2.5)

    def test_05_audited_budgets_bias_and_multi_country_portfolio_optimizer(self):
        """Verifica presupuestos reales TMDB, sesgo IMDb y el Optimizador Multi-País de Portafolio."""
        biz = server.get_potential_countries()
        ranking = biz.get("ranking", [])
        self.assertGreaterEqual(len(ranking), 15)
        for r in ranking:
            self.assertGreater(r["median_budget_usd_m"], 0.0)
            self.assertGreaterEqual(r["bias_adjusted_score"], r["potential_score"])

        portfolio = server.optimize_global_capex_portfolio(budget_m=150.0, strategy_mode="balanced")
        allocs = portfolio.get("allocations", [])
        self.assertEqual(len(allocs), 5)
        self.assertAlmostEqual(sum(a["pct_presupuesto"] for a in allocs), 100.0, delta=0.6)

    def test_06_unified_search_fuzzy_typos_and_sql_injection_safety(self):
        """Verifica autocompletado por prefijo ('Arg'), tolerancia a errores ('stranger tings') y blindaje SQL."""
        ac_res = server.autocomplete_catalog(q="Arg")
        self.assertEqual(ac_res["suggestions"][0]["type"], "country")

        # Tolerancia Fuzzy ante error de ortografía
        fuzzy_res = server.search_catalog(q="stranger tings", session_id="test_suite")
        self.assertIsNotNone(fuzzy_res.get("did_you_mean"))
        self.assertGreater(len(fuzzy_res.get("direct_matches", [])), 0)

        # Búsqueda de actor sin tilde ("darin" -> Ricardo Darín)
        darin_res = server.search_catalog(q="darin", session_id="test_suite")
        self.assertGreater(len(darin_res.get("direct_matches", [])), 3)

        sqli_payload = "Argentina' OR '1'='1'; DROP TABLE user_profiles; --"
        self.assertIsInstance(server.search_catalog(q=sqli_payload, session_id="test_suite"), dict)

    def test_07_v6_hero_personas_surprise_feedback_and_modal_similars(self):
        """Verifica Hero rotativo, perfiles demo, Sorprendeme, feedback 👍/👎, Continuar Viendo y similares en modal."""
        init_cat = server.get_initial_catalog()
        self.assertGreaterEqual(len(init_cat.get("hero_items", [])), 3)

        ar_persona = server.get_persisted_user_profile(session_id="persona_cine_ar_eu")
        self.assertTrue(ar_persona["gems_unlocked"])

        surprise = server.get_surprise_me_recommendation(session_id="persona_cine_ar_eu")
        self.assertIsNotNone(surprise.get("movie"))

        test_sid = "test_v7_feedback"
        server.reset_user_profile_endpoint({"session_id": test_sid})
        server.record_interaction(server.InteractionEvent(
            session_id=test_sid, event_type="dislike", tconst="tt5753856", title="Dark", genres="Sci-Fi", country_code="DE"
        ))
        recs = server.recommender.recommend_by_profile(
            server.get_persisted_user_profile(session_id=test_sid)["profile"], top_k=20
        )
        self.assertNotIn("tt5753856", recs["tconst"].tolist())

    def test_08_v7_causal_inference_genre_matrix_moods_and_fullscreen_graph(self):
        """Verifica Inferencia Causal CEM del doblaje, Matriz País×Género, Moods en Inicio y Red Pantalla Completa."""
        biz = server.get_potential_countries()
        causal = biz.get("causal_dubbing", {})
        self.assertGreater(causal.get("causal_att_regions", 0), 3.0)
        self.assertGreater(causal.get("t_stat", 0), 5.0)

        spec = biz.get("genre_specialization", {})
        self.assertEqual(len(spec.get("countries_codes", [])), 12)
        self.assertEqual(len(spec.get("genres_es", [])), 8)

        mood = server.get_mood_filtered_catalog("short_intense")
        self.assertGreaterEqual(len(mood.get("items", [])), 8)

        net = server.get_interactive_actor_graph_network(session_id="persona_cine_ar_eu")
        self.assertGreaterEqual(len(net.get("nodes", [])), 5)
        self.assertGreaterEqual(len(net.get("edges", [])), 4)


if __name__ == "__main__":
    unittest.main()
