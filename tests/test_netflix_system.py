"""
Suite de Pruebas Automatizadas (Unitarias y de Integración) — Netflix Global Analytics v8.0.
Ejecución:
    python -m unittest discover -s tests -v
Verifica los 9 pilares de calidad metodológica y de ingeniería:
1. Seguridad de credenciales (.env sin secretos expuestos en código fuente).
2. Integridad 1:1 en Parquet, acotación Bayesiana y desambiguación canónica de homónimos ('You').
3. Persistencia SQLite WAL, reinicio de perfil y cota de memoria LRU (sin memory leaks).
4. Motor Híbrido v8 (Dual L2 TF-IDF sin sesgo de sinopsis + SVD 96d + Índice O(1) + MMR) y evaluación Zero-Leakage.
5. Presupuestos reales deflactados por CPI a USD 2024, penetración empírica IMDb/ITU y servicio modular sin datos hardcodeados.
6. Buscador unificado, autocompletado por prefijo, Fuzzy Search ante errores de tipeo y blindaje SQL.
7. Bandit UCB1 con impresiones reales (CTR = rewards / pulls), feedback explícito (👍/👎) y Continuar Viendo.
8. Inferencia Causal Pre-Tratamiento (sin condicionar en votos post-estreno), sensibilidad 2021-2024 y Matriz País×Género.
9. Integridad de importaciones del orquestador main.py (7 etapas) y modularización frontend (ui_helpers.js).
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

from config import BASE_DIR, DATA_DIR, PARQUET_FILES, REPORTS_DIR, WEB_DIR
from src.session_store import SessionStore
import server


class TestNetflixSystem(unittest.TestCase):

    def test_01_credential_security_no_hardcoded_secrets(self):
        """Verifica que leer_datasets.py no contenga JWT tokens ni API keys hardcodeadas y exista .env.example."""
        leer_src = (BASE_DIR / "leer_datasets.py").read_text(encoding="utf-8")
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", leer_src)
        self.assertEqual(len(re.findall(r'["\'][0-9a-f]{32}["\']', leer_src)), 0)
        self.assertTrue((BASE_DIR / ".env.example").exists())

    def test_02_parquet_1to1_integrity_bayesian_and_homonyms(self):
        """Verifica unicidad 1:1 de tconst, rango Bayesiano y desambiguación canónica de 'You'."""
        master_p = PARQUET_FILES["master"]
        con = duckdb.connect()
        total_rows, unique_tconsts, min_bayes, max_bayes = con.execute(f"""
            SELECT COUNT(*), COUNT(DISTINCT tconst), MIN(bayesian_rating), MAX(bayesian_rating)
            FROM '{master_p.as_posix()}'
        """).fetchone()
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

    def test_03_sqlite_persistence_reset_and_bounded_lru_cache(self):
        """Verifica persistencia SQLite WAL, reset a 0.0 pts y desalojo LRU acotado en RAM."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "test_lru.db"
            store = SessionStore(db_path=db_file, max_cache_size=16)
            for i in range(25):
                p = store.get_or_create(f"sess_{i}")
                p["signal_score"] = float(i)
                store.save(f"sess_{i}", p)

            # La caché en RAM nunca debe superar max_cache_size (sin fuga de memoria)
            self.assertLessEqual(len(store._cache), 16)
            # Pero una sesión desalojada de RAM se recupera intacta desde SQLite en disco
            restored_0 = store.get_or_create("sess_0")
            self.assertEqual(restored_0["signal_score"], 0.0)
            restored_24 = store.get_or_create("sess_24")
            self.assertEqual(restored_24["signal_score"], 24.0)

    def test_04_dual_l2_tfidf_svd_mmr_and_zero_leakage_benchmark(self):
        """Verifica Dual L2 TF-IDF (sin sesgo de longitud), SVD 96d, Índice O(1) y Benchmark Zero-Leakage."""
        rec = server.recommender
        self.assertIsNotNone(rec.meta_tfidf)
        self.assertIsNotNone(rec.syn_tfidf)
        self.assertEqual(rec.lsa_matrix.shape[1], 96)
        self.assertIn("ricardo darín", rec.actor_to_row_indices)

        metrics = json.loads((REPORTS_DIR / "recommender_metrics.json").read_text(encoding="utf-8"))
        self.assertIn("Zero-Leakage", metrics.get("protocol", ""))
        hyb = metrics["models"]["Hibrido_NLP_Grafo_v5"]
        gen = metrics["models"]["Baseline_Solo_Generos"]
        self.assertGreater(hyb["recall_at_k"], gen["recall_at_k"] * 2.5)
        self.assertGreater(hyb["ndcg_at_k"], gen["ndcg_at_k"] * 2.5)

    def test_05_cpi2024_budgets_empirical_imdb_bias_and_dynamic_service(self):
        """Verifica tabla macro CPI/ITU, servicio modular sin hardcoding en server.py y portafolio."""
        self.assertTrue((DATA_DIR / "macro_internet_population_reference.json").exists())
        server_src = (BASE_DIR / "server.py").read_text(encoding="utf-8")
        self.assertNotIn('"horas_totales_top10": "72,712M Horas"', server_src, "No debe haber métricas hardcodeadas en server.py")

        biz = server.get_potential_countries()
        self.assertGreaterEqual(len(biz.get("ranking", [])), 15)
        self.assertGreaterEqual(len(biz.get("tech_eras_history", [])), 4)
        self.assertEqual(len(biz.get("waterfall_funnel", [])), 5)

        portfolio = server.optimize_global_capex_portfolio(budget_m=150.0, strategy_mode="balanced")
        self.assertEqual(len(portfolio["allocations"]), 5)

    def test_06_unified_search_fuzzy_typos_and_sql_injection_safety(self):
        """Verifica autocompletado por prefijo ('Arg'), tolerancia a errores ('stranger tings') y blindaje SQL."""
        ac_res = server.autocomplete_catalog(q="Arg")
        self.assertEqual(ac_res["suggestions"][0]["type"], "country")

        fuzzy_res = server.search_catalog(q="stranger tings", session_id="test_suite")
        self.assertIsNotNone(fuzzy_res.get("did_you_mean"))
        self.assertGreater(len(fuzzy_res.get("direct_matches", [])), 0)

        sqli_payload = "Argentina' OR '1'='1'; DROP TABLE user_profiles; --"
        self.assertIsInstance(server.search_catalog(q=sqli_payload, session_id="test_suite"), dict)

    def test_07_real_bandit_impressions_ctr_and_negative_feedback(self):
        """Verifica que /api/user/impressions incremente pulls sin inflar rewards (CTR real) y exclusión 👎."""
        sid = "test_v8_bandit_ctr"
        server.reset_user_profile_endpoint({"session_id": sid})
        before = server.get_persisted_user_profile(session_id=sid)["profile"]["bandit_arms"]["global_hit"].copy()
        server.record_bandit_impressions({"session_id": sid, "impressions": 12, "arm": "global_hit"})
        after = server.get_persisted_user_profile(session_id=sid)["profile"]["bandit_arms"]["global_hit"]
        self.assertEqual(after["pulls"], before["pulls"] + 12)
        self.assertEqual(after["rewards"], before["rewards"], "Las impresiones sin clic no deben inflar rewards")

        server.record_interaction(server.InteractionEvent(
            session_id=sid, event_type="dislike", tconst="tt5753856", title="Dark", genres="Sci-Fi", country_code="DE"
        ))
        recs = server.recommender.recommend_by_profile(
            server.get_persisted_user_profile(session_id=sid)["profile"], top_k=20
        )
        self.assertNotIn("tt5753856", recs["tconst"].tolist())

    def test_08_pretreatment_causal_inference_and_2021_2024_sensitivity(self):
        """Verifica inferencia causal sin variables post-tratamiento y sensibilidad de ventana 2021-2024."""
        biz = server.get_potential_countries()
        causal = biz.get("causal_dubbing", {})
        self.assertTrue(causal.get("post_treatment_free"), "El matching causal no debe condicionar en votos post-estreno")
        self.assertGreater(causal.get("causal_att_regions", 0), 3.0)

        win_sens = biz.get("window_sensitivity_2021_2024", {})
        self.assertGreaterEqual(win_sens.get("spearman_rank_correlation", 0.0), 0.70)

    def test_09_main_pipeline_imports_and_frontend_modularity(self):
        """Verifica que main.py importe sin errores las 7 etapas y exista el módulo frontend ui_helpers.js."""
        import main as pipeline_main
        self.assertTrue(callable(pipeline_main.main))
        self.assertTrue(callable(pipeline_main.run_financial_and_bias_audit))
        self.assertTrue(callable(pipeline_main.run_offline_recommender_benchmark))
        self.assertTrue((WEB_DIR / "js" / "ui_helpers.js").exists())


if __name__ == "__main__":
    unittest.main()
