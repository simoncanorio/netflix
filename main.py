"""
Orquestador Principal del Pipeline de Analítica, Econometría Causal e IA Colaborativa para Netflix (v9.0).
Permite ejecutar etapas individuales o el pipeline reproducible completo de punta a punta:

Uso:
    python main.py --all           # Ejecuta las 7 etapas completas (Ingesta -> Causalidad -> Benchmark MovieLens)
    python main.py --stage 1       # Etapa 1: Ingesta DuckDB, Downcasting y Parquet Snappy
    python main.py --stage 2       # Etapa 2: Joins 1:1, País Productor Real (sin sesgo alfabético/XWW), Directores (99.1%) y Bayes
    python main.py --stage 3       # Etapa 3: Evolución Histórica (VHS a Global SVOD, umbral unificado >=5 regiones)
    python main.py --stage 4       # Etapa 4: Matriz de Hubs, Co-Producciones Maduras, Joyas Low-Cost y Control Regulatorio (China/Rusia)
    python main.py --stage 5       # Etapa 5: Motor Híbrido v9 (Filtrado Colaborativo Real MovieLens 64d + Dual TF-IDF + SVD 96d + Grafo O(1))
    python main.py --stage 6       # Etapa 6: Presupuestos USD Constantes 2024 (CPI), Sesgo Empírico IMDb/ITU y Causalidad Pre-Tratamiento
    python main.py --stage 7       # Etapa 7: Evaluación Leave-One-Out sobre Usuarios Humanos Reales de MovieLens (Zero-Leakage)
"""

import argparse
import time

from config import REPORTS_DIR, PARQUET_DIR
from src.stage1_ingestion import run_stage1
from src.stage2_eda_cleaning import run_stage2
from src.stage3_history_trends import run_stage3
from src.stage4_hubs_decision import run_stage4
from src.stage5_recommender import run_stage5
from src.audit_budgets_and_bias import run_financial_and_bias_audit
from src.causal_and_genre_analytics import run_causal_and_genre_analytics
from src.evaluate_recommender import run_offline_recommender_benchmark
from src.investment_ml_model import run_investment_ml_pipeline


def main():
    parser = argparse.ArgumentParser(description="Pipeline Integral de Ciencia de Datos e IA para Netflix v8.0")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4, 5, 6, 7], help="Ejecutar una etapa específica (1 a 7)")
    parser.add_argument("--all", action="store_true", help="Ejecutar las 7 etapas en orden secuencial")

    args = parser.parse_args()
    run_all = args.all or (args.stage is None)

    t_start = time.time()
    print("=" * 78)
    print("PIPELINE INTEGRAL DATA SCIENCE, ECONOMETRÍA CAUSAL & GRAPH AI — NETFLIX v8.0")
    print("=" * 78)

    if run_all or args.stage == 1:
        print("\n>>> ETAPA 1: Ingesta DuckDB, Profiling y Optimización Parquet")
        run_stage1()

    if run_all or args.stage == 2:
        print("\n>>> ETAPA 2: Limpieza, Desambiguación Homónima SQL, Países TMDB y Promedio Bayesiano")
        run_stage2()

    if run_all or args.stage == 3:
        print("\n>>> ETAPA 3: Análisis Histórico de Globalización y Spillover (1980-2024)")
        run_stage3()

    if run_all or args.stage == 4:
        print("\n>>> ETAPA 4: Identificación de Hubs Internacionales y Joyas Escondidas")
        run_stage4()

    if run_all or args.stage == 5:
        print("\n>>> ETAPA 5: Indexación Motor Híbrido v8 (Dual TF-IDF + SVD + Grafo Actores + MMR)")
        run_stage5()

    if run_all or args.stage == 6:
        print("\n>>> ETAPA 6: Presupuestos TMDB (USD 2024 CPI), Penetración Empírica IMDb y Causalidad Pre-Tratamiento")
        run_financial_and_bias_audit(max_api_fetches=0)
        run_causal_and_genre_analytics()

    if run_all or args.stage == 7:
        print("\n>>> ETAPA 7: Evaluación Usuarios Reales MovieLens + Pipeline ML Dual de Inversión (Éxito, Internacionalización y Países)")
        run_offline_recommender_benchmark()
        run_investment_ml_pipeline()

    t_total = time.time() - t_start
    print("\n" + "=" * 78)
    print(f"PIPELINE COMPLETO FINALIZADO EN {t_total:.2f} SEGUNDOS.")
    print(f"Parquets en: {PARQUET_DIR.resolve()}")
    print(f"Reportes en: {REPORTS_DIR.resolve()}")
    print("=" * 78)


if __name__ == "__main__":
    main()
