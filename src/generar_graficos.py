"""
Módulo de Visualización Explicativa — Proyecto Netflix (Metodología Storytelling with Data)
===========================================================================================
Refactoriza las Figuras 1, 2 y 3 (PNG 300 DPI) y el Tablero Ejecutivo HTML (Plotly) aplicando
las 6 lecciones de Cole Nussbaumer Knaflic: elección óptima de gráfico, eliminación de ruido,
jerarquía preatentiva en gris + acento accesible (Azul Petróleo #1F4E79 / Ámbar #D97706),
alineación de lectura en "Z" y Action Titles orientados a decisión.
"""

from __future__ import annotations

from pathlib import Path
import sys

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import OUTPUT_DIR, PARQUET_FILES
from src.swd_style import (
    SWD_PALETTE,
    add_swd_header_and_footer,
    apply_swd_rcparams,
    build_swd_plotly_white_layout,
    fmt_dec_es,
    fmt_int_es,
    style_swd_axes,
)

FIGURES_DIR = OUTPUT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def graficar_evolucion_historica() -> Path:
    """
    Gráfico 1 (SWD): Línea evolutiva limpia con etiquetado directo que muestra el cierre
    de la brecha de derrame internacional (>= 5 regiones) entre producción local y Hollywood.
    """
    apply_swd_rcparams()
    print("-> Generando Gráfico 1 (SWD): Cierre de brecha histórica de exportación...")
    con = duckdb.connect()
    master_p = PARQUET_FILES["master"]

    query = f"""
    WITH categorized AS (
        SELECT
            startYear,
            num_regiones,
            CASE
                WHEN domestic_region IN ('US', 'GB') THEN 'Anglo'
                ELSE 'NoAnglo'
            END AS mercado,
            CASE
                WHEN startYear BETWEEN 1980 AND 1996 THEN 1
                WHEN startYear BETWEEN 1997 AND 2009 THEN 2
                WHEN startYear BETWEEN 2010 AND 2016 THEN 3
                WHEN startYear BETWEEN 2017 AND 2024 THEN 4
                ELSE NULL
            END AS era_idx
        FROM '{master_p.as_posix()}'
        WHERE domestic_region NOT IN ('UNKNOWN', 'XWW', 'XWG')
    )
    SELECT
        era_idx,
        mercado,
        COUNT(*) AS n_obras,
        ROUND(AVG(CASE WHEN num_regiones >= 5 THEN 1.0 ELSE 0.0 END) * 100.0, 1) AS pct_spillover
    FROM categorized
    WHERE era_idx IS NOT NULL
    GROUP BY era_idx, mercado
    ORDER BY era_idx, mercado;
    """
    df = con.execute(query).df()
    con.close()

    era_labels = [
        "VHS\n(1980–1996)",
        "DVD\n(1997–2009)",
        "Streaming Inicial\n(2010–2016)",
        "Global SVOD\n(2017–2024)",
    ]
    x = np.arange(len(era_labels))
    anglo = df[df["mercado"] == "Anglo"].sort_values("era_idx")["pct_spillover"].values
    non_anglo = df[df["mercado"] == "NoAnglo"].sort_values("era_idx")["pct_spillover"].values
    n_total = int(df["n_obras"].sum())

    gap_dvd = round(float(anglo[1] - non_anglo[1]), 1)
    gap_svod = round(float(anglo[3] - non_anglo[3]), 1)

    fig, ax = plt.subplots(figsize=(11.2, 6.2), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.77, top=0.80, bottom=0.16)

    # Serie de contexto en segundo plano: Mercado Anglosajón (gris neutro)
    ax.plot(x, anglo, color=SWD_PALETTE["context_mid"], linewidth=2.1, linestyle="--", zorder=2)
    ax.scatter([x[0], x[-1]], [anglo[0], anglo[-1]], color=SWD_PALETTE["context_mid"], s=42, zorder=3)

    # Serie protagonista en primer plano: Producción Internacional No-Anglo (Azul Petróleo)
    ax.plot(x, non_anglo, color=SWD_PALETTE["accent"], linewidth=3.4, zorder=4)
    ax.scatter([x[0], x[1], x[-1]], [non_anglo[0], non_anglo[1], non_anglo[-1]], color=SWD_PALETTE["accent"], s=62, zorder=5)

    # Etiquetas puntuales sólo en hitos clave (inicio, valle DVD y cierre SVOD)
    ax.text(x[0] - 0.06, anglo[0] + 2.2, fmt_dec_es(anglo[0], 1, "%"), ha="center", va="bottom", fontsize=9.5, color=SWD_PALETTE["context_dark"])
    ax.text(x[0] - 0.06, non_anglo[0] - 3.6, fmt_dec_es(non_anglo[0], 1, "%"), ha="center", va="top", fontsize=9.8, fontweight="bold", color=SWD_PALETTE["accent"])
    ax.text(x[1], non_anglo[1] - 3.8, f"Mínimo DVD: {fmt_dec_es(non_anglo[1], 1, '%')}", ha="center", va="top", fontsize=9.2, color=SWD_PALETTE["accent"])

    # Etiquetado directo al final de cada serie (principio de Proximidad y Similitud, cero caja de leyenda)
    ax.text(
        x[-1] + 0.09, anglo[-1] + 0.8,
        f"{fmt_dec_es(anglo[-1], 1, '%')}  Anglosajón (US/UK)",
        ha="left", va="center", fontsize=10.2, color=SWD_PALETTE["context_dark"],
    )
    ax.text(
        x[-1] + 0.09, non_anglo[-1] - 0.8,
        f"{fmt_dec_es(non_anglo[-1], 1, '%')}  Internacional (No-Anglo)",
        ha="left", va="center", fontsize=10.6, fontweight="bold", color=SWD_PALETTE["accent"],
    )

    # Anotación visual directa del cierre de brecha (de 22 pp en DVD a 7,3 pp en Global SVOD)
    ax.plot([x[1], x[1]], [non_anglo[1] + 1.2, anglo[1] - 1.2], color=SWD_PALETTE["context_light"], linestyle=":", linewidth=1.3)
    ax.text(x[1] + 0.06, (non_anglo[1] + anglo[1]) / 2, f"Brecha:\n{fmt_dec_es(gap_dvd, 1, ' pp')}", fontsize=8.8, color=SWD_PALETTE["context_dark"], va="center")

    ax.annotate(
        "", xy=(x[-1], non_anglo[-1] + 0.6), xytext=(x[-1], anglo[-1] - 0.6),
        arrowprops=dict(arrowstyle="<->", color=SWD_PALETTE["contrast"], lw=1.6),
    )
    ax.annotate(
        f"Brecha mínima:\n{fmt_dec_es(gap_svod, 1, ' pp')}",
        xy=(x[-1] - 0.02, (non_anglo[-1] + anglo[-1]) / 2),
        xytext=(x[-1] - 0.34, 68.0),
        ha="right", va="center", fontsize=9.3, fontweight="bold", color=SWD_PALETTE["contrast"],
        arrowprops=dict(arrowstyle="->", color=SWD_PALETTE["contrast"], lw=1.1, connectionstyle="arc3,rad=-0.18"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(era_labels, fontsize=10)
    ax.set_xlim(-0.25, 3.22)
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])

    style_swd_axes(ax, xlabel="Hito tecnológico de distribución", ylabel="Obras con derrame ≥ 5 países", grid_axis="y")

    add_swd_header_and_footer(
        fig,
        action_title=f"El streaming global redujo a solo {fmt_dec_es(gap_svod, 1)} puntos la brecha de exportación frente a Hollywood",
        subtitle="Porcentaje de obras que alcanzan distribución en ≥ 5 mercados internacionales según era tecnológica (1980–2024)",
        footnote=f"Fuente: IMDb Core Datasets (title.akas + title.basics con país productor desambiguado) | N = {fmt_int_es(n_total)} obras auditadas.",
    )

    out_file = FIGURES_DIR / "1_evolucion_spillover_tecnologico.png"
    fig.savefig(out_file)
    plt.close(fig)
    print(f"  [OK] Guardado en: {out_file.name}")
    return out_file


def graficar_matriz_hubs_y_joyas() -> Path:
    """
    Gráfico 2 (SWD): Scatterplot estratégico limpio sin colisiones de texto.
    Contexto en gris suave; foco exclusivo en las '2 perlas': Hubs Tier 1 (Azul Petróleo) y
    Joyas Low-Cost < USD 5M (Ámbar).
    """
    apply_swd_rcparams()
    print("-> Generando Gráfico 2 (SWD): Matriz estratégica sin colisiones de texto...")
    con = duckdb.connect()
    hubs_p = PARQUET_FILES["hubs"]
    df_hubs = con.execute(f"SELECT * FROM '{hubs_p.as_posix()}'").df()
    con.close()

    fig, ax = plt.subplots(figsize=(12.2, 7.2), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.96, top=0.80, bottom=0.14)

    is_tier1 = df_hubs["estrategia_netflix"].str.contains("Tier 1", na=False)
    is_gem = df_hubs["estrategia_netflix"].str.contains("Joya", na=False)
    is_context = ~(is_tier1 | is_gem)

    x_min = float(df_hubs["reach_lift"].min()) - 1.6
    x_max = float(df_hubs["reach_lift"].max()) + 2.8
    y_min = float(df_hubs["rating_lift"].min()) - 0.05
    y_max = float(df_hubs["rating_lift"].max()) + 0.115

    # Sombreado muy sutil del cuadrante objetivo (Hubs integrales: Reach Lift > 0 y Rating Lift > 0)
    ax.fill_between([0, x_max], 0, y_max, color=SWD_PALETTE["accent_soft"], alpha=0.30, zorder=0)

    # Líneas de referencia discretas (Benchmark Global = 0,0)
    ax.axhline(0, color=SWD_PALETTE["context_mid"], linestyle="--", linewidth=0.95, zorder=1)
    ax.axvline(0, color=SWD_PALETTE["context_mid"], linestyle="--", linewidth=0.95, zorder=1)

    def _bubble_sizes(series_n: pd.Series) -> np.ndarray:
        return np.clip(np.sqrt(series_n.values.astype(float)) * 5.2, 36.0, 440.0)

    # 1. Contexto en segundo plano (gris translúcido sin bordes negros)
    sub_ctx = df_hubs[is_context]
    ax.scatter(
        sub_ctx["reach_lift"], sub_ctx["rating_lift"],
        s=_bubble_sizes(sub_ctx["total_titulos"]),
        color=SWD_PALETTE["context_light"], alpha=0.58, edgecolors=SWD_PALETTE["context_mid"], linewidths=0.6, zorder=2,
    )

    # 2. Joyas Low-Cost (< USD 5M) en Ámbar Cálido
    sub_gem = df_hubs[is_gem].sort_values("rating_lift", ascending=False)
    ax.scatter(
        sub_gem["reach_lift"], sub_gem["rating_lift"],
        s=_bubble_sizes(sub_gem["total_titulos"]),
        color=SWD_PALETTE["contrast"], alpha=0.88, edgecolors="white", linewidths=0.9, zorder=4,
    )

    # 3. Hubs Tier 1 (Estudio Propio) en Azul Petróleo protagonista
    sub_t1 = df_hubs[is_tier1].sort_values("millones_horas_netflix", ascending=False)
    ax.scatter(
        sub_t1["reach_lift"], sub_t1["rating_lift"],
        s=_bubble_sizes(sub_t1["total_titulos"]),
        color=SWD_PALETTE["accent"], alpha=0.92, edgecolors="white", linewidths=1.1, zorder=5,
    )

    # Selección curada y algoritmo anti-colisión para etiquetar sólo los mercados clave
    priority_codes = ["KR", "IN", "JP", "ES", "AR", "TR", "DK", "HK", "RO", "RS", "TH", "CL", "CN"]
    candidates = []
    for code in priority_codes:
        m = df_hubs[df_hubs["codigo_pais"] == code]
        if not m.empty:
            candidates.append(m.iloc[0])

    placed_pts: list[tuple[float, float]] = []
    x_span = max(1.0, x_max - x_min)
    y_span = max(0.1, y_max - y_min)

    offsets_try = [(0.18, 0.010), (0.18, -0.015), (-0.18, 0.012), (0.0, 0.018), (-0.20, -0.016)]
    for row in candidates:
        rx, ry = float(row["reach_lift"]), float(row["rating_lift"])
        strat = str(row["estrategia_netflix"])
        lbl_color = (
            SWD_PALETTE["accent"] if "Tier 1" in strat
            else (SWD_PALETTE["contrast"] if "Joya" in strat else SWD_PALETTE["context_dark"])
        )
        lbl_weight = "bold" if ("Tier 1" in strat or "Joya" in strat) else "normal"
        raw_lbl = str(row["pais"]) + (" (Restringido)" if row["codigo_pais"] == "CN" else "")

        chosen = None
        row_offsets = [(-0.22, -0.004)] + offsets_try if row["codigo_pais"] == "KR" else offsets_try
        for dx_f, dy_f in row_offsets:
            tx = rx + dx_f * (x_span * 0.06)
            ty = ry + dy_f * (y_span / 0.55)
            # Evitar cualquier solapamiento normalizando distancias en espacio visual
            conflict = any(
                (abs(tx - px_prev) / x_span < 0.125) and (abs(ty - py_prev) / y_span < 0.058)
                for px_prev, py_prev in placed_pts
            )
            if not conflict and (x_min + 0.4 <= tx <= x_max - 1.4) and (y_min + 0.02 <= ty <= y_max - 0.03):
                chosen = (tx, ty, "left" if dx_f >= 0 else "right")
                break

        if chosen is not None:
            tx, ty, ha_align = chosen
            placed_pts.append((tx, ty))
            ax.annotate(
                raw_lbl,
                xy=(rx, ry), xytext=(tx, ty),
                ha=ha_align, va="center", fontsize=8.9, fontweight=lbl_weight, color=lbl_color,
                arrowprops=dict(arrowstyle="-", color=SWD_PALETTE["context_light"], lw=0.7, shrinkA=2, shrinkB=4),
                zorder=6,
            )

    # Anotaciones de cuadrantes 100% dentro del área del gráfico (transAxes evita cortes fuera de margen)
    ax.text(
        0.985, 0.965,
        "CUADRANTE OBJETIVO: HUBS TIER 1\nAlta calidad + exportación transfronteriza (Estudio Propio)",
        transform=ax.transAxes, ha="right", va="top", fontsize=9.3, fontweight="bold", color=SWD_PALETTE["accent"],
    )
    ax.text(
        0.015, 0.965,
        "JOYAS LOW-COST (< USD 5M)\nAlta calidad local • Adquisición temprana / First-Look Deals",
        transform=ax.transAxes, ha="left", va="top", fontsize=9.2, fontweight="bold", color=SWD_PALETTE["contrast"],
    )
    ax.text(
        0.985, 0.03,
        "Tamaño del círculo = volumen de obras auditadas (2015–2024)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=SWD_PALETTE["context_dark"],
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    style_swd_axes(
        ax,
        xlabel="Diferencial de alcance internacional vs. promedio global (N° de mercados)",
        ylabel="Diferencial de calidad Bayesiana vs. promedio global (pts)",
        grid_axis=None,
    )

    add_swd_header_and_footer(
        fig,
        action_title="Corea del Sur lidera los hubs integrales; Europa del Este y Sudamérica destacan en licencias low-cost",
        subtitle="Posición relativa frente al benchmark global (2015–2024) • Azul: Hubs Tier 1 | Ámbar: Joyas < USD 5M | Gris: Mercados maduros o restringidos",
        footnote=f"Fuente: Catálogo maestro IMDb desambiguado + Costos reales CPI USD 2024 + Netflix Top 10 | N = {len(df_hubs)} países (≥ 25 obras, excl. US/UK).",
    )

    out_file = FIGURES_DIR / "2_cuadrante_hubs_y_joyas.png"
    fig.savefig(out_file)
    plt.close(fig)
    print(f"  [OK] Guardado en: {out_file.name}")
    return out_file


def graficar_horas_netflix_por_pais() -> Path:
    """
    Gráfico 3 (SWD): Barras horizontales ordenadas sin eje X ni grillas redundantes,
    destacando en Azul Petróleo únicamente al Top 3 que concentra la mayoría del consumo.
    """
    apply_swd_rcparams()
    print("-> Generando Gráfico 3 (SWD): Concentración de horas Netflix Top 10 en el Top 3...")
    con = duckdb.connect()
    hubs_p = PARQUET_FILES["hubs"]

    df_all = con.execute(f"""
        SELECT pais, codigo_pais, millones_horas_netflix, titulos_top10_netflix
        FROM '{hubs_p.as_posix()}'
        WHERE millones_horas_netflix > 0
        ORDER BY millones_horas_netflix DESC
    """).df()
    con.close()

    total_non_anglo_hours = float(df_all["millones_horas_netflix"].sum())
    df = df_all.head(12).iloc[::-1].reset_index(drop=True)  # Mayor arriba
    top3_codes = set(df_all.head(3)["codigo_pais"].tolist())
    top3_share_pct = round(float(df_all.head(3)["millones_horas_netflix"].sum()) / max(1.0, total_non_anglo_hours) * 100.0)

    fig, ax = plt.subplots(figsize=(11.2, 6.6), dpi=300)
    fig.subplots_adjust(left=0.20, right=0.92, top=0.80, bottom=0.11)

    y_pos = np.arange(len(df))
    bar_colors = [SWD_PALETTE["accent"] if c in top3_codes else SWD_PALETTE["context_light"] for c in df["codigo_pais"]]

    # Ancho de barra (0.68) > espacio blanco entre barras (0.32), línea base estricta en 0, sin borde negro
    bars = ax.barh(y_pos, df["millones_horas_netflix"].values, height=0.68, color=bar_colors, edgecolor="none", zorder=3)

    max_v = float(df["millones_horas_netflix"].max())
    for idx_b, (bar, (_, row)) in enumerate(zip(bars, df.iterrows())):
        val = float(row["millones_horas_netflix"])
        is_focus = row["codigo_pais"] in top3_codes
        ax.text(
            val + max_v * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{fmt_int_es(val)} M h",
            ha="left", va="center",
            fontsize=9.8 if is_focus else 9.2,
            fontweight="bold" if is_focus else "normal",
            color=SWD_PALETTE["accent"] if is_focus else SWD_PALETTE["context_dark"],
        )

    # Anotación contextual directa para el bloque Top 3
    ax.annotate(
        f"India, Corea del Sur y Japón concentran el {top3_share_pct}%\nde todas las horas vistas fuera de US/UK\n({fmt_int_es(df_all.head(3)['millones_horas_netflix'].sum())} M de {fmt_int_es(total_non_anglo_hours)} M h totales)",
        xy=(float(df_all.iloc[1]["millones_horas_netflix"]) + max_v * 0.16, len(df) - 2.0),
        xytext=(max_v * 0.42, len(df) - 4.5),
        ha="left", va="center", fontsize=9.6, fontweight="bold", color=SWD_PALETTE["accent"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor=SWD_PALETTE["accent_soft"], edgecolor="none", alpha=0.55),
        arrowprops=dict(arrowstyle="->", color=SWD_PALETTE["accent"], lw=1.2, connectionstyle="arc3,rad=-0.15"),
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["pais"].tolist(), fontsize=9.8)
    for tick_lbl, code in zip(ax.get_yticklabels(), df["codigo_pais"]):
        if code in top3_codes:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(SWD_PALETTE["title"])

    ax.set_xlim(0, max_v * 1.22)
    ax.set_xticks([])
    style_swd_axes(ax, xlabel=None, ylabel=None, show_left=True, show_bottom=False, grid_axis=None)

    add_swd_header_and_footer(
        fig,
        action_title=f"India, Corea del Sur y Japón concentran el {top3_share_pct}% del consumo global no anglosajón en Netflix Top 10",
        subtitle="Millones de horas vistas acumuladas en rankings semanales oficiales de Netflix por país productor (Top 12 no anglosajón)",
        footnote=f"Fuente: Netflix Top 10 Oficial cruzado 1:1 con catálogo maestro IMDb | Total no anglosajón = {fmt_int_es(total_non_anglo_hours)} millones de horas.",
    )

    out_file = FIGURES_DIR / "3_top_paises_horas_netflix.png"
    fig.savefig(out_file)
    plt.close(fig)
    print(f"  [OK] Guardado en: {out_file.name}")
    return out_file


def generar_dashboard_interactivo_html() -> Path:
    """Genera `output/dashboard_netflix.html` alineado 100% con la metodología Storytelling with Data."""
    print("-> Generando Dashboard Ejecutivo HTML con estilo Storytelling with Data...")
    con = duckdb.connect()
    hubs_p = PARQUET_FILES["hubs"]
    master_p = PARQUET_FILES["master"]
    df_hubs = con.execute(f"SELECT * FROM '{hubs_p.as_posix()}'").df()

    total_titulos, total_horas_b, svod_spillover_pct = con.execute(f"""
        SELECT
            COUNT(*),
            ROUND(COALESCE(SUM(CASE WHEN domestic_region NOT IN ('US', 'GB') THEN netflix_horas_vistas ELSE 0 END), 0) / 1e9, 1),
            ROUND(AVG(CASE WHEN startYear BETWEEN 2017 AND 2024 AND domestic_region NOT IN ('US', 'GB', 'UNKNOWN') AND num_regiones >= 5 THEN 1.0
                           WHEN startYear BETWEEN 2017 AND 2024 AND domestic_region NOT IN ('US', 'GB', 'UNKNOWN') THEN 0.0
                           ELSE NULL END) * 100.0, 1)
        FROM '{master_p.as_posix()}'
    """).fetchone()
    con.close()

    # Scatter interactivo SWD (sin combinaciones rojo+verde, títulos de acción a la izquierda)
    def _map_swd_group(s: str) -> tuple[str, str]:
        if "Tier 1" in s:
            return ("Hub Tier 1 (Estudio Propio)", SWD_PALETTE["accent"])
        if "Joya" in s:
            return ("Joya Low-Cost (< USD 5M)", SWD_PALETTE["contrast"])
        return ("Contexto (Maduro / Regional / Restringido)", SWD_PALETTE["context_light"])

    fig_scatter = go.Figure()
    for grp_label, grp_color in [
        ("Contexto (Maduro / Regional / Restringido)", SWD_PALETTE["context_light"]),
        ("Joya Low-Cost (< USD 5M)", SWD_PALETTE["contrast"]),
        ("Hub Tier 1 (Estudio Propio)", SWD_PALETTE["accent"]),
    ]:
        mask = df_hubs["estrategia_netflix"].apply(lambda s: _map_swd_group(str(s))[0] == grp_label)
        sub = df_hubs[mask]
        show_txt = [r["codigo_pais"] if ("Tier 1" in str(r["estrategia_netflix"]) or r["codigo_pais"] in ("RO", "TH", "CL")) else "" for _, r in sub.iterrows()]
        fig_scatter.add_trace(go.Scatter(
            x=sub["reach_lift"],
            y=sub["rating_lift"],
            mode="markers+text",
            name=grp_label,
            text=show_txt,
            textposition="top center",
            textfont={"color": SWD_PALETTE["title"], "size": 10},
            marker={
                "size": np.clip(np.sqrt(sub["total_titulos"].values) * 1.4, 9, 36),
                "color": grp_color,
                "opacity": 0.88 if grp_color != SWD_PALETTE["context_light"] else 0.55,
                "line": {"width": 1, "color": "#FFFFFF"},
            },
            hovertemplate="<b>%{customdata[0]}</b><br>Estrategia: %{customdata[1]}<br>Nota Bayesiana: %{customdata[2]}<br>Regiones: %{customdata[3]}<br>Horas Top 10: %{customdata[4]} M<extra></extra>",
            customdata=sub[["pais", "estrategia_netflix", "rating_bayesiano_medio", "promedio_regiones", "millones_horas_netflix"]].values,
        ))

    lay_sc = build_swd_plotly_white_layout(
        action_title="Corea del Sur lidera los hubs integrales; Europa del Este y Sudamérica destacan en licencias low-cost",
        subtitle="Diferencial de calidad Bayesiana vs. diferencial de alcance internacional (2015–2024)",
        xaxis_title="Diferencial de alcance internacional vs. promedio global (mercados)",
        yaxis_title="Diferencial de calidad Bayesiana (pts)",
        height=520,
    )
    lay_sc["showlegend"] = True
    lay_sc["legend"] = {"orientation": "h", "x": 0.0, "y": 1.03, "font": {"size": 11}}
    fig_scatter.update_layout(**lay_sc)
    fig_scatter.add_hline(y=0, line_dash="dash", line_color=SWD_PALETTE["context_mid"], line_width=1)
    fig_scatter.add_vline(x=0, line_dash="dash", line_color=SWD_PALETTE["context_mid"], line_width=1)

    df_net = df_hubs[df_hubs["millones_horas_netflix"] > 0].sort_values("millones_horas_netflix", ascending=True).tail(12)
    top3_set = set(df_net.tail(3)["codigo_pais"].tolist())
    bar_cols = [SWD_PALETTE["accent"] if c in top3_set else SWD_PALETTE["context_light"] for c in df_net["codigo_pais"]]
    fig_bars = go.Figure(go.Bar(
        x=df_net["millones_horas_netflix"],
        y=df_net["pais"],
        orientation="h",
        marker={"color": bar_cols},
        text=[f"{fmt_int_es(v)} M h" for v in df_net["millones_horas_netflix"]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Horas acumuladas: %{x:,.0f} M h<extra></extra>",
    ))
    lay_bar = build_swd_plotly_white_layout(
        action_title="India, Corea del Sur y Japón concentran más del 80% de las horas vistas no anglosajonas",
        subtitle="Millones de horas acumuladas en Netflix Top 10 Oficial por país productor (Top 12)",
        xaxis_title="",
        yaxis_title="",
        height=500,
    )
    lay_bar["xaxis"]["showticklabels"] = False
    lay_bar["xaxis"]["linecolor"] = "#FFFFFF"
    lay_bar["yaxis"]["showgrid"] = False
    lay_bar["margin"]["l"] = 170
    lay_bar["margin"]["r"] = 90
    fig_bars.update_layout(**lay_bar)

    html_content = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>Reporte Ejecutivo Storytelling with Data — Estrategia Internacional Netflix</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 0; background-color: #F8FAFC; color: #262626; }}
        .header {{ background: #FFFFFF; padding: 26px 44px; border-bottom: 1px solid #E2E8F0; }}
        .header h1 {{ margin: 0; color: #1F4E79; font-size: 23px; font-weight: 700; }}
        .header p {{ margin: 6px 0 0 0; color: #52525B; font-size: 14px; }}
        .container {{ max-width: 1220px; margin: 28px auto; padding: 0 24px; }}
        .kpi-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-bottom: 26px; }}
        .kpi-card {{ background: #FFFFFF; padding: 18px 22px; border-radius: 6px; border: 1px solid #E2E8F0; border-left: 4px solid #1F4E79; }}
        .kpi-title {{ font-size: 12px; color: #52525B; margin-bottom: 4px; }}
        .kpi-value {{ font-size: 28px; font-weight: 700; color: #1F4E79; }}
        .card {{ background: #FFFFFF; border-radius: 6px; border: 1px solid #E2E8F0; padding: 20px 24px; margin-bottom: 24px; }}
        .footer {{ max-width: 1220px; margin: 0 auto; padding: 12px 24px 36px; color: #71717A; font-size: 12px; text-align: left; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Estrategia de Inversión Internacional en Producción Audiovisual</h1>
        <p>Síntesis explicativa bajo metodología Storytelling with Data sobre {fmt_int_es(total_titulos)} obras auditadas (1980–2024)</p>
    </div>
    <div class="container">
        <div class="kpi-row">
            <div class="kpi-card">
                <div class="kpi-title">Universo Auditado Sin Explosión 1:1</div>
                <div class="kpi-value">{fmt_int_es(total_titulos)} obras</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Consumo No-Anglosajón Verificado</div>
                <div class="kpi-value">{fmt_dec_es(float(total_horas_b or 0), 1)} mil M h</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Tasa de Derrame Internacional en SVOD (≥ 5 países)</div>
                <div class="kpi-value">{fmt_dec_es(float(svod_spillover_pct or 0), 1, "%")}</div>
            </div>
        </div>
        <div class="card">{fig_scatter.to_html(full_html=False, include_plotlyjs=False)}</div>
        <div class="card">{fig_bars.to_html(full_html=False, include_plotlyjs=False)}</div>
    </div>
    <div class="footer">
        Fuente: IMDb Core Datasets + Netflix Top 10 Oficial + Costos reales CPI USD 2024 | Taller 2 — Universidad Austral.
    </div>
</body>
</html>"""

    out_html = OUTPUT_DIR / "dashboard_netflix.html"
    out_html.write_text(html_content, encoding="utf-8")
    print(f"  [OK] Dashboard interactivo SWD generado en: {out_html.name}")
    return out_html


def main() -> None:
    print("=" * 72)
    print("GENERADOR DE VISUALIZACIONES STORYTELLING WITH DATA (NETFLIX)")
    print("=" * 72)
    graficar_evolucion_historica()
    graficar_matriz_hubs_y_joyas()
    graficar_horas_netflix_por_pais()
    generar_dashboard_interactivo_html()
    print("=" * 72)


if __name__ == "__main__":
    main()
