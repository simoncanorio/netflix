"""
Módulo Centralizado de Estilo Visual — Metodología Storytelling with Data (Cole Nussbaumer Knaflic)
===================================================================================================
Garantiza consistencia visual, jerarquía preatentiva, accesibilidad cromática (cero rojo+verde) y
alineación de lectura en "Z" en todos los gráficos estáticos (Matplotlib/Seaborn 300 DPI) y en el
tablero ejecutivo HTML (Plotly) del proyecto.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Paleta ejecutiva accesible para daltonismo (Azul Petróleo + Ámbar Cálido sobre escala de grises)
SWD_PALETTE = {
    "bg": "#FFFFFF",
    "title": "#262626",           # Gris carbón oscuro (nunca negro puro estridente)
    "subtitle": "#52525B",        # Gris medio para subtítulo descriptivo
    "footnote": "#71717A",        # Gris suave para fuente y tamaño muestral N
    "axis_text": "#52525B",       # Etiquetas de ejes y ticks
    "spine": "#CBD5E1",           # Línea de eje sutil
    "grid": "#F1F5F9",            # Grilla ultra fina (solo cuando es indispensable)
    "context_light": "#CBD5E1",   # Barras/puntos de contexto en segundo plano
    "context_pale": "#E2E8F0",    # Relleno muy suave de contexto
    "context_mid": "#94A3B8",     # Serie secundaria de referencia (ej. US/GB o baseline lineal)
    "context_dark": "#475569",    # Texto secundario de contexto
    "accent": "#1F4E79",          # Foco primario (~10% visual): Azul Petróleo Ejecutivo
    "accent_mid": "#2B6CB0",      # Tono intermedio monocromático azul
    "accent_soft": "#DBEAFE",     # Sombreado suave de región objetivo
    "contrast": "#D97706",        # Foco secundario / contraste accesible: Ámbar Cálido
    "contrast_soft": "#FEF3C7",   # Sombreado suave ámbar
}

# Mapa de calor monocromático limpio (Blanco -> Azul Petróleo) para matrices con leyenda BAJO-ALTO
SWD_MONOCHROME_CMAP = LinearSegmentedColormap.from_list(
    "swd_petrol_mono",
    ["#F8FAFC", "#DBEAFE", "#93C5FD", "#3B82F6", "#1F4E79"],
    N=256,
)

FONT_STACK = ["Segoe UI", "DejaVu Sans", "Arial", "Helvetica", "sans-serif"]


def apply_swd_rcparams() -> None:
    """Aplica la configuración base minimalista Storytelling with Data en Matplotlib."""
    mpl.rcParams.update({
        "figure.facecolor": SWD_PALETTE["bg"],
        "axes.facecolor": SWD_PALETTE["bg"],
        "savefig.facecolor": SWD_PALETTE["bg"],
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "font.size": 10.5,
        "text.color": SWD_PALETTE["title"],
        "axes.labelcolor": SWD_PALETTE["axis_text"],
        "axes.edgecolor": SWD_PALETTE["spine"],
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.color": SWD_PALETTE["axis_text"],
        "ytick.color": SWD_PALETTE["axis_text"],
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 0.0,
        "xtick.major.width": 0.8,
        "legend.frameon": False,
    })


def style_swd_axes(
    ax: plt.Axes,
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    show_left: bool = True,
    show_bottom: bool = True,
    grid_axis: str | None = None,
) -> None:
    """
    Limpia un eje según las reglas de Gestalt y alineación de SWD:
    - Elimina spines superior y derecho (y opcionalmente izquierdo o inferior si hay etiquetas directas).
    - Alinea el título del eje Y arriba (`loc='top'`) y el del eje X a la izquierda (`loc='left'`).
    - Prohíbe rotaciones diagonales/verticales en ticks.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(show_left)
    ax.spines["bottom"].set_visible(show_bottom)
    if show_left:
        ax.spines["left"].set_color(SWD_PALETTE["spine"])
        ax.spines["left"].set_linewidth(0.85)
    if show_bottom:
        ax.spines["bottom"].set_color(SWD_PALETTE["spine"])
        ax.spines["bottom"].set_linewidth(0.85)

    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=SWD_PALETTE["grid"], linewidth=0.75, zorder=0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)

    if xlabel is not None:
        ax.set_xlabel(xlabel, loc="left", fontsize=10, color=SWD_PALETTE["axis_text"], labelpad=7)
    if ylabel is not None:
        ax.set_ylabel(ylabel, loc="top", fontsize=10, color=SWD_PALETTE["axis_text"], labelpad=6)

    ax.tick_params(axis="x", rotation=0, colors=SWD_PALETTE["axis_text"])
    ax.tick_params(axis="y", rotation=0, colors=SWD_PALETTE["axis_text"])


def add_swd_header_and_footer(
    fig: plt.Figure,
    *,
    action_title: str,
    subtitle: str,
    footnote: str,
    left_x: float = 0.045,
    title_y: float = 0.955,
    subtitle_y: float = 0.912,
    footnote_y: float = 0.016,
    title_size: float = 14.2,
    subtitle_size: float = 10.6,
) -> None:
    """
    Inserta jerarquía textual en patrón de lectura "Z" (100% alineado a la izquierda):
    - Action Title en negrita (#262626) con hallazgo o recomendación concreta.
    - Subtítulo descriptivo en gris medio (#52525B) indicando métrica, unidad y alcance.
    - Nota metodológica al pie en gris suave (#71717A) con fuente y tamaño muestral (N).
    """
    fig.text(
        left_x, title_y, action_title,
        ha="left", va="top", fontsize=title_size, fontweight="bold", color=SWD_PALETTE["title"]
    )
    fig.text(
        left_x, subtitle_y, subtitle,
        ha="left", va="top", fontsize=subtitle_size, fontweight="normal", color=SWD_PALETTE["subtitle"]
    )
    fig.text(
        left_x, footnote_y, footnote,
        ha="left", va="bottom", fontsize=8.8, fontweight="normal", color=SWD_PALETTE["footnote"]
    )


def fmt_int_es(val: float | int) -> str:
    """Formatea enteros con separador de miles '.' sin decimales superfluos (.00 -> entero)."""
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_dec_es(val: float, decimals: int = 1, suffix: str = "") -> str:
    """Formatea decimales con coma española y elimina '.0' innecesario si es entero exacto."""
    rounded = round(float(val), decimals)
    if decimals == 0 or abs(rounded - round(rounded)) < 1e-9:
        s = f"{int(round(rounded)):,}".replace(",", ".")
    else:
        s = f"{rounded:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{s}{suffix}"


def build_swd_plotly_white_layout(
    *,
    action_title: str,
    subtitle: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 520,
) -> dict:
    """Construye un layout Plotly ejecutivo alineado a la izquierda con principios SWD."""
    full_title = (
        f"<b>{action_title}</b>"
        f"<br><span style='font-size:12.5px; color:{SWD_PALETTE['subtitle']}; font-weight:normal;'>{subtitle}</span>"
    )
    return {
        "template": "plotly_white",
        "height": height,
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": {"family": "Segoe UI, Arial, sans-serif", "color": SWD_PALETTE["title"], "size": 12},
        "title": {"text": full_title, "x": 0.02, "xanchor": "left", "y": 0.95},
        "margin": {"l": 60, "r": 40, "t": 82, "b": 56},
        "showlegend": False,
        "xaxis": {
            "title": {"text": xaxis_title, "standoff": 10},
            "showgrid": False,
            "linecolor": SWD_PALETTE["spine"],
            "tickfont": {"color": SWD_PALETTE["axis_text"]},
            "zeroline": False,
        },
        "yaxis": {
            "title": {"text": yaxis_title, "standoff": 10},
            "showgrid": True,
            "gridcolor": SWD_PALETTE["grid"],
            "linecolor": SWD_PALETTE["spine"],
            "tickfont": {"color": SWD_PALETTE["axis_text"]},
            "zeroline": False,
        },
    }
