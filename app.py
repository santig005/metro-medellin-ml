"""
Dashboard ML — Metro de Medellín
Historia de datos: CONTEXTUALIZAR → EXPLORAR → DESCUBRIR → ACLARAR → ACTUAR
"""

import json
import datetime as _dt
from pathlib import Path

import holidays as holidays_lib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import io
import matplotlib.pyplot as plt
import matplotlib.cm as cm_mpl
import matplotlib.colors as mcolors_lib
import matplotlib.patches as mpatches
import folium
from streamlit_folium import st_folium
from PIL import Image as PILImage

# ---------------------------------------------------------------------------
# Configuración de página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Metro Medellín — Dashboard ML",
    page_icon="🚇",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp > header { background-color: #010004; }
[data-testid="stSidebar"] { background-color: #010004 !important; }
[data-testid="stSidebar"] * { color: #FAFAFA !important; }
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 { color: #7EBE31 !important; }
[data-testid="stSidebar"] hr { border-color: #7EBE31 !important; }
.stTabs [data-baseweb="tab-list"] {
    background-color: #010004;
    border-radius: 4px 4px 0 0;
    padding: 4px 8px 0 8px;
}
.stTabs [data-baseweb="tab"] { color: #FAFAFA !important; font-weight: 500; }
.stTabs [aria-selected="true"] {
    background-color: #7EBE31 !important;
    color: #010004 !important;
    border-radius: 4px 4px 0 0;
}
.stButton > button {
    background-color: #7EBE31; color: #010004;
    font-weight: bold; border: none; border-radius: 4px;
}
.stButton > button:hover { background-color: #5fa020; color: #FAFAFA; }
[data-testid="stMetric"] { border-top: 3px solid #7EBE31; padding-top: 8px; }
h1 { color: #010004 !important; }
h2 { color: #010004 !important; border-bottom: 2px solid #7EBE31; padding-bottom: 4px; }
h3 { color: #010004 !important; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Paleta y constantes
# ---------------------------------------------------------------------------
COLOR_REAL  = "#009EB0"
COLOR_PRED  = "#F5A623"
COLOR_ERROR = "#FF6B35"
COLOR_DARK  = "#1C2B3A"
COLOR_LIGHT = "#F0F4F8"

MODELOS_PRINCIPALES = ["Baseline", "XGBoost", "LightGBM", "RandomForest", "LGB_PerLinea"]

GEOJSON_TO_LINEA = {
    "A": "LÍNEA A", "B": "LÍNEA B", "H": "LÍNEA H",
    "J": "LÍNEA J", "K": "LÍNEA K", "L": "LÍNEA L",
    "M": "LÍNEA M", "P": "LÍNEA P", "T": "LÍNEA T-A",
    "1": "LÍNEA 1", "2": "LÍNEA 2", "O": "LÍNEA O",
}

COLOR_LINEA_ID = {
    "LÍNEA A":   "#4A5E9A",
    "LÍNEA B":   "#E58A3A",
    "LÍNEA H":   "#E94D9B",
    "LÍNEA J":   "#E8B84A",
    "LÍNEA K":   "#A8C84A",
    "LÍNEA L":   "#8B6842",
    "LÍNEA M":   "#7B4A8F",
    "LÍNEA P":   "#D84343",
    "LÍNEA T-A": "#4AA64A",
    "LÍNEA 1":   "#4F7777",
    "LÍNEA 2":   "#6FA7A7",
    "LÍNEA O":   "#DC9BA5",
}

# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------
@st.cache_data
def cargar_predictions() -> pd.DataFrame:
    df = pd.read_csv(
        "data/output/predictions.csv",
        parse_dates=["fecha"],
        encoding="utf-8",
    )
    df["linea"]  = df["linea"].str.strip()
    df["modelo"] = df["modelo"].str.strip()
    df["mes"]    = df["fecha"].dt.to_period("M").astype(str)
    df["fecha_date"] = df["fecha"].dt.date
    return df


@st.cache_data
def cargar_metrics(mtime: float = 0) -> dict:
    with open("data/output/metrics.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def cargar_featured() -> pd.DataFrame:
    df = pd.read_parquet("data/processed/featured.parquet")
    df["linea"] = df["linea"].str.strip()

    if "fecha" in df.columns and df["fecha"].dtype == object:
        df["fecha"] = pd.to_datetime(df["fecha"])

    if "año" not in df.columns and "fecha" in df.columns:
        df["año"] = df["fecha"].dt.year

    if "dia_semana" not in df.columns and "fecha" in df.columns:
        df["dia_semana"] = df["fecha"].dt.dayofweek

    if "tipo_dia" not in df.columns and "dia_semana" in df.columns:
        # es_festivo already in parquet — no need to re-compute holidays
        fest_flag = df["es_festivo"] == 1 if "es_festivo" in df.columns else pd.Series(False, index=df.index)
        df["tipo_dia"] = np.select(
            [df["dia_semana"] == 5, (df["dia_semana"] == 6) | fest_flag],
            ["Sábado", "Domingo/Festivo"],
            default="Laboral",
        )

    cols = [
        "fecha", "linea", "hora", "pasajeros", "tipo_linea",
        "dia_semana", "mes", "año", "es_festivo", "es_fin_de_semana",
        "flota_activa", "trips_por_hora", "tipo_dia",
    ]
    return df[[c for c in cols if c in df.columns]]


@st.cache_data
def cargar_gtfs_frequency():
    path = Path("data/processed/gtfs_frequency.csv")
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def cargar_predictions_holdout(mtime: float = 0) -> pd.DataFrame:
    path = Path("data/output/predictions_holdout.csv")
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["fecha"], encoding="utf-8")
    df["linea"]  = df["linea"].str.strip()
    df["modelo"] = df["modelo"].str.strip()
    return df


@st.cache_data
def calcular_festivos_df(df: pd.DataFrame, año_sel: int = 2025) -> pd.DataFrame:
    festivos_col = holidays_lib.Colombia(years=[año_sel])
    fechas_fest  = {str(k): v for k, v in festivos_col.items()}
    df_fest = df[df["fecha_date"].astype(str).isin(fechas_fest.keys())].copy()
    df_fest["festivo_nombre"] = df_fest["fecha_date"].astype(str).map(fechas_fest)
    resumen = (
        df_fest.groupby(["fecha_date", "festivo_nombre", "modelo"])
        .agg(mae=("error_absoluto", "mean"), total_real=("real", "sum"))
        .reset_index()
    )
    resumen["fecha_date"] = pd.to_datetime(resumen["fecha_date"])
    return resumen.sort_values("fecha_date")


@st.cache_data
def tabla_festivos_comparativa(
    df_fest: pd.DataFrame, modelo_b: str = "Baseline", modelo_a: str = "LGB_PerLinea",
) -> pd.DataFrame:
    col_b, col_a = f"MAE {modelo_b}", f"MAE {modelo_a}"
    base = df_fest[df_fest["modelo"] == modelo_b][["fecha_date","festivo_nombre","mae"]].rename(columns={"mae": col_b})
    alt  = df_fest[df_fest["modelo"] == modelo_a][["fecha_date","festivo_nombre","mae"]].rename(columns={"mae": col_a})
    tabla = base.merge(alt, on=["fecha_date","festivo_nombre"], how="inner")
    tabla["Mejora %"] = ((tabla[col_b] - tabla[col_a]) / tabla[col_b] * 100).round(1)
    tabla[col_b] = tabla[col_b].round(0).astype(int)
    tabla[col_a] = tabla[col_a].round(0).astype(int)
    tabla["Fecha"] = tabla["fecha_date"].dt.strftime("%d/%m/%Y")
    return tabla[["Fecha","festivo_nombre",col_b,col_a,"Mejora %"]].rename(columns={"festivo_nombre":"Festivo"})


# ---------------------------------------------------------------------------
# Mapa — funciones de soporte (sin modificar)
# ---------------------------------------------------------------------------
@st.cache_data
def cargar_geojson():
    path = Path("data/raw/Lineas_Sistema_Metro.geojson")
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def calcular_tabla_demanda(df: pd.DataFrame):
    sub = df[df["modelo"] == "Baseline"].copy()
    sub["fecha_dt"]  = pd.to_datetime(sub["fecha"])
    sub["dia_semana"] = sub["fecha_dt"].dt.dayofweek
    festivos_col = holidays_lib.Colombia(years=list(range(2022, 2026)))
    fechas_fest  = {str(k) for k in festivos_col.keys()}
    sub["es_festivo_flag"] = sub["fecha_dt"].dt.date.astype(str).isin(fechas_fest).astype(int)
    conditions = [sub["dia_semana"] == 5, (sub["dia_semana"] == 6) | (sub["es_festivo_flag"] == 1)]
    sub["tipo_dia_calc"] = np.select(conditions, ["Sábado","Domingo/Festivo"], default="Laboral")
    tabla = (
        sub.groupby(["linea","tipo_dia_calc","hora","es_festivo_flag"])["real"]
        .mean().reset_index(name="demanda_media")
    )
    max_por_linea = sub.groupby("linea")["real"].quantile(0.95).reset_index(name="max_historico")
    return tabla, max_por_linea


def _demanda_to_hex(norm_val: float) -> str:
    rgba = cm_mpl.RdYlGn_r(float(max(0.0, min(1.0, norm_val))))
    return mcolors_lib.to_hex(rgba)


def _calcular_demandas_hora(tabla, max_por_linea, tipo_dia, hora, solo_festivos, lineas_sel, modo):
    mask = (tabla["tipo_dia_calc"] == tipo_dia) & (tabla["hora"] == hora)
    if solo_festivos:
        mask &= (tabla["es_festivo_flag"] == 1)
    sub_agg = tabla[mask].groupby("linea")["demanda_media"].mean()
    sub_agg = sub_agg[sub_agg.index.isin(lineas_sel)]
    if sub_agg.empty:
        return {}
    vals  = sub_agg.values
    min_v, max_v = float(vals.min()), float(vals.max())
    max_hist = max_por_linea.set_index("linea")["max_historico"].to_dict()
    result = {}
    for linea, val in sub_agg.items():
        if modo == "Totales":
            norm = (val - min_v) / (max_v - min_v) if max_v > min_v else 0.5
        else:
            hist_max = float(max_hist.get(linea, max(float(val), 1.0)))
            norm = min(float(val) / hist_max if hist_max > 0 else 0.0, 1.0)
        result[linea] = (float(norm), float(val))
    return result


def _crear_mapa_folium(geojson_data, demandas, lineas_sel,
                       paleta="🟢🔴 Verde-Rojo (intensidad)", fondo="Claro"):
    tile = "CartoDB dark_matter" if fondo == "Oscuro" else "CartoDB positron"
    m = folium.Map(
        location=[6.2476, -75.5658], zoom_start=12,
        tiles=tile, scrollWheelZoom=False,
        zoom_control=True,
    )

    for feat in geojson_data["features"]:
        linea_g = feat["properties"].get("linea", "")
        linea_p = GEOJSON_TO_LINEA.get(linea_g)
        if not linea_p or linea_p not in lineas_sel:
            continue
        coords  = feat["geometry"]["coordinates"]
        latlons = [[c[1], c[0]] for c in coords]
        norm_v, raw_v = demandas.get(linea_p, (0.0, 0.0))
        id_color = COLOR_LINEA_ID.get(linea_p, "#888888")
        color    = _demanda_to_hex(norm_v) if paleta.startswith("🟢") else id_color
        width    = 3.5 + norm_v * 9.0

        # Capa 1: halo exterior difuso
        glow_color = "#FFFFFF" if fondo == "Oscuro" else id_color
        folium.PolyLine(
            latlons, color=glow_color, weight=width + 5,
            opacity=0.12 if fondo == "Oscuro" else 0.18,
            smooth_factor=2,
        ).add_to(m)

        # Capa 2: sombra de borde
        folium.PolyLine(
            latlons, color="#000000" if fondo == "Oscuro" else id_color,
            weight=width + 2, opacity=0.25, smooth_factor=2,
        ).add_to(m)

        # Capa 3: línea principal con tooltip estilizado
        tooltip_html = (
            f"<div style='font-family:sans-serif;font-size:13px;"
            f"background:rgba(1,0,4,0.85);color:#FAFAFA;"
            f"padding:6px 10px;border-radius:6px;"
            f"border-left:3px solid {id_color};'>"
            f"<b>{linea_p}</b><br>"
            f"<span style='color:#7EBE31;'>~{raw_v:,.0f}</span> pax/hora"
            f"</div>"
        )
        folium.PolyLine(
            latlons, color=color, weight=width,
            opacity=0.95, smooth_factor=2,
            tooltip=folium.Tooltip(tooltip_html, sticky=True),
        ).add_to(m)

    # Leyenda HTML superpuesta en el mapa
    bg_legend = "rgba(1,0,4,0.88)" if fondo == "Oscuro" else "rgba(255,255,255,0.92)"
    txt_color = "#FAFAFA" if fondo == "Oscuro" else "#010004"
    items_html = ""
    for l in sorted(lineas_sel):
        lc = COLOR_LINEA_ID.get(l, "#888888")
        items_html += (
            f"<div style='display:flex;align-items:center;gap:6px;margin:3px 0;'>"
            f"<div style='width:18px;height:5px;background:{lc};border-radius:3px;flex-shrink:0;'></div>"
            f"<span style='font-size:11px;'>{l}</span></div>"
        )
    legend_html = (
        f"<div style='position:fixed;bottom:28px;left:28px;z-index:9999;"
        f"background:{bg_legend};color:{txt_color};"
        f"padding:10px 14px;border-radius:8px;"
        f"border-left:3px solid #7EBE31;"
        f"box-shadow:0 2px 8px rgba(0,0,0,0.35);'>"
        f"<div style='font-weight:700;font-size:12px;color:#7EBE31;margin-bottom:5px;'>Líneas activas</div>"
        f"{items_html}</div>"
    )
    m.get_root().html.add_child(folium.Element(legend_html))

    return m


DIAS_SEMANA = ["Lunes","Martes","Miércoles","Jueves","Viernes","Sábado","Domingo"]
DIA_TO_TIPO = {
    "Lunes":"Laboral","Martes":"Laboral","Miércoles":"Laboral",
    "Jueves":"Laboral","Viernes":"Laboral",
    "Sábado":"Sábado","Domingo":"Domingo/Festivo",
}


def _bbox_geojson(geojson_data, lineas_sel, mg=0.025):
    all_lons, all_lats = [], []
    for feat in geojson_data["features"]:
        if GEOJSON_TO_LINEA.get(feat["properties"].get("linea","")) in lineas_sel:
            for c in feat["geometry"]["coordinates"]:
                all_lons.append(c[0]); all_lats.append(c[1])
    if not all_lons:
        return None
    return (min(all_lons)-mg, max(all_lons)+mg, min(all_lats)-mg, max(all_lats)+mg)


def _render_frame(ax, fig, geojson_data, demandas, lineas_sel, paleta, norm_cmap, titulo):
    ax.set_title(titulo, fontsize=11, fontweight="bold", pad=10)
    for feat in geojson_data["features"]:
        linea_g = feat["properties"].get("linea","")
        linea_p = GEOJSON_TO_LINEA.get(linea_g)
        if not linea_p or linea_p not in lineas_sel:
            continue
        coords = feat["geometry"]["coordinates"]
        xs = [c[0] for c in coords]; ys = [c[1] for c in coords]
        norm_v, _ = demandas.get(linea_p, (0.0, 0.0))
        id_color  = COLOR_LINEA_ID.get(linea_p, "#888888")
        color = _demanda_to_hex(norm_v) if paleta.startswith("🟢") else id_color
        lw = 2.0 + norm_v * 6.0
        ax.plot(xs, ys, color=id_color, linewidth=lw+3, alpha=0.25, solid_capstyle="round")
        ax.plot(xs, ys, color=color,    linewidth=lw,   alpha=0.95, solid_capstyle="round")

    # Barra de color solo para paleta Verde-Rojo
    if paleta.startswith("🟢"):
        sm = cm_mpl.ScalarMappable(cmap=cm_mpl.RdYlGn_r, norm=norm_cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", pad=0.03, fraction=0.03)
        cbar.set_label("Demanda relativa", fontsize=7)
        cbar.set_ticks([0, 0.5, 1]); cbar.set_ticklabels(["Baja","Media","Alta"])

    visible = [l for l in lineas_sel if l in demandas][:8]
    if visible:
        patches = [mpatches.Patch(color=COLOR_LINEA_ID.get(l,"#888"), label=l.replace("LÍNEA ","L."))
                   for l in visible]
        ax.legend(handles=patches, loc="lower right", fontsize=6, ncol=2,
                  framealpha=0.85, title="ID línea", title_fontsize=7)


def _generar_gif_animacion(
    geojson_data, tabla, max_por_linea, tipo_dia, solo_festivos, lineas_sel, modo,
    paleta="🟢🔴 Verde-Rojo (intensidad)",
):
    bbox = _bbox_geojson(geojson_data, lineas_sel)
    if bbox is None:
        return None
    lon_min, lon_max, lat_min, lat_max = bbox
    norm_cmap = mcolors_lib.Normalize(vmin=0, vmax=1)
    frames = []
    for hora in range(4, 24):
        demandas = _calcular_demandas_hora(tabla, max_por_linea, tipo_dia, hora, solo_festivos, lineas_sel, modo)
        fig, ax  = plt.subplots(figsize=(4.5, 3.5), facecolor="#F8F9FA")
        ax.set_facecolor("#EDF2F7")
        ax.set_xlim(lon_min, lon_max); ax.set_ylim(lat_min, lat_max)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        _render_frame(ax, fig, geojson_data, demandas, lineas_sel, paleta, norm_cmap,
                      f"Demanda por línea  ·  {hora}:00 h  ·  {tipo_dia}")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=85, bbox_inches="tight")
        buf.seek(0)
        frames.append(PILImage.open(buf).copy())
        plt.close(fig); buf.close()
    if not frames:
        return None
    gif_buf = io.BytesIO()
    frames[0].save(gif_buf, format="GIF", save_all=True, append_images=frames[1:],
                   optimize=False, duration=600, loop=0)
    gif_buf.seek(0)
    return gif_buf.read()


def _generar_gif_semana(
    geojson_data, tabla, max_por_linea, solo_festivos, lineas_sel, modo,
    paleta="🟢🔴 Verde-Rojo (intensidad)",
):
    """140 frames: 7 días × 20 horas (4–23) a 3 fps → ~47 s de reproducción."""
    bbox = _bbox_geojson(geojson_data, lineas_sel)
    if bbox is None:
        return None
    lon_min, lon_max, lat_min, lat_max = bbox
    norm_cmap = mcolors_lib.Normalize(vmin=0, vmax=1)
    frames = []
    for dia in DIAS_SEMANA:
        tipo_dia = DIA_TO_TIPO[dia]
        for hora in range(4, 24):
            demandas = _calcular_demandas_hora(tabla, max_por_linea, tipo_dia, hora, solo_festivos, lineas_sel, modo)
            fig, ax  = plt.subplots(figsize=(4.5, 3.5), facecolor="#F8F9FA")
            ax.set_facecolor("#EDF2F7")
            ax.set_xlim(lon_min, lon_max); ax.set_ylim(lat_min, lat_max)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            _render_frame(ax, fig, geojson_data, demandas, lineas_sel, paleta, norm_cmap,
                          f"Demanda por línea  ·  {dia}  ·  {hora}:00 h")
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=85, bbox_inches="tight")
            buf.seek(0)
            frames.append(PILImage.open(buf).copy())
            plt.close(fig); buf.close()
    if not frames:
        return None
    gif_buf = io.BytesIO()
    frames[0].save(gif_buf, format="GIF", save_all=True, append_images=frames[1:],
                   optimize=False, duration=333, loop=0)
    gif_buf.seek(0)
    return gif_buf.read()


# ---------------------------------------------------------------------------
# Helpers de UI
# ---------------------------------------------------------------------------
def _card(title: str, lines: list) -> str:
    content = "".join(
        f"<p style='margin:4px 0;font-size:0.87rem;color:#444;'>{l}</p>" for l in lines
    )
    return (
        f"<div style='background:#F0F4F8;border-top:3px solid #7EBE31;"
        f"border-radius:6px;padding:16px;'>"
        f"<h4 style='color:#010004;margin:0 0 8px 0;font-size:1rem;'>{title}</h4>"
        f"{content}</div>"
    )


def _insight(texto: str, color: str = "green") -> None:
    border = "#7EBE31" if color == "green" else "#D84343"
    bg     = "#F0F8E8" if color == "green" else "#FFF4F4"
    st.markdown(
        f"<div style='background:{bg};border-left:4px solid {border};"
        f"padding:16px;border-radius:6px;margin-top:16px;'>{texto}</div>",
        unsafe_allow_html=True,
    )


def _dark_box(texto: str) -> None:
    st.markdown(
        f"<div style='background:#010004;color:#FAFAFA;padding:20px 24px;"
        f"border-radius:8px;margin-top:16px;border-left:4px solid #7EBE31;"
        f"font-size:1rem;line-height:1.7;'>{texto}</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# TAB 1 — El dataset
# ---------------------------------------------------------------------------
def tab1_dataset(df_feat: pd.DataFrame) -> None:
    st.markdown("### ¿Qué datos tenemos?")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(_card("Fuente principal", [
            "Afluencia horaria por línea · 2022–2025",
            "16,102 días-línea · 20 horas/día",
            "12 líneas del sistema SITVA",
        ]), unsafe_allow_html=True)
    with c2:
        st.markdown(_card("Dataset cruzado", [
            "GTFS Metro Medellín",
            "68,858 viajes programados",
            "Frecuencias por línea / hora / tipo de día",
        ]), unsafe_allow_html=True)
    with c3:
        st.markdown(_card("Período de análisis", [
            "Entrenamiento: 2022–2024",
            "Test (producción): 2025",
            "322,040 registros procesados",
        ]), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Estructura del dataset procesado (muestra)")
    cols_muestra = [c for c in ["fecha","linea","hora","pasajeros","tipo_linea","flota_activa","trips_por_hora"]
                    if c in df_feat.columns]
    st.dataframe(df_feat[cols_muestra].head(5), use_container_width=True, hide_index=True)
    st.caption("Cada fila = 1 hora × 1 línea. Pasajeros = ingresos por torniquete.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Distribución del dataset")
    col_d, col_b = st.columns(2)

    with col_d:
        if "año" in df_feat.columns:
            by_year = df_feat.groupby("año").size().reset_index(name="Registros")
            by_year["Año"] = by_year["año"].astype(str)
            fig_d = px.pie(
                by_year, values="Registros", names="Año", hole=0.55,
                title="% de registros por año",
                color_discrete_sequence=["#4A5E9A","#7EBE31","#E8B84A","#D84343"],
                height=300,
            )
            fig_d.update_traces(
                textinfo="label+percent", textfont_size=12,
                hovertemplate="<b>%{label}</b><br>%{value:,} registros (%{percent:.1%})<extra></extra>",
            )
            fig_d.update_layout(showlegend=False, margin=dict(t=50,b=10,l=10,r=10))
            st.plotly_chart(fig_d, use_container_width=True)

    with col_b:
        by_linea = (
            df_feat.groupby("linea").size().reset_index(name="Registros")
            .sort_values("Registros")
        )
        colors_b = [COLOR_LINEA_ID.get(l, "#888888") for l in by_linea["linea"]]
        fig_b = go.Figure(go.Bar(
            x=by_linea["Registros"], y=by_linea["linea"],
            orientation="h", marker_color=colors_b,
            text=by_linea["Registros"].apply(lambda v: f"{v:,}"),
            textposition="outside",
        ))
        fig_b.update_layout(
            title="Registros por línea",
            xaxis_title="", yaxis_title="",
            template="plotly_white", height=300,
            showlegend=False, margin=dict(t=50,b=10,l=10,r=80),
        )
        st.plotly_chart(fig_b, use_container_width=True)

    # [INICIATIVA PROPIA] Heatmap de cobertura linea × año
    # Revela qué líneas tienen huecos en 2022 por suspensiones — explicación clave del dataset.
    if "año" in df_feat.columns:
        st.markdown("### Cobertura por línea y año")
        st.caption("Verde más intenso = más registros. Las líneas de cable muestran huecos en 2022 por suspensiones de servicio.")
        cov = df_feat.groupby(["linea","año"]).size().reset_index(name="count")
        cov_pivot = cov.pivot(index="linea", columns="año", values="count").fillna(0)
        cov_pivot = cov_pivot.loc[cov_pivot.sum(axis=1).sort_values(ascending=False).index]
        cov_pivot.columns = [str(c) for c in cov_pivot.columns]
        fig_cov = px.imshow(
            cov_pivot,
            color_continuous_scale=["#F0F4F8","#7EBE31"],
            labels={"x":"Año","y":"Línea","color":"Registros"},
            aspect="auto", height=380, text_auto=True,
        )
        fig_cov.update_layout(
            template="plotly_white", coloraxis_showscale=False,
            margin=dict(t=10,b=40,l=10,r=10),
        )
        fig_cov.update_traces(textfont_size=11)
        st.plotly_chart(fig_cov, use_container_width=True)

    _dark_box(
        "Con estos datos entrenamos <strong style='color:#7EBE31;'>6 modelos</strong> "
        "para predecir la demanda horaria.<br>"
        "El mejor: <strong style='color:#7EBE31;'>LGB_PerLinea</strong> · "
        "MAE 771 pasajeros/hora · supera al promedio histórico."
    )


# ---------------------------------------------------------------------------
# TAB 2 — ¿Cómo viaja Medellín?
# ---------------------------------------------------------------------------
def tab2_patrones(df_feat: pd.DataFrame, año_global: int, solo_laborales: bool) -> None:
    df = df_feat.copy()
    if solo_laborales and "tipo_dia" in df.columns:
        df = df[df["tipo_dia"] == "Laboral"]

    años_disp   = sorted(df["año"].unique(), reverse=True) if "año" in df.columns else [2024]
    default_idx = años_disp.index(año_global) if año_global in años_disp else 0
    año_kpi     = st.selectbox("Año para KPIs", años_disp, index=default_idx, key="t2_año_kpi")

    df_kpi = df[df["año"] == año_kpi] if "año" in df.columns else df

    total_pax   = df_kpi["pasajeros"].sum()
    n_dias      = df_kpi["fecha"].dt.date.nunique() if "fecha" in df_kpi.columns else 1
    prom_diario = total_pax / max(n_dias, 1)
    horas_mean  = df_kpi.groupby("hora")["pasajeros"].mean() if not df_kpi.empty else pd.Series(dtype=float)
    hora_pico_val = int(horas_mean.idxmax()) if not horas_mean.empty else 0
    horas_riesgo  = int((horas_mean > horas_mean.quantile(0.75)).sum()) if not horas_mean.empty else 0
    pico_h = list(range(7,10)) + list(range(17,21))
    pax_pico  = df_kpi[df_kpi["hora"].isin(pico_h)]["pasajeros"].sum() if not df_kpi.empty else 0
    pct_pico  = pax_pico / total_pax * 100 if total_pax > 0 else 0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total pasajeros", f"{total_pax/1e6:.1f}M")
    m2.metric("Promedio diario", f"{prom_diario:,.0f}")
    m3.metric("Hora pico", f"{hora_pico_val}:00 h")
    m4.metric("Horas en riesgo/día", f"{horas_riesgo}")
    m5.metric("% en hora pico", f"{pct_pico:.0f}%")

    st.divider()
    st.markdown("#### ¿A qué hora viaja la gente? — Composición de la demanda por hora")

    cf1, cf2 = st.columns([3, 2])
    with cf1:
        años_chart = sorted(df["año"].unique()) if "año" in df.columns else [año_kpi]
        años_sel   = st.multiselect("Año(s)", años_chart, default=[año_kpi], key="t2_años_chart")
    with cf2:
        if solo_laborales:
            tipo_dia_sel = "Laboral"
            st.caption("Filtro: solo días laborales (sidebar).")
        else:
            tipo_dia_sel = st.radio(
                "Tipo de día", ["Laboral","Sábado","Domingo/Festivo"],
                horizontal=True, key="t2_tipo_dia",
            )

    df_chart = df.copy()
    if años_sel and "año" in df_chart.columns:
        df_chart = df_chart[df_chart["año"].isin(años_sel)]
    if "tipo_dia" in df_chart.columns:
        df_chart = df_chart[df_chart["tipo_dia"] == tipo_dia_sel]

    if df_chart.empty:
        st.info("Sin datos para los filtros seleccionados.")
    else:
        perfil = df_chart.groupby(["hora","linea"])["pasajeros"].mean().reset_index()
        orden  = (
            perfil.groupby("linea")["pasajeros"].mean()
            .sort_values(ascending=False).index.tolist()
        )
        fig_s = go.Figure()
        for linea in orden:
            sub = perfil[perfil["linea"] == linea].sort_values("hora")
            fig_s.add_trace(go.Bar(
                x=sub["hora"], y=sub["pasajeros"], name=linea,
                marker_color=COLOR_LINEA_ID.get(linea, "#888888"),
                hovertemplate=f"<b>{linea}</b><br>%{{x}}:00 h → %{{y:,.0f}} pax<extra></extra>",
            ))
        fig_s.update_layout(
            barmode="stack",
            xaxis_title="Hora del día", yaxis_title="Pasajeros promedio",
            template="plotly_white", height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=10,b=40),
            xaxis=dict(tickmode="linear", dtick=1),
        )
        st.plotly_chart(fig_s, use_container_width=True)

    p_left, p_right = st.columns(2)

    with p_left:
        st.markdown("#### Top 5 horas con mayor demanda")
        df_top = df[df["año"] == año_kpi] if "año" in df.columns else df
        if "tipo_dia" in df_top.columns:
            df_top = df_top[df_top["tipo_dia"] == "Laboral"]
        if not df_top.empty:
            top5 = (
                df_top.groupby("hora")["pasajeros"].mean()
                .sort_values(ascending=False).head(5).reset_index()
            )
            top5["Hora"] = top5["hora"].apply(lambda h: f"{h}:00 h")
            top5["Pasajeros promedio"] = top5["pasajeros"].round(0).astype(int)
            st.dataframe(top5[["Hora","Pasajeros promedio"]], use_container_width=True, hide_index=True)

    with p_right:
        st.markdown("#### El fin de semana cambia todo el patrón")
        df_comp = df[df["año"] == año_kpi] if "año" in df.columns else df
        if "tipo_dia" in df_comp.columns and not df_comp.empty and not solo_laborales:
            lab = df_comp[df_comp["tipo_dia"] == "Laboral"].groupby("hora")["pasajeros"].mean()
            fds = df_comp[df_comp["tipo_dia"].isin(["Sábado","Domingo/Festivo"])].groupby("hora")["pasajeros"].mean()
            fig_c = go.Figure()
            if not lab.empty:
                fig_c.add_trace(go.Scatter(x=lab.index, y=lab.values, name="Laboral",
                                           line=dict(color="#4AA64A", width=2.5), mode="lines"))
            if not fds.empty:
                fig_c.add_trace(go.Scatter(x=fds.index, y=fds.values, name="Fin de semana",
                                           line=dict(color="#E8B84A", width=2.5), mode="lines"))
            fig_c.update_layout(
                xaxis_title="Hora", yaxis_title="Pasajeros promedio",
                template="plotly_white", height=280,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(t=10,b=40), xaxis=dict(tickmode="linear", dtick=2),
            )
            st.plotly_chart(fig_c, use_container_width=True)
        else:
            st.info("Activa datos de fin de semana para ver la comparativa.")

    if not df_kpi.empty and "tipo_dia" in df_kpi.columns and not solo_laborales:
        lab_m = df_kpi[df_kpi["tipo_dia"] == "Laboral"]["pasajeros"].mean()
        fds_m = df_kpi[df_kpi["tipo_dia"].isin(["Sábado","Domingo/Festivo"])]["pasajeros"].mean()
        ratio = lab_m / fds_m if fds_m and fds_m > 0 else 0
        _insight(
            f"<b>Señal encontrada:</b> doble pico pronunciado en la franja AM (7–9h) y PM (17–20h).<br>"
            f"Los días laborales presentan hasta <b>{ratio:.1f}× mayor demanda</b> que los fines de semana.",
        )


# ---------------------------------------------------------------------------
# TAB 3 — El cuello de botella
# ---------------------------------------------------------------------------
def tab3_cuello_botella(df_feat: pd.DataFrame, año_global: int, solo_laborales: bool) -> None:
    df = df_feat.copy()
    if solo_laborales and "tipo_dia" in df.columns:
        df = df[df["tipo_dia"] == "Laboral"]

    st.markdown("##### Hipótesis: la demanda no está distribuida — está concentrada")

    agg_g = df.groupby("linea")["pasajeros"].sum()
    tot_g = agg_g.sum()
    pct_la_g = (agg_g.get("LÍNEA A", 0) / tot_g * 100) if tot_g > 0 else 0

    col_izq, col_der = st.columns([38, 62])

    with col_izq:
        td_d = st.radio("Tipo de día", ["Laboral","Sábado","Domingo/Festivo","Todos"], key="t3_donut_td")
        df_d = df.copy()
        if "tipo_dia" in df_d.columns and td_d != "Todos":
            df_d = df_d[df_d["tipo_dia"] == td_d]

        agg_d = (
            df_d.groupby("linea")["pasajeros"].sum()
            .reset_index(name="total").sort_values("total", ascending=False)
        )
        otras_t = agg_d.iloc[4:]["total"].sum()
        agg_f   = agg_d.head(4).copy()
        if otras_t > 0:
            agg_f = pd.concat([agg_f, pd.DataFrame({"linea":["Otras"],"total":[otras_t]})],
                               ignore_index=True)

        tot_d     = agg_d["total"].sum()
        pct_la_d  = agg_d[agg_d["linea"]=="LÍNEA A"]["total"].sum() / tot_d * 100 if tot_d > 0 else 0
        cmap_d    = {l: COLOR_LINEA_ID.get(l,"#AAAAAA") for l in agg_f["linea"]}
        cmap_d["Otras"] = "#CCCCCC"

        fig_dn = px.pie(
            agg_f, names="linea", values="total", hole=0.55,
            color="linea", color_discrete_map=cmap_d,
            title="¿Quién mueve a Medellín?", height=380,
        )
        fig_dn.update_traces(
            textinfo="label+percent", textfont_size=11,
            hovertemplate="<b>%{label}</b><br>%{value:,.0f} pax · %{percent:.1%}<extra></extra>",
        )
        fig_dn.add_annotation(
            text=f"<b>{pct_la_d:.0f}%</b><br>LÍNEA A",
            x=0.5, y=0.5, font=dict(size=16, color="#010004"), showarrow=False,
        )
        fig_dn.update_layout(showlegend=False, margin=dict(t=50,b=10,l=10,r=10))
        st.plotly_chart(fig_dn, use_container_width=True)

    with col_der:
        hora_sel = st.slider("Hora de análisis", 4, 23, 7, key="t3_hora_slider")
        df_h     = df[df["hora"] == hora_sel] if "hora" in df.columns else df

        if df_h.empty:
            st.info(f"Sin datos para las {hora_sel}:00.")
        else:
            p95_l = (
                df_h.groupby("linea")["pasajeros"].quantile(0.95)
                .reset_index(name="p95").sort_values("p95", ascending=True)
            )
            s_mean = p95_l["p95"].mean()
            s_std  = p95_l["p95"].std()

            def _col(v):
                if v > s_mean + 1.5 * s_std: return "#D84343"
                if v > s_mean:               return "#E8B84A"
                return "#4AA64A"

            fig_h = go.Figure(go.Bar(
                x=p95_l["p95"], y=p95_l["linea"], orientation="h",
                marker_color=[_col(v) for v in p95_l["p95"]],
                text=p95_l["p95"].apply(lambda v: f"{v:,.0f}"),
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>P95: %{x:,.0f} pax<extra></extra>",
            ))
            fig_h.add_vline(
                x=s_mean, line_dash="dot", line_color="#010004", line_width=1.5,
                annotation_text=f"Media: {s_mean:,.0f}",
                annotation_position="top", annotation_font_size=11, annotation_font_color="#010004",
            )
            fig_h.update_layout(
                title=f"Carga relativa por línea — {hora_sel}:00 h",
                xaxis_title="P95 de pasajeros/hora", yaxis_title="",
                template="plotly_white", height=380,
                showlegend=False, margin=dict(t=50,r=90,b=40),
            )
            st.plotly_chart(fig_h, use_container_width=True)

    st.divider()
    st.markdown("#### Línea A: ¿cuándo está al límite?")

    cf1, cf2 = st.columns(2)
    with cf1:
        años_d3 = sorted(df_feat["año"].unique()) if "año" in df_feat.columns else [2024]
        def3    = [a for a in [año_global] if a in años_d3] or años_d3[-1:]
        años_s3 = st.multiselect("Año(s)", años_d3, default=def3, key="t3_años_la")
    with cf2:
        if solo_laborales:
            td_la = "Laboral"
            st.caption("Solo días laborales (sidebar).")
        else:
            td_la = st.radio("Tipo de día", ["Laboral","Sábado","Domingo/Festivo","Todos"],
                             horizontal=True, key="t3_td_la")

    df_la = df_feat[df_feat["linea"] == "LÍNEA A"].copy()
    if años_s3 and "año" in df_la.columns:
        df_la = df_la[df_la["año"].isin(años_s3)]
    if "tipo_dia" in df_la.columns and td_la != "Todos":
        df_la = df_la[df_la["tipo_dia"] == td_la]

    if df_la.empty:
        st.info("Sin datos de Línea A para los filtros seleccionados.")
    else:
        p95_la = df_la["pasajeros"].quantile(0.95)
        umbral = st.slider(
            "Límite operativo (pax/hora)",
            min_value=int(df_la["pasajeros"].quantile(0.25)),
            max_value=int(df_la["pasajeros"].max() * 1.05),
            value=int(p95_la), step=5000, key="t3_umbral_la",
        )
        perf_la  = df_la.groupby("hora")["pasajeros"].mean().reset_index(name="pax_mean")
        cols_la  = ["#D84343" if v >= umbral else "#4AA64A" for v in perf_la["pax_mean"]]
        horas_s  = int((perf_la["pax_mean"] >= umbral).sum())

        fig_la = go.Figure()
        fig_la.add_trace(go.Bar(
            x=perf_la["hora"], y=perf_la["pax_mean"], marker_color=cols_la,
            hovertemplate="%{x}:00 h → %{y:,.0f} pax<extra></extra>",
        ))
        fig_la.add_hline(
            y=umbral, line_dash="dot", line_color="#010004", line_width=2,
            annotation_text=f"Límite operativo: {umbral:,} pax/h",
            annotation_position="top left", annotation_font_size=12,
            annotation_font_color="#010004", annotation_bgcolor="rgba(255,255,255,0.85)",
        )
        fig_la.update_layout(
            title="Línea A: demanda promedio por hora vs límite operativo",
            xaxis_title="Hora del día", yaxis_title="Pasajeros promedio",
            template="plotly_white", height=380, showlegend=False,
            xaxis=dict(tickmode="linear", dtick=1), margin=dict(t=60,b=40),
        )
        st.plotly_chart(fig_la, use_container_width=True)

        _insight(
            f"<b>Confirmado:</b> Línea A concentra el <b>{pct_la_g:.0f}%</b> de la demanda total.<br>"
            f"En hora pico, supera el límite operativo en <b>{horas_s} horas del día</b>.<br>"
            "<b>El sistema tiene un único punto de fallo crítico.</b>",
            color="red",
        )

    # ── Gráfico % del P95 — todas las líneas comparables ─────────────────
    st.divider()
    st.markdown("#### Todas las líneas — carga relativa (% del percentil 95 propio)")
    st.caption(
        "Normaliza el tamaño de cada línea: 100 % = P95 histórico de esa línea. "
        "Permite comparar cuándo cada línea está 'al límite' respecto a sí misma, "
        "independientemente de si mueve 1 M o 100 M de pasajeros. "
        f"Filtros activos: años {años_s3} · {td_la}."
    )

    df_pct = df_feat.copy()
    if solo_laborales and "tipo_dia" in df_pct.columns:
        df_pct = df_pct[df_pct["tipo_dia"] == "Laboral"]
    if años_s3 and "año" in df_pct.columns:
        df_pct = df_pct[df_pct["año"].isin(años_s3)]
    if "tipo_dia" in df_pct.columns and td_la != "Todos":
        df_pct = df_pct[df_pct["tipo_dia"] == td_la]

    if not df_pct.empty:
        lineas_disp_pct = sorted(df_pct["linea"].unique())
        lineas_pct_sel  = st.multiselect(
            "Líneas a mostrar", lineas_disp_pct,
            default=lineas_disp_pct, key="t3_pct_lineas",
        )
        if not lineas_pct_sel:
            st.info("Selecciona al menos una línea.")
        else:
            df_pct = df_pct[df_pct["linea"].isin(lineas_pct_sel)]

        p95_dict = df_pct.groupby("linea")["pasajeros"].quantile(0.95).to_dict()
        perfil_pct = df_pct.groupby(["linea","hora"])["pasajeros"].mean().reset_index()
        perfil_pct["pct_p95"] = perfil_pct.apply(
            lambda r: (r["pasajeros"] / p95_dict[r["linea"]] * 100)
            if p95_dict.get(r["linea"], 0) > 0 else 0.0,
            axis=1,
        )
        orden_pct = (
            perfil_pct.groupby("linea")["pct_p95"].max()
            .sort_values(ascending=False).index.tolist()
        )

        fig_pct = go.Figure()
        for linea in orden_pct:
            sub     = perfil_pct[perfil_pct["linea"] == linea].sort_values("hora")
            p95_val = int(p95_dict.get(linea, 0))
            fig_pct.add_trace(go.Scatter(
                x=sub["hora"], y=sub["pct_p95"], name=linea,
                mode="lines",
                line=dict(color=COLOR_LINEA_ID.get(linea, "#888"), width=2.5),
                hovertemplate=(
                    f"<b>{linea}</b><br>"
                    "%{x}:00 h → <b>%{y:.0f}%</b> del P95<br>"
                    f"P95 de referencia = {p95_val:,} pax<extra></extra>"
                ),
            ))

        fig_pct.add_hline(
            y=100, line_dash="dot", line_color="#D84343", line_width=2,
            annotation_text="100 % = P95 de cada línea",
            annotation_position="top right",
            annotation_font_color="#D84343", annotation_font_size=12,
        )

        ymax = max(110, float(perfil_pct["pct_p95"].max()) * 1.06)
        fig_pct.update_layout(
            title="¿Cuándo está cada línea al límite? — % del P95 histórico por hora",
            xaxis_title="Hora del día", yaxis_title="% del P95",
            template="plotly_white", height=460,
            legend=dict(
                orientation="v", yanchor="top", y=1,
                xanchor="left", x=1.01, font=dict(size=11),
            ),
            xaxis=dict(tickmode="linear", dtick=1),
            yaxis=dict(range=[0, ymax]),
            margin=dict(t=60, b=40, r=160),
            hovermode="x unified",
        )
        st.plotly_chart(fig_pct, use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 4 — ¿Qué dice el modelo ML?
# ---------------------------------------------------------------------------
def tab4_modelo_ml(df_pred: pd.DataFrame, df_feat: pd.DataFrame, metrics: dict, año_global: int, solo_laborales: bool) -> None:
    vista = st.radio(
        "Selecciona la vista",
        ["📅 Predicción diaria", "🎉 Festivos críticos", "📉 Tendencia 2022-2025", "🔬 Simulación de producción"],
        horizontal=True, key="t4_vista",
    )
    st.markdown("---")

    # ── Predicción diaria ─────────────────────────────────────────────────
    if vista.startswith("📅"):
        lineas_d  = sorted(df_pred["linea"].unique())
        modelos_d = [m for m in MODELOS_PRINCIPALES if m in df_pred["modelo"].unique()]

        cf1, cf2, cf3, cf4 = st.columns([3,2,2,2])
        with cf1:
            lineas_sel = st.multiselect(
                "Líneas", lineas_d,
                default=["LÍNEA A"] if "LÍNEA A" in lineas_d else lineas_d[:1],
                key="t4_lineas",
            )
        with cf2:
            fecha_ini = st.date_input(
                "Desde", value=pd.Timestamp("2025-01-01").date(),
                min_value=df_pred["fecha"].min().date(),
                max_value=df_pred["fecha"].max().date(), key="t4_fi",
            )
        with cf3:
            fecha_fin = st.date_input(
                "Hasta", value=pd.Timestamp("2025-03-31").date(),
                min_value=df_pred["fecha"].min().date(),
                max_value=df_pred["fecha"].max().date(), key="t4_ff",
            )
        with cf4:
            idx_l = modelos_d.index("LGB_PerLinea") if "LGB_PerLinea" in modelos_d else 0
            mod_s = st.selectbox("Modelo", modelos_d, index=idx_l, key="t4_modelo")

        rango_h = st.slider("Rango de horas", 4, 23, (6,22), key="t4_horas")

        if not lineas_sel:
            st.warning("Selecciona al menos una línea.")
            return

        mask = (
            df_pred["linea"].isin(lineas_sel)
            & (df_pred["fecha"].dt.date >= fecha_ini)
            & (df_pred["fecha"].dt.date <= fecha_fin)
            & (df_pred["hora"] >= rango_h[0])
            & (df_pred["hora"] <= rango_h[1])
            & (df_pred["modelo"] == mod_s)
        )
        df_f = df_pred[mask].copy()
        if df_f.empty:
            st.warning("Sin datos para los filtros seleccionados.")
            return

        mae_f = df_f["error_absoluto"].mean()
        ss_r  = ((df_f["real"] - df_f["prediccion"]) ** 2).sum()
        ss_t  = ((df_f["real"] - df_f["real"].mean()) ** 2).sum()
        r2    = 1 - ss_r / ss_t if ss_t > 0 else 0.0
        h_err = int(df_f.groupby("hora")["error_absoluto"].mean().idxmax())

        m1, m2, m3 = st.columns(3)
        m1.metric("MAE del período", f"{mae_f:,.0f} pax")
        m2.metric("R²", f"{r2:.3f}")
        m3.metric("Hora con mayor error", f"{h_err}:00 h")

        df_pl = df_f.groupby(["fecha","linea"])[["real","prediccion"]].mean().reset_index()
        fig   = go.Figure()
        for linea in lineas_sel:
            sub = df_pl[df_pl["linea"] == linea]
            col_l = COLOR_LINEA_ID.get(linea, COLOR_REAL)
            fig.add_trace(go.Scatter(
                x=sub["fecha"], y=sub["real"],
                name=f"{linea} — Real", mode="lines",
                line=dict(color=col_l, width=1.8), opacity=0.9, legendgroup=linea,
            ))
            fig.add_trace(go.Scatter(
                x=sub["fecha"], y=sub["prediccion"],
                name=f"{linea} — {mod_s}", mode="lines",
                line=dict(color=col_l, width=1.5, dash="dot"), opacity=0.75, legendgroup=linea,
            ))
        fig.update_layout(
            title=f"Demanda real vs predicha — {mod_s}",
            xaxis_title="Fecha", yaxis_title="Pasajeros promedio / hora",
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            hovermode="x unified", height=450, template="plotly_white", margin=dict(t=50,b=80),
        )
        st.plotly_chart(fig, use_container_width=True)

        # [INICIATIVA PROPIA] MAE por hora — identifica en qué horas falla el modelo
        st.markdown("#### Error del modelo por hora del día")
        mae_h = df_f.groupby("hora")["error_absoluto"].mean().reset_index()
        max_mae = mae_h["error_absoluto"].max()
        fig_eh = go.Figure(go.Bar(
            x=mae_h["hora"], y=mae_h["error_absoluto"],
            marker_color=["#D84343" if v == max_mae else "#7EBE31" for v in mae_h["error_absoluto"]],
            hovertemplate="%{x}:00 h → MAE %{y:,.0f} pax<extra></extra>",
        ))
        fig_eh.update_layout(
            xaxis_title="Hora", yaxis_title="MAE promedio (pax)",
            template="plotly_white", height=260, showlegend=False,
            xaxis=dict(tickmode="linear", dtick=1), margin=dict(t=10,b=40),
        )
        st.plotly_chart(fig_eh, use_container_width=True)

    # ── Festivos críticos ─────────────────────────────────────────────────
    elif vista.startswith("🎉"):
        col_a, col_b = st.columns(2)
        with col_a:
            año_f = st.selectbox("Año", [2025,2024,2023], key="t4_fest_year")
        with col_b:
            mod_c = st.selectbox(
                "Comparar Baseline contra",
                ["LGB_PerLinea","XGBoost","LightGBM","RandomForest"],
                key="t4_fest_mod",
            )

        df_bf   = df_pred[df_pred["modelo"].isin(["Baseline", mod_c])]
        df_bf   = df_bf[df_bf["fecha"].dt.year == año_f]
        df_fest = calcular_festivos_df(df_bf, año_f)

        if df_fest.empty:
            st.info("No hay datos de festivos para este año."); return

        mae_bg = df_fest[df_fest["modelo"] == "Baseline"]["mae"].mean()
        mae_mg = df_fest[df_fest["modelo"] == mod_c]["mae"].mean()
        pct_mj = (mae_bg - mae_mg) / mae_bg * 100 if mae_bg > 0 else 0

        bdr = "#7EBE31" if pct_mj > 0 else "#D84343"
        bg  = "#F0F8E8" if pct_mj > 0 else "#FFF4F4"
        st.markdown(
            f"<div style='background:{bg};border:2px solid {bdr};border-radius:8px;"
            f"padding:20px;text-align:center;margin-bottom:16px;'>"
            f"<h2 style='color:#010004;margin:0;'>Los modelos ML reducen el error en festivos un "
            f"<span style='color:{bdr};'>{pct_mj:.0f}%</span> vs el histórico</h2>"
            f"<p style='margin:8px 0 0 0;color:#555;'>Baseline MAE: {mae_bg:,.0f} pax · "
            f"{mod_c} MAE: {mae_mg:,.0f} pax</p></div>",
            unsafe_allow_html=True,
        )

        tabla_c = tabla_festivos_comparativa(df_fest, "Baseline", mod_c)
        col_bn  = "MAE Baseline"
        col_an  = f"MAE {mod_c}"

        def _col_mej(val):
            if isinstance(val, (int, float)):
                if val >= 50:   return "background-color:#d4edda;color:#155724"
                elif val >= 20: return "background-color:#fff3cd;color:#856404"
                else:           return "background-color:#f8d7da;color:#721c24"
            return ""

        st.dataframe(tabla_c.style.map(_col_mej, subset=["Mejora %"]), use_container_width=True, hide_index=True)

        df_bar = df_fest[df_fest["modelo"].isin(["Baseline", mod_c])].copy()
        # Etiqueta corta: solo fecha + nombre abreviado (10 chars) separados por espacio
        df_bar["etiqueta"] = (
            df_bar["fecha_date"].dt.strftime("%d/%m")
            + " " + df_bar["festivo_nombre"].str[:10]
        )
        fig_fb = px.bar(
            df_bar.sort_values("fecha_date"),
            x="etiqueta", y="mae", color="modelo", barmode="group",
            color_discrete_map={"Baseline": COLOR_ERROR, mod_c: "#7EBE31"},
            labels={"mae":"MAE (pasajeros)","etiqueta":"","modelo":"Modelo"},
            title=f"MAE por festivo — Baseline vs {mod_c}", height=460,
        )
        fig_fb.update_layout(
            template="plotly_white",
            xaxis=dict(tickangle=-90, tickfont=dict(size=11)),
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
            margin=dict(t=50, b=160, r=120),
        )
        st.plotly_chart(fig_fb, use_container_width=True)

    # ── Tendencia 2022-2025 ───────────────────────────────────────────────
    elif vista.startswith("📉"):
        # predictions.csv solo tiene 2025 (test set).
        # Usamos featured.parquet para la serie histórica completa 2022-2025.
        df_tend = df_feat[["fecha","pasajeros"]].copy()
        df_tend["periodo"] = df_tend["fecha"].dt.to_period("M")

        # Detectar último mes con datos completos.
        # Meses con registros < 60 % de la mediana 2022-2024 se consideran incompletos.
        cnt = df_tend.groupby("periodo").size()
        ref_mediana = cnt[cnt.index.year < 2025].median()
        meses_ok    = cnt[cnt >= ref_mediana * 0.6].index
        ultimo_mes  = meses_ok.max()                          # ej. 2025-09
        mes_corte   = ultimo_mes.month                         # 9
        label_corte = ultimo_mes.to_timestamp().strftime("%B %Y").capitalize()

        df_tend_clean = df_tend[df_tend["periodo"] <= ultimo_mes]

        # Serie mensual (solo meses completos)
        df_mn = (
            df_tend_clean.groupby("periodo")["pasajeros"].sum()
            .reset_index()
        )
        df_mn["fecha_str"] = df_mn["periodo"].astype(str)
        df_mn["pasajeros"] = df_mn["pasajeros"].round(0)

        # YoY proporcional: mismo ventana ene-{mes_corte} para todos los años.
        # Así 2025 no se compara contra un año completo.
        df_yoy = df_tend_clean[df_tend_clean["fecha"].dt.month <= mes_corte].copy()
        yoy = df_yoy.groupby(df_yoy["fecha"].dt.year)["pasajeros"].sum()

        def _v(y1, y2):
            if y1 in yoy.index and y2 in yoy.index and yoy[y1] > 0:
                return (yoy[y2] - yoy[y1]) / yoy[y1] * 100
            return None

        v23 = _v(2022,2023); v24 = _v(2023,2024); v25 = _v(2024,2025)
        ventana = f"ene–{'sep' if mes_corte==9 else f'mes {mes_corte}'}"

        st.caption(
            f"⚠️ Los datos de 2025 están disponibles hasta **{label_corte}**. "
            f"Las variaciones YoY se comparan sobre la misma ventana ({ventana}) "
            "en todos los años para que la comparación sea justa."
        )

        d1, d2, d3 = st.columns(3)
        d1.metric(f"Variación 2022→2023 ({ventana})", f"{v23:+.1f}%" if v23 is not None else "N/D",
                  delta=f"{v23:.1f}%" if v23 is not None else None, delta_color="inverse")
        d2.metric(f"Variación 2023→2024 ({ventana})", f"{v24:+.1f}%" if v24 is not None else "N/D",
                  delta=f"{v24:.1f}%" if v24 is not None else None, delta_color="inverse")
        d3.metric(f"Variación 2024→2025 ({ventana})", f"{v25:+.1f}%" if v25 is not None else "N/D",
                  delta=f"{v25:.1f}%" if v25 is not None else None, delta_color="inverse")

        fig_a = go.Figure()
        fig_a.add_trace(go.Scatter(
            x=df_mn["fecha_str"], y=df_mn["pasajeros"],
            fill="tozeroy", name="Pasajeros reales",
            line=dict(color="#4A5E9A", width=2),
            fillcolor="rgba(74,94,154,0.2)",
            mode="lines+markers", marker=dict(size=5),
            hovertemplate="%{x}: %{y:,.0f} pax<extra></extra>",
        ))
        yv = df_mn["pasajeros"].values
        xi = np.arange(len(yv))
        if len(xi) > 1:
            coef  = np.polyfit(xi, yv, 1)
            trend = np.polyval(coef, xi)
            fig_a.add_trace(go.Scatter(
                x=df_mn["fecha_str"], y=trend,
                name="Tendencia lineal",
                line=dict(color=COLOR_ERROR, width=2, dash="dash"), mode="lines",
            ))

        # Anotación en el último mes completo
        fig_a.add_annotation(
            x=ultimo_mes.to_timestamp().strftime("%Y-%m"),
            y=df_mn["pasajeros"].max() * 0.95,
            text=f"← Último mes<br>completo ({label_corte})",
            showarrow=True, arrowhead=2, arrowcolor="#7EBE31",
            font=dict(size=10, color="#555"), bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#7EBE31", borderwidth=1, borderpad=4,
            ax=40, ay=-30,
        )

        fig_a.update_layout(
            title="La caída de demanda se está acelerando — Serie mensual 2022–2025",
            xaxis_title="Mes", yaxis_title="Total pasajeros",
            template="plotly_white", height=450,
            legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
            margin=dict(t=60,b=80),
        )
        st.plotly_chart(fig_a, use_container_width=True)

        accel = ""
        if v24 is not None and v25 is not None:
            da = v25 - v24
            accel = f" La caída se aceleró <b>{abs(da):.1f} puntos porcentuales</b> respecto al período anterior."
        _insight(
            f"<b>Tendencia estructural ({ventana}):</b> la demanda viene cayendo desde 2023.{accel}<br>"
            "Esto implica que añadir flota sin redistribuir la oferta generaría capacidad ociosa.",
            color="red",
        )

        st.markdown("#### Comparativa de modelos — Test set 2025")
        NOMBRES = {
            "Baseline":"Baseline histórico","RandomForest":"Random Forest",
            "LightGBM":"LightGBM","XGBoost":"XGBoost","LGB_PerLinea":"LGB por Línea",
        }
        base_mae = metrics.get("Baseline",{}).get("global",{}).get("mae",1)
        filas = []
        for k, disp in NOMBRES.items():
            g = metrics.get(k,{}).get("global",{})
            if not g: continue
            mej = round((base_mae - g["mae"]) / base_mae * 100, 1)
            filas.append({"Modelo":disp,"MAE":g["mae"],"RMSE":g["rmse"],"R²":g["r2"],
                          "Mejora vs Baseline":f"{mej:+.1f}%"})
        df_ms = pd.DataFrame(filas)
        def _hl(s):
            if s.name == "MAE":
                imin = s.apply(float).idxmin()
                return ["background-color:#d4edda;font-weight:bold" if i==imin else "" for i in s.index]
            return [""]*len(s)
        st.dataframe(df_ms.style.apply(_hl, subset=["MAE"]), use_container_width=True, hide_index=True)

    # ── Simulación de producción ──────────────────────────────────────────
    elif vista.startswith("🔬"):
        st.subheader("¿Sigue siendo confiable el modelo con datos que nunca vio?")
        st.caption(
            "Holdout: 22-30 septiembre 2025 — separado antes de entrenar, "
            "evaluado al final como si fuera data nueva llegando hoy."
        )

        holdout_data = metrics.get("holdout_produccion", {})
        if not holdout_data:
            st.warning("No hay datos de holdout. Ejecuta primero `python src/03_models.py`.")
            return

        modelos_hold = holdout_data.get("modelos", {})

        # Semáforos por modelo
        cols_sem = st.columns(len(modelos_hold))
        todos_estables = True
        modelos_degradados = []

        for i, (nombre, info) in enumerate(modelos_hold.items()):
            mae_hold = info["mae"]
            drift    = info["drift_pct"]
            if drift >= 30:
                icono = "🔴"
                todos_estables = False
                modelos_degradados.append(nombre)
            elif drift >= 15:
                icono = "⚠️"
                todos_estables = False
                modelos_degradados.append(nombre)
            else:
                icono = "✅"  # drift < 15 % — incluye mejoras (período sin festivos)

            mae_test_val = metrics.get(nombre, {}).get("global", {}).get("mae", 0)
            with cols_sem[i]:
                st.metric(
                    label=f"{icono} {nombre}",
                    value=f"{mae_hold:,.0f}",
                    delta=f"{drift:+.1f}%",
                    delta_color="inverse",
                    help=f"MAE test set: {mae_test_val:,.0f} pax",
                )

        st.markdown("---")

        # Gráfico LGB_PerLinea holdout
        _hp = Path("data/output/predictions_holdout.csv")
        df_hold_csv = cargar_predictions_holdout(_hp.stat().st_mtime if _hp.exists() else 0)
        if not df_hold_csv.empty:
            df_lgb_h = df_hold_csv[df_hold_csv["modelo"] == "LGB_PerLinea"].copy()
            if not df_lgb_h.empty:
                df_lgb_agg = df_lgb_h.groupby("fecha")[["real", "prediccion"]].mean().reset_index()

                fig_hold = go.Figure()
                fig_hold.add_vrect(
                    x0=str(df_lgb_agg["fecha"].min()),
                    x1=str(df_lgb_agg["fecha"].max()),
                    fillcolor="rgba(126,190,49,0.08)",
                    layer="below", line_width=0,
                )
                fig_hold.add_trace(go.Scatter(
                    x=df_lgb_agg["fecha"], y=df_lgb_agg["real"],
                    name="Real", mode="lines",
                    line=dict(color="#009EB0", width=2.5),
                    hovertemplate="%{x|%d %b} → %{y:,.0f} pax<extra>Real</extra>",
                ))
                fig_hold.add_trace(go.Scatter(
                    x=df_lgb_agg["fecha"], y=df_lgb_agg["prediccion"],
                    name="Predicho", mode="lines",
                    line=dict(color="#7EBE31", width=2.0, dash="dot"),
                    hovertemplate="%{x|%d %b} → %{y:,.0f} pax<extra>Predicho</extra>",
                ))
                fig_hold.update_layout(
                    title="LGB_PerLinea sobre datos nunca vistos — sep 22-30, 2025",
                    xaxis_title="Fecha", yaxis_title="Pasajeros promedio / hora",
                    template="plotly_white", height=420,
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    margin=dict(t=60, b=40),
                )
                st.plotly_chart(fig_hold, use_container_width=True)

        # Insight al pie
        any_negative = any(info["drift_pct"] < -15 for info in modelos_hold.values())
        if todos_estables and any_negative:
            _insight(
                "✅ Los modelos rinden <b>mejor</b> en el holdout que en el test set completo. "
                "Esto es esperado: sep 22-30 es un período sin festivos ni eventos irregulares. "
                "El MAE alto del test refleja la dificultad de los festivos, no debilidad del modelo. "
                "<b>No se requiere reentrenamiento.</b>"
            )
        elif todos_estables:
            _insight(
                "✅ El modelo mantiene su desempeño en datos de producción. "
                "No se requiere reentrenamiento en este período."
            )
        else:
            nombres_str = ", ".join(modelos_degradados)
            _insight(
                f"⚠️ Se detecta degradación real en <b>{nombres_str}</b> (drift &gt; +15%). "
                "Evaluar reentrenamiento con datos más recientes.",
                color="red",
            )


# ---------------------------------------------------------------------------
# TAB 5 — ¿Qué hacer con esto?
# ---------------------------------------------------------------------------
def tab5_que_hacer(df_feat: pd.DataFrame) -> None:
    st.markdown("## Sección A — Simulador: ¿valen la pena los 13 trenes nuevos?")
    st.info(
        "En enero 2025 el Metro de Medellín anunció la compra de 13 trenes nuevos "
        "que entrarán en operación en 2028, aumentando la flota de 60 a 73 (+21.7%)."
    )

    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        st.number_input("Trenes actuales", value=60, disabled=True, key="t5_act")
    with pc2:
        trenes_n = st.number_input("Trenes nuevos", min_value=1, max_value=30, value=13, step=1, key="t5_nue")
    with pc3:
        cap_tren = st.number_input("Capacidad por tren (pax)", min_value=700, max_value=1400, value=900, step=50, key="t5_cap")

    flota_n    = 60 + trenes_n
    ACT        = 40
    hw_act     = 60 / ACT
    hw_new     = hw_act * (60 / flota_n)
    red_hw     = (hw_act - hw_new) / hw_act * 100
    cap_act    = ACT * 900
    cap_new    = ACT * (flota_n / 60) * cap_tren
    mej_cap    = (cap_new - cap_act) / cap_act * 100

    df_la5 = df_feat[df_feat["linea"] == "LÍNEA A"].copy()
    if "tipo_dia" in df_la5.columns:
        df_la5 = df_la5[df_la5["tipo_dia"] == "Laboral"]
    pico_m = df_la5["hora"].isin(list(range(7,10)) + list(range(17,21))) if not df_la5.empty else pd.Series([], dtype=bool)
    dem_p95 = df_la5[pico_m]["pasajeros"].quantile(0.95) if not df_la5.empty and pico_m.any() else 0
    sin_sub = max(0, dem_p95 - cap_new)

    sm1, sm2, sm3 = st.columns(3)
    sm1.metric("Reducción de headway estimada", f"{red_hw:.1f}%")
    sm2.metric("Capacidad adicional en hora pico", f"+{cap_new - cap_act:,.0f} pax/h")
    sm3.metric(
        "Pax sin poder subir en pico (P95)",
        f"{sin_sub:,.0f}" if sin_sub > 0 else "0 — capacidad cubierta",
    )

    st.markdown("#### ¿Alcanza la flota nueva para cubrir la demanda?")
    escen = st.radio(
        "Escenario",
        [f"Flota actual (60 trenes)", f"Flota nueva ({flota_n} trenes)"],
        horizontal=True, key="t5_escenario",
    )
    es_n = "nueva" in escen.lower()

    gtfs = cargar_gtfs_frequency()
    fd: dict = {}
    if gtfs is not None:
        fl = gtfs[(gtfs["linea"] == "LA") & (gtfs["tipo_dia"] == "Laboral")]
        fd = fl.set_index("hora")["flota_activa"].to_dict()

    dem_h = (
        df_la5.groupby("hora")["pasajeros"].mean().reset_index(name="dem")
        if not df_la5.empty
        else pd.DataFrame({"hora": range(4,24), "dem": [0]*20})
    )

    rows = []
    for h in range(4, 24):
        dem_v = float(dem_h[dem_h["hora"] == h]["dem"].values[0]) if h in dem_h["hora"].values else 0
        fl_h  = fd.get(h, 20)
        cap_h = fl_h * (flota_n / 60) * cap_tren if es_n else fl_h * cap_tren
        rows.append({"hora": h, "dem": dem_v, "cap": cap_h})
    df_sim = pd.DataFrame(rows)

    fig_sim = go.Figure()
    fig_sim.add_trace(go.Bar(
        x=df_sim["hora"], y=df_sim["dem"],
        name="Demanda promedio", marker_color="#4A5E9A",
        hovertemplate="%{x}:00 h → demanda %{y:,.0f} pax<extra></extra>",
    ))
    fig_sim.add_trace(go.Bar(
        x=df_sim["hora"], y=df_sim["cap"],
        name="Capacidad estimada",
        marker_color=["#4AA64A" if r["cap"] >= r["dem"] else "#D84343" for _,r in df_sim.iterrows()],
        hovertemplate="%{x}:00 h → capacidad %{y:,.0f} pax<extra></extra>",
    ))
    fig_sim.update_layout(
        barmode="group",
        xaxis_title="Hora del día", yaxis_title="Pasajeros",
        template="plotly_white", height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        xaxis=dict(tickmode="linear", dtick=1), margin=dict(t=10,b=40),
    )
    st.plotly_chart(fig_sim, use_container_width=True)

    if sin_sub > 0:
        _dark_box(
            f"Incluso con los {trenes_n} trenes nuevos, la demanda en hora pico "
            f"seguiría superando la capacidad en <strong style='color:#D84343;'>"
            f"{sin_sub:,.0f} pax/h (P95)</strong>. "
            "Se requiere redistribución de horarios, no solo más flota."
        )
    else:
        _dark_box(
            f"Con los {trenes_n} trenes nuevos, la Línea A tendría capacidad para "
            f"absorber el pico de demanda actual. La frecuencia mejoraría un "
            f"<strong style='color:#7EBE31;'>{red_hw:.1f}%</strong>, "
            "pero la demanda no aumentará solo por tener más trenes."
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("## Sección B — Recomendaciones operativas")
    rc1, rc2, rc3 = st.columns(3)

    for col, icon, titulo, desc in [
        (rc1, "🕐", "Reducir frecuencia valle",
         "Reducir frecuencia en horas valle (10–15h) en metrocables, "
         "donde el declive relativo es más pronunciado."),
        (rc2, "📅", "Ajustar operación en festivos",
         "Usar el modelo predictivo en festivos (−97% de error vs Baseline) — "
         "el histórico sobredimensiona la oferta hasta 10×."),
        (rc3, "📊", "Monitorear Línea A",
         "Usar Línea A como indicador líder del sistema: concentra el mayor "
         "volumen y cualquier variación impacta la capacidad global."),
    ]:
        with col:
            st.markdown(
                f"<div style='background:#F0F4F8;border-top:3px solid #7EBE31;"
                f"border-radius:6px;padding:16px;'>"
                f"<h4 style='color:#010004;'>{icon} {titulo}</h4>"
                f"<p style='font-size:0.87rem;color:#444;'>{desc}</p></div>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# TAB 6 — Mapa (sin modificar)
# ---------------------------------------------------------------------------
def seccion_mapa(df: pd.DataFrame) -> None:
    st.caption(
        "Visualización geográfica de la demanda horaria en el sistema Metro de Medellín. "
        "El grosor y color de cada línea reflejan el promedio histórico de pasajeros "
        "para la hora y tipo de día seleccionados."
    )
    geojson_data = cargar_geojson()
    if geojson_data is None:
        st.warning("GeoJSON no encontrado en data/raw/Lineas_Sistema_Metro.geojson"); return

    tabla_demanda, max_por_linea = calcular_tabla_demanda(df)
    lineas_disponibles = sorted(df["linea"].unique())

    c1, c2, c3, c4 = st.columns([2,3,1,4])
    with c1:
        tipo_dia = st.selectbox("Tipo de día", ["Laboral","Sábado","Domingo/Festivo"], key="mapa_tipo_dia")
    with c2:
        hora = st.slider("Hora", min_value=4, max_value=23, value=8, key="mapa_hora")
    with c3:
        st.markdown("<br>", unsafe_allow_html=True)
        solo_festivos = st.checkbox("Festivos", key="mapa_festivos")
    with c4:
        lineas_sel = st.multiselect("Líneas visibles", lineas_disponibles, default=lineas_disponibles, key="mapa_lineas")

    c5, c6, c7, c8 = st.columns([3,3,2,3])
    with c5:
        modo_radio = st.radio("Escala de demanda", ["Totales","Normalizado (% p95 por línea)"], key="mapa_modo")
    with c6:
        paleta = st.radio("Paleta de color", ["🟢🔴 Verde-Rojo (intensidad)","🎨 Colores oficiales Metro"], key="mapa_paleta")
    with c7:
        fondo = st.radio("Fondo del mapa", ["Claro","Oscuro"], key="mapa_fondo")
    with c8:
        modo_animacion = st.checkbox("Modo animación", key="mapa_anim")
        if modo_animacion:
            tipo_anim = st.radio("Simular por", ["📅 Día completo (horas 4–23)","🗓️ Semana (Lun–Dom)"], key="mapa_tipo_anim")

    if not lineas_sel:
        st.warning("Selecciona al menos una línea."); return

    modo = "Totales" if modo_radio.startswith("Totales") else "Normalizado"

    if modo_animacion:
        por_semana = tipo_anim.startswith("🗓️")
        if por_semana:
            st.info("El GIF semanal genera **140 frames** (7 días × 20 horas) a 3 fps → ~47 s. Tarda 1–2 minutos.")
        else:
            st.info("El GIF diario genera **20 frames** (horas 4–23) · 10–20 s de generación.")
        if st.button("▶ Generar animación", key="mapa_btn_gif"):
            with st.spinner("Renderizando animación..."):
                if por_semana:
                    gif_data = _generar_gif_semana(
                        geojson_data, tabla_demanda, max_por_linea,
                        solo_festivos, lineas_sel, modo, paleta,
                    )
                    caption = "Demanda semanal — 7 días × 20 horas (3 fps)"
                else:
                    gif_data = _generar_gif_animacion(
                        geojson_data, tabla_demanda, max_por_linea,
                        tipo_dia, solo_festivos, lineas_sel, modo, paleta,
                    )
                    caption = f"Demanda por hora — {tipo_dia}"
            if gif_data:
                col_gif, _ = st.columns([13,7])
                with col_gif:
                    st.image(gif_data, caption=caption, use_container_width=True)
            else:
                st.warning("Sin datos suficientes para la animación.")
    else:
        demandas = _calcular_demandas_hora(tabla_demanda, max_por_linea,
                                           tipo_dia, hora, solo_festivos, lineas_sel, modo)
        if not demandas:
            st.warning("No hay datos. Prueba desactivar 'Festivos' o cambiar el tipo de día."); return
        mapa = _crear_mapa_folium(geojson_data, demandas, lineas_sel, paleta, fondo)
        st_folium(mapa, use_container_width=True, height=460)
        st.markdown("##### Demanda promedio — detalle por línea")
        filas = []
        for l, (nv, rv) in sorted(demandas.items(), key=lambda x: -x[1][1]):
            hex_c = COLOR_LINEA_ID.get(l, "#888888")
            filas.append({
                "": f"<div style='width:14px;height:14px;background:{hex_c};border-radius:3px;'></div>",
                "Línea": l,
                "Pax promedio": f"{int(round(rv)):,}",
                "Demanda relativa": f"{nv*100:.1f}%",
            })
        df_tabla = pd.DataFrame(filas)
        st.write(df_tabla.to_html(escape=False, index=False), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(df_feat: pd.DataFrame):
    with st.sidebar:
        logo_path = Path("data/metro_medellin_logo.png")
        if logo_path.exists():
            st.image(str(logo_path), use_container_width=True)
        else:
            st.markdown("## 🚇 Metro Medellín")

        años_d = [int(x) for x in sorted(df_feat["año"].unique(), reverse=True)] if "año" in df_feat.columns else [2024]
        def_a  = 2024 if 2024 in años_d else años_d[0]
        año_g  = st.selectbox(
            "Año de análisis", años_d, index=años_d.index(def_a), key="sidebar_año",
            help="Afecta tabs 2, 3 y 4. No modifica El dataset ni el Mapa.",
        )
        solo_lab = st.checkbox("Solo días laborales", value=False, key="sidebar_laborales")

        st.divider()
        st.markdown(
            "<small>🤖 <b>Modelo:</b> LGB_PerLinea · MAE 771 pax/h</small><br>"
            "<small>📅 <b>Datos:</b> 2022–2025 · EAFIT Git Hug</small>",
            unsafe_allow_html=True,
        )
    return año_g, solo_lab


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    with st.spinner("Cargando datos..."):
        df_feat = cargar_featured()
        df_pred = cargar_predictions()
        _mp = Path("data/output/metrics.json")
        metrics = cargar_metrics(_mp.stat().st_mtime if _mp.exists() else 0)

    año_global, solo_laborales = render_sidebar(df_feat)

    st.title("🚇 Metro de Medellín — Dashboard Predictivo ML")
    st.divider()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋 El dataset",
        "📊 ¿Cómo viaja Medellín?",
        "🔍 El cuello de botella",
        "🤖 ¿Qué dice el modelo ML?",
        "💡 ¿Qué hacer con esto?",
        "🗺️ Mapa de demanda",
    ])

    with tab1:
        tab1_dataset(df_feat)
    with tab2:
        tab2_patrones(df_feat, año_global, solo_laborales)
    with tab3:
        tab3_cuello_botella(df_feat, año_global, solo_laborales)
    with tab4:
        tab4_modelo_ml(df_pred, df_feat, metrics, año_global, solo_laborales)
    with tab5:
        tab5_que_hacer(df_feat)
    with tab6:
        seccion_mapa(df_pred)


if __name__ == "__main__":
    main()
