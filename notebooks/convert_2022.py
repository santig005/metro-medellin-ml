#!/usr/bin/env python3
"""
notebooks/convert_2022.py  — script de una sola vez
Lee data/raw/Afluencia_2022.xlsx y lo convierte al mismo formato wide que
afluencia-metro.csv: columnas DIA, LINEA, 4:00, 5:00, ..., 23:00, TOTAL.

Tratamiento de nulos (en este orden):
  1. Línea L → fillna(0): horas sin servicio del cable Arví, no datos faltantes.
  2. Cierres operacionales confirmados → drop de esas filas (no imputar).
  3. NaN puntuales restantes (<1%) → mediana(linea, hora, dia_semana) del año 2022.

Salida: data/raw/afluencia-2022-normalizado.csv
"""
import sys
import datetime
import warnings

import numpy as np
import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
EXCEL_IN  = "data/raw/Afluencia_2022.xlsx"
CSV_OUT   = "data/raw/afluencia-2022-normalizado.csv"

HORAS = [f"{h}:00" for h in range(4, 24)]   # columnas de salida, igual que el CSV

# Líneas conocidas (igual que en el ETL)
LINEAS_VALIDAS = {
    "LÍNEA A", "LÍNEA B", "LÍNEA H", "LÍNEA J", "LÍNEA K",
    "LÍNEA L", "LÍNEA M", "LÍNEA P", "LÍNEA T-A",
    "LÍNEA 1", "LÍNEA 2", "LÍNEA O",
}

# Cierres operacionales: (linea, fecha_ini_inclusive, fecha_fin_inclusive)
CIERRES = [
    ("LÍNEA K", "2022-06-29", "2022-07-09"),
    ("LÍNEA H", "2022-10-08", "2022-10-15"),
    ("LÍNEA J", "2022-10-15", "2022-10-23"),
    ("LÍNEA P", "2022-05-08", "2022-05-08"),
    ("LÍNEA P", "2022-06-21", "2022-06-28"),
    ("LÍNEA M", "2022-06-29", "2022-07-01"),
]


# ---------------------------------------------------------------------------
# UTILIDADES
# ---------------------------------------------------------------------------
def _val_to_hora_str(val) -> str:
    """Convierte un valor de celda Excel (time object/str/int) a 'H:00' o ''."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if isinstance(val, datetime.time):
        return f"{val.hour}:00" if val.minute == 0 and 4 <= val.hour <= 23 else ""
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            h, m = int(parts[0]), int(parts[1])
            if 4 <= h <= 23 and m == 0:
                return f"{h}:00"
        except (ValueError, IndexError):
            pass
    return ""


# ---------------------------------------------------------------------------
# 1. LEER EXCEL
# ---------------------------------------------------------------------------
def leer_excel() -> pd.DataFrame:
    print(f"[convert] Leyendo: {EXCEL_IN}")
    df_raw = pd.read_excel(EXCEL_IN, header=None, engine="openpyxl")
    print(f"[convert] Shape raw: {df_raw.shape}")

    # Fila 0: nombres de columna de metadatos (Día, Línea de Servicio, …)
    # Fila 1: horas como datetime.time objects (4:00, 5:00, …, 23:00)
    # Datos desde fila 2
    row0 = df_raw.iloc[0].tolist()
    row1 = df_raw.iloc[1].tolist()

    cols = []
    for r0, r1 in zip(row0, row1):
        r1h = _val_to_hora_str(r1)
        if r1h:
            # La fila 1 tiene la hora → tiene precedencia sobre el texto de fila 0
            cols.append(r1h)
        else:
            r0s = (
                str(r0).strip()
                if r0 is not None and not (isinstance(r0, float) and np.isnan(r0))
                else ""
            )
            cols.append(r0s if r0s and r0s.lower() not in ("nan", "none") else "_")

    df = df_raw.iloc[2:].copy()
    df.columns = cols
    df = df.reset_index(drop=True)

    fecha_col = cols[0]   # "Día"
    linea_col = cols[1]   # "Línea de Servicio"
    hora_cols = [c for c in cols if c in HORAS]

    print(f"[convert] Columnas de hora encontradas: {hora_cols}")

    # Parsear fechas (ya son datetime.datetime en el Excel)
    df[fecha_col] = pd.to_datetime(df[fecha_col], errors="coerce")
    df = df.dropna(subset=[fecha_col]).copy()

    # Normalizar líneas a mayúsculas y filtrar solo las conocidas
    df[linea_col] = df[linea_col].astype(str).str.strip().str.upper()
    df = df[df[linea_col].isin(LINEAS_VALIDAS)].copy()

    # Solo 2022
    df = df[df[fecha_col].dt.year == 2022].copy()
    df = df.reset_index(drop=True)

    # Limpiar numéricos
    for col in hora_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"[convert] Filas válidas de 2022: {len(df)}  ({df[linea_col].nunique()} líneas)")
    return df, fecha_col, linea_col, hora_cols


# ---------------------------------------------------------------------------
# 2. TRATAMIENTOS DE NULOS
# ---------------------------------------------------------------------------
def tratar_nulos(df: pd.DataFrame, fecha_col: str, linea_col: str, hora_cols: list) -> pd.DataFrame:

    # ── Tratamiento 1: Línea L → 0 ──────────────────────────────────────────
    mask_l = df[linea_col] == "LÍNEA L"
    n_nan_l = int(df.loc[mask_l, hora_cols].isna().sum().sum())
    df.loc[mask_l, hora_cols] = df.loc[mask_l, hora_cols].fillna(0)
    print(f"[convert] Tratamiento 1 (Línea L → 0): {n_nan_l} celdas rellenas")

    # ── Tratamiento 2: cierres de servicio → drop ────────────────────────────
    cierres_set: set[tuple] = set()
    for linea, ini, fin in CIERRES:
        for f in pd.date_range(ini, fin):
            cierres_set.add((linea, f.date()))

    df["_fecha_date"] = df[fecha_col].dt.date
    mask_cierre = df.apply(
        lambda row: (row[linea_col], row["_fecha_date"]) in cierres_set, axis=1
    )
    n_drop = int(mask_cierre.sum())
    df = df[~mask_cierre].drop(columns=["_fecha_date"]).copy()
    print(f"[convert] Tratamiento 2 (cierres → drop): {n_drop} filas eliminadas")

    # ── Tratamiento 3: NaN puntuales → mediana(linea, hora, dia_semana) ─────
    # Convertir a formato largo para calcular medianas vectorizadamente
    df["_dow"] = df[fecha_col].dt.dayofweek

    df_long = df.melt(
        id_vars=[fecha_col, linea_col, "_dow"],
        value_vars=hora_cols,
        var_name="hora",
        value_name="pax",
    )
    nulos_antes = int(df_long["pax"].isna().sum())

    if nulos_antes > 0:
        medianas = (
            df_long.dropna(subset=["pax"])
            .groupby([linea_col, "hora", "_dow"])["pax"]
            .median()
            .reset_index(name="_med")
        )
        df_long = df_long.merge(medianas, on=[linea_col, "hora", "_dow"], how="left")
        df_long["pax"] = df_long["pax"].fillna(df_long["_med"])
        df_long = df_long.drop(columns=["_med"])

    nulos_despues = int(df_long["pax"].isna().sum())
    print(f"[convert] Tratamiento 3 (mediana): {nulos_antes} NaN → {nulos_despues} restantes")

    # Volver a formato wide
    df_wide = df_long.pivot_table(
        index=[fecha_col, linea_col, "_dow"],
        columns="hora",
        values="pax",
        aggfunc="first",
    ).reset_index()
    df_wide = df_wide.drop(columns=["_dow"])

    # Restaurar orden de columnas de horas
    hora_cols_presentes = [h for h in HORAS if h in df_wide.columns]
    df_wide = df_wide[[fecha_col, linea_col] + hora_cols_presentes]

    return df_wide, fecha_col, linea_col, hora_cols_presentes


# ---------------------------------------------------------------------------
# 3. CONSTRUIR CSV DE SALIDA
# ---------------------------------------------------------------------------
def construir_csv(df_wide: pd.DataFrame, fecha_col: str, linea_col: str, hora_cols: list) -> pd.DataFrame:
    # DIA: mismo formato que el CSV original → "D/M/YYYY" sin ceros a la izquierda
    df_out = df_wide.copy()
    df_out["DIA"] = df_wide[fecha_col].apply(
        lambda d: f"{d.day}/{d.month}/{d.year}"
    )

    # TOTAL: suma de horas (entero)
    df_out["TOTAL"] = df_wide[hora_cols].sum(axis=1, min_count=1).round().astype("Int64")

    # Renombrar LINEA
    df_out = df_out.rename(columns={linea_col: "LINEA"})

    # Redondear horas a entero (los valores originales son conteos de personas)
    for col in hora_cols:
        df_out[col] = df_out[col].round().astype("Int64")

    # Columnas en el orden exacto del CSV
    cols_salida = ["DIA", "LINEA"] + hora_cols + ["TOTAL"]
    df_out = df_out[cols_salida].sort_values(["DIA", "LINEA"]).reset_index(drop=True)

    return df_out


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    df, fecha_col, linea_col, hora_cols = leer_excel()

    n_filas_originales = len(df)
    print(f"\n[convert] Filas antes de tratamientos: {n_filas_originales}")

    df_wide, fecha_col, linea_col, hora_cols = tratar_nulos(df, fecha_col, linea_col, hora_cols)

    n_filas_despues = len(df_wide)
    print(f"[convert] Filas después de tratamientos: {n_filas_despues}")
    print(f"[convert] Filas excluidas (cierres): {n_filas_originales - n_filas_despues}")

    df_out = construir_csv(df_wide, fecha_col, linea_col, hora_cols)

    df_out.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")
    print(f"\n[convert] Guardado: {CSV_OUT}  ({len(df_out)} filas, {len(df_out.columns)} columnas)")
    print(f"[convert] Columnas: {list(df_out.columns)}")
    print(f"[convert] Fechas:   {df_out['DIA'].iloc[0]} → {df_out['DIA'].iloc[-1]}")
    print(f"[convert] Líneas:   {sorted(df_out['LINEA'].unique())}")

    # Verificación rápida: total de filas esperadas
    # 365 días × 12 líneas = 4380 menos las filas de cierres
    print(f"\n[convert] Verificación: {len(df_out)} filas "
          f"(esperado ~{365*12} = 4380 menos {n_filas_originales - n_filas_despues} cierres)")


if __name__ == "__main__":
    main()
