#!/usr/bin/env python3
"""
notebooks/merge_sources.py  — script de una sola vez
Carga afluencia-2022-normalizado.csv + afluencia-metro.csv, verifica que
no haya solapamiento de fechas, concatena y sobreescribe afluencia-metro.csv.

Prerequisito: ejecutar notebooks/convert_2022.py primero.
"""
import sys
import warnings

import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore")

CSV_2022   = "data/raw/afluencia-2022-normalizado.csv"
CSV_ORIGEN = "data/raw/afluencia-metro.csv"
CSV_SALIDA = "data/raw/afluencia-metro.csv"   # sobreescribe

HORAS = [f"{h}:00" for h in range(4, 24)]


def parsear_fecha(series: pd.Series) -> pd.Series:
    """Parseo robusto de la columna DIA (D/M/YYYY y M/D/YYYY)."""
    fechas = pd.to_datetime(series, dayfirst=True, errors="coerce")
    mask = fechas.isna()
    fechas[mask] = pd.to_datetime(series[mask], dayfirst=False, errors="coerce")
    return fechas


def main():
    # ── Cargar fuentes ───────────────────────────────────────────────────────
    print(f"[merge] Leyendo: {CSV_2022}")
    df_2022 = pd.read_csv(CSV_2022, encoding="utf-8-sig", dtype=str)
    print(f"[merge] Filas 2022: {len(df_2022):,}")

    print(f"[merge] Leyendo: {CSV_ORIGEN}")
    df_orig = pd.read_csv(CSV_ORIGEN, encoding="utf-8-sig", dtype=str)
    n_orig = len(df_orig)
    print(f"[merge] Filas originales: {n_orig:,}")

    # ── Verificar solapamiento de fechas ─────────────────────────────────────
    fechas_2022 = parsear_fecha(df_2022["DIA"]).dt.date
    fechas_orig = parsear_fecha(df_orig["DIA"]).dt.date

    overlap = set(fechas_2022) & set(fechas_orig)
    if overlap:
        fechas_str = sorted(str(f) for f in overlap)[:10]
        raise ValueError(
            f"[merge] DETENIDO: hay {len(overlap)} fechas solapadas entre las fuentes.\n"
            f"  Primeras 10: {fechas_str}\n"
            f"  Verifica que afluencia-metro.csv solo contiene 2023+."
        )
    print(f"[merge] Sin solapamiento de fechas. "
          f"2022: {fechas_2022.min()} → {fechas_2022.max()}  |  "
          f"Original: {fechas_orig.min()} → {fechas_orig.max()}")

    # ── Verificar columnas compatibles ───────────────────────────────────────
    cols_2022 = set(df_2022.columns)
    cols_orig = set(df_orig.columns)
    solo_en_orig = cols_orig - cols_2022
    solo_en_2022 = cols_2022 - cols_orig
    if solo_en_orig:
        print(f"  [merge] Columnas solo en original (se añadirán con NaN en 2022): {solo_en_orig}")
    if solo_en_2022:
        print(f"  [merge] Columnas solo en 2022 (se descartarán): {solo_en_2022}")

    # ── Concatenar: 2022 primero, luego 2023-2025 ────────────────────────────
    df_merged = pd.concat([df_2022, df_orig], ignore_index=True)
    n_merged = len(df_merged)

    print(f"\n[merge] Resultado: {n_orig:,} + {len(df_2022):,} = {n_merged:,} filas")
    print(f"[merge] Filas añadidas: {n_merged - n_orig:,}")

    # ── Guardar (sobreescribe afluencia-metro.csv) ───────────────────────────
    df_merged.to_csv(CSV_SALIDA, index=False, encoding="utf-8-sig")
    print(f"[merge] Guardado: {CSV_SALIDA}  ({n_merged:,} filas)")

    # ── Verificación post-merge ───────────────────────────────────────────────
    df_check = pd.read_csv(CSV_SALIDA, encoding="utf-8-sig", dtype=str)
    fechas_check = parsear_fecha(df_check["DIA"])
    años = sorted(fechas_check.dt.year.dropna().unique().astype(int))
    print(f"[merge] Verificación lectura: {len(df_check):,} filas  |  Años: {años}")
    print(f"[merge] Rango: {fechas_check.min().date()} → {fechas_check.max().date()}")
    print("[merge] Completado sin errores.")


if __name__ == "__main__":
    main()
