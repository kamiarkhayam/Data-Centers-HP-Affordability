import sys
from pathlib import Path
_repo = Path(__file__).resolve().parent.parent
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))
from config import DATA_TABLES, DATA_TABLES_52

import os
import glob
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----- CONFIG (paths relative to repo) -----
SRC_ROOT = str(DATA_TABLES)
DST_ROOT = str(DATA_TABLES_52)
COMPARE_YEARS = [2025, 2040]
# ------------------

def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def _mirror_path(src_path: str) -> str:
    # Preserve the directory tree starting at SRC_ROOT into DST_ROOT
    rel = os.path.relpath(src_path, SRC_ROOT)
    return os.path.join(DST_ROOT, rel)

def _coerce_int(s):
    return pd.to_numeric(s, errors="coerce").astype("Int64")

def _split_26_to_52(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """
    Duplicate each (season_name, time_of_day_name, ...) row into two rows:
      season' = 2*s - 1 and 2*s
      value'  = value / 2
    If already 52 seasons, return unchanged.
    """
    out = df.copy()

    # detect current number of seasons
    try:
        n_seasons = int(pd.to_numeric(
            out["season_name"].astype(str).str.extract(r"(\d+)", expand=False),
            errors="coerce"
        ).dropna().nunique())
    except Exception:
        n_seasons = 0

    if n_seasons == 52:
        return out

    # normalize season_name column to int
    out["season_name"] = out["season_name"].astype(str).str.extract(r"(\d+)", expand=False)
    out["season_name"] = _coerce_int(out["season_name"]).astype(int)

    # numeric value col
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce").fillna(0.0)

    a = out.copy()
    b = out.copy()

    a["season_name"] = a["season_name"] * 2 - 1
    b["season_name"] = b["season_name"] * 2

    a[value_col] *= 0.5
    b[value_col] *= 0.5

    out52 = pd.concat([a, b], ignore_index=True)

    # Keep integer-like cols as ints where present
    for c in ("periods", "season_name", "time_of_day_name"):
        if c in out52.columns:
            out52[c] = _coerce_int(out52[c])

    # sort for readability
    sort_cols = [c for c in ["regions", "periods", "demand_name", "season_name", "time_of_day_name"] if c in out52.columns]
    if sort_cols:
        out52 = out52.sort_values(sort_cols).reset_index(drop=True)

    return out52

def _check_sum_dds(df: pd.DataFrame) -> None:
    if not all(c in df.columns for c in ("regions", "periods", "demand_name", "dds")):
        return
    g = df.groupby(["regions", "periods", "demand_name"], dropna=False)["dds"].sum()
    bad = g[~np.isclose(g.values, 1.0, rtol=1e-10, atol=1e-10)]
    if not bad.empty:
        print("[WARN] DDS group(s) not summing to 1 after split:")
        print(bad)

def _check_sum_segfrac(df: pd.DataFrame) -> None:
    if not all(c in df.columns for c in ("periods", "segfrac")):
        return
    g = df.groupby(["periods"], dropna=False)["segfrac"].sum()
    bad = g[~np.isclose(g.values, 1.0, rtol=1e-10, atol=1e-10)]
    if not bad.empty:
        print("[WARN] SEGFRAC period(s) not summing to 1 after split:")
        print(bad)

def _process_dds_file(src_path: str) -> str | None:
    """Return destination path if conversion succeeded, else None."""
    try:
        df = pd.read_csv(src_path)
    except Exception as e:
        print(f"[SKIP] Failed to read DDS: {src_path} ({e})")
        return None

    need = ["regions", "periods", "season_name", "time_of_day_name", "demand_name", "dds"]
    if any(c not in df.columns for c in need):
        print(f"[SKIP] Missing columns in DDS {src_path}: {sorted(set(need) - set(df.columns))}")
        return None

    out52 = _split_26_to_52(df, value_col="dds")
    _check_sum_dds(out52)

    dst_path = _mirror_path(src_path)
    _ensure_dir(os.path.dirname(dst_path))
    out52.to_csv(dst_path, index=False)
    print(f"[OK] DDS 52-week: {dst_path}  (rows: {len(out52)})")
    return dst_path

def _process_segfrac_file(src_path: str) -> str | None:
    try:
        df = pd.read_csv(src_path)
    except Exception as e:
        print(f"[SKIP] Failed to read SEGFRAC: {src_path} ({e})")
        return None

    need = ["periods", "season_name", "time_of_day_name", "segfrac"]
    if any(c not in df.columns for c in need):
        print(f"[SKIP] Missing columns in SEGFRAC {src_path}: {sorted(set(need) - set(df.columns))}")
        return None

    out52 = _split_26_to_52(df, value_col="segfrac")
    _check_sum_segfrac(out52)

    dst_path = _mirror_path(src_path)
    _ensure_dir(os.path.dirname(dst_path))
    out52.to_csv(dst_path, index=False)
    print(f"[OK] SEGFRAC 52-week: {dst_path}  (rows: {len(out52)})")
    return dst_path

def _copy_annual_file(src_path: str) -> str | None:
    """Copy annual demand files unchanged to the mirrored tree."""
    dst_path = _mirror_path(src_path)
    _ensure_dir(os.path.dirname(dst_path))
    try:
        shutil.copy2(src_path, dst_path)
        print(f"[OK] ANNUAL copied: {dst_path}")
        return dst_path
    except Exception as e:
        print(f"[SKIP] Failed to copy ANNUAL: {src_path} ({e})")
        return None

def _seasonal_totals(df: pd.DataFrame, period: int, demand_name: str) -> pd.Series:
    """Sum dds across hours for a given period & demand -> seasonal totals (indexed by season_name)."""
    sub = df.copy()
    # normalize season column to int
    sub["season_name"] = _coerce_int(sub["season_name"].astype(str).str.extract(r"(\d+)", expand=False))
    sub["periods"] = _coerce_int(sub["periods"])
    if "demand_name" in sub.columns:
        sub = sub[sub["demand_name"] == demand_name]
    sub = sub[sub["periods"] == period]
    if sub.empty:
        return pd.Series(dtype=float)
    sub["dds"] = pd.to_numeric(sub["dds"], errors="coerce").fillna(0.0)
    seas = sub.groupby("season_name", dropna=False)["dds"].sum().sort_index()
    return seas

def _plot_compare_26_vs_52(src_dds_path: str, dst_dds_path: str) -> None:
    """For each demand_name and for years in COMPARE_YEARS, plot seasonal totals 26 vs 52 (display only)."""
    try:
        src_df = pd.read_csv(src_dds_path)
        dst_df = pd.read_csv(dst_dds_path)
    except Exception as e:
        print(f"[SKIP] compare read failed: {src_dds_path} ({e})")
        return

    if "demand_name" not in src_df.columns:
        print(f"[SKIP] compare: demand_name missing in {src_dds_path}")
        return

    demand_names = sorted(src_df["demand_name"].dropna().astype(str).unique())
    if not demand_names:
        return

    for dn in demand_names:
        for yr in COMPARE_YEARS:
            s26 = _seasonal_totals(src_df, yr, dn)
            s52 = _seasonal_totals(dst_df, yr, dn)
            if s26.empty and s52.empty:
                continue

            fig, axes = plt.subplots(1, 2, figsize=(14, 5), tight_layout=True)
            fig.suptitle(f"Seasonal Load Shape Comparison — Demand='{dn}', Year={yr}", fontsize=12)

            # Left: 26-season
            if not s26.empty:
                axes[0].bar(s26.index.astype(int), s26.values)
                axes[0].set_title("26 seasons")
                axes[0].set_xlim(0.5, 26.5)
                axes[0].set_xticks(range(1, 27, 2))
                axes[0].set_xlabel("Season")
                axes[0].set_ylabel("Seasonal share (Σdds)")
                axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
                axes[0].text(0.02, 0.95, f"sum={s26.sum():.6f}", transform=axes[0].transAxes, va="top")

            # Right: 52-season
            if not s52.empty:
                axes[1].bar(s52.index.astype(int), s52.values)
                axes[1].set_title("52 seasons (split)")
                axes[1].set_xlim(0.5, 52.5)
                axes[1].set_xticks(range(1, 53, 4))
                axes[1].set_xlabel("Season")  # <-- fixed here
                axes[1].set_ylabel("Seasonal share (Σdds)")
                axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
                axes[1].text(0.02, 0.95, f"sum={s52.sum():.6f}", transform=axes[1].transAxes, va="top")

            plt.show()


def main():
    if not os.path.isdir(SRC_ROOT):
        raise SystemExit(f"Source tables folder not found: {SRC_ROOT}")

    _ensure_dir(DST_ROOT)

    # Gather files under SRC_ROOT (new nested structure). Recursive glob keeps it general.
    dds_files     = glob.glob(os.path.join(SRC_ROOT, "**", "*__dds.csv"), recursive=True)
    segfrac_files = glob.glob(os.path.join(SRC_ROOT, "**", "*__segfrac.csv"), recursive=True)
    annual_files  = glob.glob(os.path.join(SRC_ROOT, "**", "*__annual_demand.csv"), recursive=True)

    # 1) Convert DDS & SEGFRAC
    src_to_dst_dds = {}
    for f in sorted(dds_files):
        dst = _process_dds_file(f)
        if dst:
            src_to_dst_dds[f] = dst

    for f in sorted(segfrac_files):
        _process_segfrac_file(f)

    # 2) Copy ANNUAL as-is (to ensure all scenarios exist in mirrored tree)
    for f in sorted(annual_files):
        _copy_annual_file(f)

    # 3) Display comparison plots for each DDS file (per demand_name, for 2025 & 2040)
    for src_dds, dst_dds in src_to_dst_dds.items():
        _plot_compare_26_vs_52(src_dds, dst_dds)

    print("\n[DONE] 52-week tables written under:", DST_ROOT)
    print("      Comparison plots displayed (not saved).")

if __name__ == "__main__":
    main()
