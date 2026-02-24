# -*- coding: utf-8 -*-
"""
Scenario builder: 52-week scenario SQLite from base 20-week DB and tables_52_week demand.
"""

import sys
from pathlib import Path
_repo = Path(__file__).resolve().parent.parent
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))
from config import REPO_ROOT, DATA_BASE, DATA_TABLES_52, OUTPUT_DIR

import sqlite3
import pandas as pd
import shutil
import time

# --- Paths (relative to repo root) ---
# Four scenarios only: BAU HP / High HP (log-norm 90%) × Low DC (Conservative) / High DC (Base_Growth)
SCENARIOS = [
    "Conservative__BAU_LINEAR",      # BAU HP - Low Data Center (Conservative)
    "Conservative__HIGH_LOGNORM",     # High HP (log-norm 90%) - Low Data Center (Conservative)
    "Base_Growth__BAU_LINEAR",        # BAU HP - High Data Center
    "Base_Growth__HIGH_LOGNORM",      # High HP (log-norm 90%) - High Data Center
]

SRC_DB_52W = DATA_BASE / "current_policies_52_week_retire_lowGas_no_output.sqlite"
BASE_DB_20W = DATA_BASE / "current_policies_20_week.sqlite"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set per-scenario in main(); initial values for Conservative__BAU_LINEAR (used by helpers at import)
SCENARIO = SCENARIOS[0]
BASE_52W = DATA_TABLES_52 / SCENARIO
TARGET_DB = OUTPUT_DIR / f"52_week_{SCENARIO}_with_Constraints_2025.sqlite"
CHECKPOINT_DB = TARGET_DB.with_name(TARGET_DB.stem + "_pretrim.sqlite")


def get_input_paths(scenario_name):
    """Return INPUT_PATHS for the given scenario (Conservative/Base_Growth × BAU_LINEAR/HIGH_LOGNORM)."""
    dc_part, hp_part = scenario_name.split("__", 1)
    dc_suffix = "Conservative" if dc_part == "Conservative" else "Base_Growth"
    if hp_part == "BAU_LINEAR":
        res_hp, com_hp, gas_hp = "res_hp_bau_40_linear", "com_hp_bau_40_linear", "hp_bau_40_linear"
    else:
        res_hp, com_hp, gas_hp = "res_hp_high_90_lognorm", "com_hp_high_90_lognorm", "hp_high_90_lognorm"
    base_52w = DATA_TABLES_52 / scenario_name
    return {
        "res": {
            "annual":  base_52w / "res" / f"RES__{res_hp}__annual_demand.csv",
            "dds":     base_52w / "res" / f"RES__{res_hp}__dds.csv",
            "segfrac": base_52w / "res" / f"RES__{res_hp}__segfrac.csv",
        },
        "com": {
            "annual":  base_52w / "com" / f"COM__{com_hp}__annual_demand.csv",
            "dds":     base_52w / "com" / f"COM__{com_hp}__dds.csv",
            "segfrac": base_52w / "com" / f"COM__{com_hp}__segfrac.csv",
        },
        "ind": {
            "annual":  base_52w / "ind" / "IND__IND__annual_demand.csv",
            "dds":     base_52w / "ind" / "IND__IND__dds.csv",
            "segfrac": base_52w / "ind" / "IND__IND__segfrac.csv",
        },
        "ev": {
            "annual":  base_52w / "ev" / "EV__EV__annual_demand.csv",
            "dds":     base_52w / "ev" / "EV__EV__dds.csv",
            "segfrac": base_52w / "ev" / "EV__EV__segfrac.csv",
        },
        "dc": {
            "annual":  base_52w / "dc" / f"DOMZONE__{dc_suffix}__annual_demand.csv",
            "dds":     base_52w / "dc" / f"DOMZONE__{dc_suffix}__dds.csv",
            "segfrac": base_52w / "dc" / f"DOMZONE__{dc_suffix}__segfrac.csv",
        },
        "gas_com": {
            "annual":  base_52w / "gas" / f"GAS__COM__{gas_hp}__annual_demand.csv",
            "dds":     base_52w / "gas" / f"GAS__COM__{gas_hp}__dds.csv",
            "segfrac": base_52w / "gas" / f"GAS__COM__{gas_hp}__segfrac.csv",
        },
        "gas_res": {
            "annual":  base_52w / "gas" / f"GAS__RES__{gas_hp}__annual_demand.csv",
            "dds":     base_52w / "gas" / f"GAS__RES__{gas_hp}__dds.csv",
            "segfrac": base_52w / "gas" / f"GAS__RES__{gas_hp}__segfrac.csv",
        },
    }


INPUT_PATHS = get_input_paths(SCENARIO)

REGION = "PJMD"
PERIODISH_COLUMN_NAMES = {"period", "periods", "t_period", "t_periods", "year", "years", "vintage"}

# ---------- File utilities ----------
def copy_db(base: Path, target: Path):
    if target.exists():
        print(f"removed old copy: {target}")
        target.unlink()
    shutil.copy2(base, target)
    print(f"created working copy: {target}")
    return target

def load_csv(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"input file not found: {p}")
    if p.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(p)
    return pd.read_csv(p)

# ---------- Helpers ----------
def table_exists(con, name: str) -> bool:
    if "." in name:
        schema, tbl = name.split(".", 1)
        cur = con.execute(f"SELECT 1 FROM {schema}.sqlite_master WHERE type='table' AND name=?;", (tbl,))
    else:
        cur = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?;", (name,))
    return cur.fetchone() is not None

def ensure_labels_dpe(con):
    if not table_exists(con, "commodity_labels"):
        raise RuntimeError("commodity_labels table is missing; cannot satisfy FK for commodities(flag).")
    con.executemany("INSERT OR IGNORE INTO commodity_labels (comm_labels) VALUES (?);", [('d',), ('p',), ('e',)])
    labels = [r[0] for r in con.execute("SELECT comm_labels FROM commodity_labels ORDER BY comm_labels;").fetchall()]
    print(f"commodity_labels now has: {labels}")

def ensure_commodity(con, comm_name: str):
    if con.execute("SELECT 1 FROM commodities WHERE comm_name = ?;", (comm_name,)).fetchone():
        return
    con.execute("""
        INSERT INTO commodities (comm_name, flag, comm_desc)
        VALUES (?, 'd', '');
    """, (comm_name,))

def ensure_commodity_with_flag(con, comm_name: str, flag: str):
    if con.execute("SELECT 1 FROM commodities WHERE comm_name = ?;", (comm_name,)).fetchone():
        return
    con.execute("""
        INSERT INTO commodities (comm_name, flag, comm_desc)
        VALUES (?, ?, '');
    """, (comm_name, flag))


def ensure_time_period_entry(con, period: int, flag: str = "f", template_period: int = 2027):
    row = con.execute("SELECT flag FROM time_periods WHERE CAST(t_periods AS INTEGER)=?;", (period,)).fetchone()
    if row:
        if flag and row[0] != flag:
            con.execute("UPDATE time_periods SET flag=? WHERE CAST(t_periods AS INTEGER)=?;", (flag, period))
            print(f"time_periods: updated {period} flag -> {flag}")
        return

    inserted = duplicate_rows_with_periodish_cols(
        con,
        "time_periods",
        src=template_period,
        dst=period,
        columns_override=["t_periods"]
    )
    if not inserted:
        raise RuntimeError(f"template period {template_period} not found in time_periods; cannot create {period}")
    if flag is not None:
        con.execute("UPDATE time_periods SET flag=? WHERE CAST(t_periods AS INTEGER)=?;", (flag, period))
    print(f"time_periods: inserted {period} with flag={flag}")


def _value_equals_period(value, target: int) -> bool:
    if value is None:
        return False
    if isinstance(value, int):
        return value == target
    try:
        return int(float(str(value).strip())) == int(target)
    except (TypeError, ValueError):
        return False


def duplicate_rows_with_periodish_cols(con, table: str, src: int = 2027, dst: int = 2025, columns_override=None):
    """
    Duplicate rows in `table` where any period-like column equals `src`,
    writing a copy with those columns set to `dst`.
    """
    if not table_exists(con, table):
        return 0
    cols_info = con.execute(f"PRAGMA table_info({table});").fetchall()
    if not cols_info:
        return 0
    cols = [c[1] for c in cols_info]
    if columns_override:
        period_cols = [col for col in columns_override if col in cols]
    else:
        period_cols = [col for col in cols if col.lower() in PERIODISH_COLUMN_NAMES]
    if not period_cols:
        return 0
    cond = " OR ".join([f"CAST({col} AS INTEGER) = ?" for col in period_cols])
    sql = f"SELECT {', '.join(cols)} FROM {table} WHERE {cond};"
    params = [int(src)] * len(period_cols)
    rows = con.execute(sql, params).fetchall()
    if not rows:
        return 0
    col_index = {col: idx for idx, col in enumerate(cols)}
    new_rows = []
    for row in rows:
        row_list = list(row)
        touched = False
        for col in period_cols:
            idx = col_index[col]
            if _value_equals_period(row_list[idx], src):
                row_list[idx] = dst
                touched = True
        if touched:
            new_rows.append(tuple(row_list))
    if not new_rows:
        return 0
    placeholders = ", ".join(["?"] * len(cols))
    con.executemany(
        f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({placeholders});",
        new_rows
    )
    print(f"[COPY {table}] inserted {len(new_rows)} row(s) for {dst} from {src}")
    return len(new_rows)


def copy_min_max_tables(con, src: int = 2027, dst: int = 2025):
    rows = con.execute("""
        SELECT name FROM sqlite_master
        WHERE type='table' AND (UPPER(name) LIKE 'MIN%' OR UPPER(name) LIKE 'MAX%');
    """).fetchall()
    for (table,) in rows:
        if table.lower().startswith("sqlite_"):
            continue
        duplicate_rows_with_periodish_cols(con, table, src, dst)


def ensure_all_52_weeks_for_period(con, period: int):
    """
    Ensure all 52 weeks (p1 through p52) exist in time_seasons_per_period for the given period.
    """
    # Try both possible table names
    table_name = None
    if table_exists(con, "time_seasons_per_period"):
        table_name = "time_seasons_per_period"
    elif table_exists(con, "time_season_per_period"):
        table_name = "time_season_per_period"
    
    if not table_name:
        return
    
    # Get existing seasons for this period
    existing = {r[0] for r in con.execute(
        f"SELECT season_name FROM {table_name} WHERE CAST(periods AS INTEGER) = ?;", 
        (period,)
    ).fetchall()}
    
    # Check what's missing
    needed = [f"p{i}" for i in range(1, 53)]
    missing = [s for s in needed if s not in existing]
    
    if missing:
        print(f"[{table_name.upper()}] Adding {len(missing)} missing weeks for period {period}")
        for season in missing:
            con.execute(
                f"INSERT OR IGNORE INTO {table_name} (periods, season_name) VALUES (?, ?);",
                (period, season)
            )


def ensure_all_52_weeks_for_all_periods(con):
    """
    Ensure all 52 weeks exist for ALL periods in time_seasons_per_period.
    This should be called after transplanting to fill in any missing weeks.
    """
    # Get all periods from time_periods
    periods = [r[0] for r in con.execute("SELECT t_periods FROM time_periods ORDER BY t_periods;").fetchall()]
    
    if not periods:
        return
    
    print(f"[TIME_SEASONS_PER_PERIOD] Ensuring all 52 weeks exist for {len(periods)} periods")
    for period in periods:
        ensure_all_52_weeks_for_period(con, int(period))


def update_myopic_base_year(con, new_year: int = 2025):
    """
    Update the myopicBaseYear table to use the specified year.
    """
    if not table_exists(con, "MyopicBaseYear") and not table_exists(con, "myopicBaseYear"):
        return
    
    # Try both possible capitalizations
    table_name = "MyopicBaseYear" if table_exists(con, "MyopicBaseYear") else "myopicBaseYear"
    
    # Update or insert the year
    con.execute(f"DELETE FROM {table_name};")
    con.execute(f"INSERT INTO {table_name} (year) VALUES (?);", (new_year,))
    print(f"[{table_name}] Set base year to {new_year}")


def seed_2025_period_defaults(con, src: int = 2027, dst: int = 2025):
    """
    Ensure 2025 exists in time_periods and seed all required tables by copying 2027 rows.
    """
    # Temporarily disable FK for all 2025 seeding operations
    original_fk = con.execute("PRAGMA foreign_keys;").fetchone()[0]
    con.execute("PRAGMA foreign_keys = OFF;")
    try:
        ensure_time_period_entry(con, dst, "f")
        candidate_tables = [
            "time_seasons_per_period",
            "time_season_per_period",   # fallback name if present
            "SegFrac",
            "DemandSpecificDistribution",
            "DemandSpecific_Distribution",
            "Demand",
            "CostFixed",
            "CostVariable",
            "CostInvest",
            "CapacityFactorTech",
            "Efficiency",
            "EmissionLimit",
            "CapacityCredit",
            "DiscountRate",
        ]
        for table in candidate_tables:
            duplicate_rows_with_periodish_cols(con, table, src, dst)
        copy_min_max_tables(con, src, dst)
        
        # Update myopicBaseYear to 2025
        update_myopic_base_year(con, dst)
        
        # Note: No need to call ensure_all_52_weeks_for_period here because
        # ensure_all_52_weeks_for_all_periods was already called after transplant,
        # so 2027 already has all 52 weeks and they get copied to 2025
    finally:
        con.execute(f"PRAGMA foreign_keys = {original_fk};")


def get_target_periods(con):
    return [r[0] for r in con.execute("SELECT t_periods FROM time_periods ORDER BY t_periods;").fetchall()]

def get_valid_seasons(con):
    return {r[0] for r in con.execute("SELECT t_season FROM time_season;").fetchall()}

def get_valid_tod(con):
    if not table_exists(con, "time_of_day"):
        return set()
    return {str(r[0]) for r in con.execute("SELECT t_day FROM time_of_day;").fetchall()}

def normalize_dds_seasons(con, df_dds: pd.DataFrame) -> pd.DataFrame:
    def to_p(s):
        s0 = str(s).strip().lower()
        if s0.startswith('p'):
            s0 = s0[1:]
        return f"p{int(s0)}" if s0.isdigit() else str(s).strip()
    df = df_dds.copy()
    df["season_name"] = df["season_name"].apply(to_p)
    def tod_to_str(x):
        try:
            return str(int(float(x)))
        except Exception:
            return str(x).strip()
    df["time_of_day_name"] = df["time_of_day_name"].apply(tod_to_str)
    valid_seasons = {r[0] for r in con.execute("SELECT t_season FROM time_season;").fetchall()}
    bad_seasons = sorted(set(df["season_name"]) - valid_seasons)
    if bad_seasons:
        raise ValueError(f"season_name values not in time_season: {bad_seasons[:10]} ... (total {len(bad_seasons)})")
    valid_tod = get_valid_tod(con)
    if valid_tod:
        bad_tod = sorted(set(df["time_of_day_name"]) - valid_tod)
        if bad_tod:
            raise ValueError(f"time_of_day_name values not in time_of_day: {bad_tod[:10]} ... (total {len(bad_tod)})")
    return df

# ----- Interpolation helpers -----
def interpolate_annual_to_db_periods(df_ann: pd.DataFrame, target_periods):
    df = df_ann.copy()
    df["periods"] = df["periods"].astype(int)
    pmin, pmax = int(df["periods"].min()), int(df["periods"].max())
    tgt = [p for p in target_periods if pmin <= p <= pmax]
    if not tgt:
        raise ValueError("No database periods fall inside the CSV period range for annual demand.")
    pieces = []
    for comm, g in df.groupby("demand_comm", sort=False):
        series = g.set_index("periods")["demand"].sort_index()
        out = series.reindex(tgt).interpolate(method="index").ffill().bfill()

        # --- unit normalize to MWh ---
        src_unit = g["demand_units"].iloc[0].strip()
        vals = out.values.astype(float)
        if src_unit.lower() == "kwh":
            vals = vals / 1000.0
        elif src_unit.lower() == "gwh":
            vals = vals * 1000.0

        part = pd.DataFrame({
            "periods": out.index.astype(int),
            "demand_comm": comm,
            "demand": vals,
            "demand_units": "MWh"
        })
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


def interpolate_dds_to_db_periods(df_dds_norm: pd.DataFrame, target_periods):
    df = df_dds_norm.copy()
    df["periods"] = df["periods"].astype(int)
    pmin, pmax = int(df["periods"].min()), int(df["periods"].max())
    tgt = [p for p in target_periods if pmin <= p <= pmax]
    if not tgt:
        raise ValueError("No database periods fall inside the CSV period range for DDS.")
    pieces = []
    keys = ["demand_name", "season_name", "time_of_day_name"]
    for key_vals, g in df.groupby(keys, sort=False):
        series = g.set_index("periods")["dds"].sort_index()
        out = series.reindex(tgt).interpolate(method="index").ffill().bfill()
        part = pd.DataFrame({
            "periods": out.index.astype(int),
            "demand_name": key_vals[0],
            "season_name": key_vals[1],
            "time_of_day_name": key_vals[2],
            "dds": out.values
        })
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)

# ---------- Upserts ----------
def upsert_demand(con, df, region):
    tuples = [
        (region, int(r["periods"]), r["demand_comm"], float(r["demand"]), r["demand_units"], "updated_interp_to_db_periods")
        for _, r in df.iterrows()
    ]
    con.executemany("""
        INSERT OR REPLACE INTO Demand
        (regions, periods, demand_comm, demand, demand_units, demand_notes)
        VALUES (?, ?, ?, ?, ?, ?);
    """, tuples)

def upsert_dds(con, df, region):
    tuples = [
        (region, int(r["periods"]), r["season_name"], r["time_of_day_name"], r["demand_name"], float(r["dds"]))
        for _, r in df.iterrows()
    ]
    con.executemany("""
        INSERT OR REPLACE INTO DemandSpecificDistribution
        (regions, periods, season_name, time_of_day_name, demand_name, dds)
        VALUES (?, ?, ?, ?, ?, ?);
    """, tuples)

# ---------- Tech/labels and Efficiency wiring ----------
def ensure_sector_labels(con):
    # values you provided
    wanted = [('distribution',), ('dummy',), ('electricity',), ('import',), ('transmission',)]
    con.executemany("INSERT OR IGNORE INTO sector_labels (sector) VALUES (?);", wanted)

def ensure_technology_labels(con):
    wanted = [('p',), ('ps',)]
    con.executemany("INSERT OR IGNORE INTO technology_labels (tech_labels) VALUES (?);", wanted)

def ensure_technology(con, tech: str, flag: str, sector: str):
    if con.execute("SELECT 1 FROM technologies WHERE tech = ?;", (tech,)).fetchone():
        return
    con.execute("""
        INSERT OR IGNORE INTO technologies (tech, flag, sector)
        VALUES (?, ?, ?);
    """, (tech, flag, sector))

def wire_electricity_demands_via_distribution(con, region: str):
    """
    For every DEMAND_ELC* commodity, create Efficiency rows:
      (region, 'electricity_distribution', 'elec_distribution', vintage, demand_comm, 1.0)
    for all vintage in time_periods.
    """
    ensure_sector_labels(con)
    ensure_technology_labels(con)
    ensure_technology(con, "elec_distribution", "p", "distribution")
    # ensure input commodity exists
    ensure_commodity_with_flag(con, "electricity_distribution", "p")

    vintage = [r[0] for r in con.execute("SELECT t_periods FROM time_periods;").fetchall()]
    demand_names = [r[0] for r in con.execute(
        "SELECT DISTINCT demand_comm FROM Demand WHERE regions=? AND demand_comm LIKE 'DEMAND_ELC%';",
        (region,)
    ).fetchall()]
    if not demand_names:
        demand_names = [r[0] for r in con.execute(
            "SELECT comm_name FROM commodities WHERE comm_name LIKE 'DEMAND_ELC%';"
        ).fetchall()]

    rows = []
    for d in demand_names:
        for v in vintage:
            rows.append((region, 'electricity_distribution', 'elec_distribution', int(v), d, 1.0))

    if rows:
        con.executemany("""
            INSERT OR REPLACE INTO Efficiency
                (regions, input_comm, tech, vintage, output_comm, efficiency)
            VALUES (?, ?, ?, ?, ?, ?);
        """, rows)
    print(f"Efficiency: linked electricity_distribution -> elec_distribution -> {len(demand_names)} demand nodes across {len(vintage)} vintage.")


def insert_ng_efficiency_rows(con):
    """Insert the exact natural-gas Efficiency rows you supplied."""
    rows = [
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_natural_gas_fired_combined_cycle_1",2000,"electricity",0.48308084383406),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_natural_gas_fired_combined_cycle_2",2000,"electricity",0.43609406952965),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_natural_gas_fired_combustion_turbine_1",2000,"electricity",0.28506976355585),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_natural_gas_fired_combustion_turbine_2",2000,"electricity",0.35320910973085),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_natural_gas_fired_combustion_turbine_3",2000,"electricity",0.32638224603023),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_natural_gas_internal_combustion_engine_1",2000,"electricity",0.41813725490196),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_natural_gas_steam_turbine_1",2000,"electricity",0.37046688382193),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_hframe_cc_moderate_0",2027,"electricity",0.55362648061009),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_fframe_ct_moderate_0",2027,"electricity",0.3511371822579),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_hframe_cc_moderate_0",2030,"electricity",0.55651606589463),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_fframe_ct_moderate_0",2030,"electricity",0.3511371822579),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_hframe_cc_moderate_0",2035,"electricity",0.55989497866754),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_fframe_ct_moderate_0",2035,"electricity",0.3511371822579),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_hframe_cc_moderate_0",2040,"electricity",0.56164609053498),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_fframe_ct_moderate_0",2040,"electricity",0.3511371822579),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_hframe_cc_moderate_0",2045,"electricity",0.56164609053498),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_fframe_ct_moderate_0",2045,"electricity",0.3511371822579),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_hframe_cc_moderate_0",2050,"electricity",0.56164609053498),
        ("PJMD","south_atlantic_reference_naturalgas","PJMD_naturalgas_fframe_ct_moderate_0",2050,"electricity",0.3511371822579),
    ]
    con.executemany("""
        INSERT OR REPLACE INTO Efficiency
            (regions, input_comm, tech, vintage, output_comm, efficiency)
        VALUES (?, ?, ?, ?, ?, ?);
    """, rows)
    print(f"Efficiency: inserted {len(rows)} natural-gas technology rows.")

# ---------- Sector processing ----------
def process_sector(con, sector, paths, region):
    print(f"\nprocessing sector: {sector}")
    df_ann_raw = load_csv(paths["annual"])
    df_dds_raw = load_csv(paths["dds"])
    df_seg = load_csv(paths["segfrac"])  # not used (SegFrac transplanted)

    print(f"  annual rows (raw): {len(df_ann_raw)}")
    print(f"  dds rows (raw): {len(df_dds_raw)}")
    print(f"  segfrac rows: {len(df_seg)}")

    df_dds_norm = normalize_dds_seasons(con, df_dds_raw)

    db_periods = get_target_periods(con)
    df_ann = interpolate_annual_to_db_periods(df_ann_raw, db_periods)
    df_dds = interpolate_dds_to_db_periods(df_dds_norm, db_periods)

    print(f"  annual rows (interpolated to DB periods): {len(df_ann)} "
          f"[years={sorted(df_ann['periods'].unique().tolist())}]")
    print(f"  dds rows (interpolated to DB periods): {len(df_dds)} "
          f"[years={sorted(df_dds['periods'].unique().tolist())}]")

    all_comms = pd.unique(pd.concat([df_ann["demand_comm"], df_dds["demand_name"]], ignore_index=True))
    for comm in all_comms:
        ensure_commodity(con, comm)

    upsert_demand(con, df_ann, region)
    upsert_dds(con, df_dds, region)
    con.commit()
    print(f"sector {sector} updated")

def normalize_time_season_names(con):
    """
    Normalize season names in time_season table to remove leading zeros.
    Converts p01 -> p1, p02 -> p2, etc.
    """
    if not table_exists(con, "time_season"):
        return
    
    # Get all season names
    seasons = con.execute("SELECT DISTINCT t_season FROM time_season;").fetchall()
    updates = []
    
    for (old_name,) in seasons:
        old_str = str(old_name).strip().lower()
        if old_str.startswith('p') and len(old_str) > 2:
            # Extract number part
            num_part = old_str[1:]
            if num_part.isdigit():
                # Convert to int and back to remove leading zeros
                new_name = f"p{int(num_part)}"
                if new_name != old_name:
                    updates.append((old_name, new_name))
    
    if updates:
        print(f"[TIME_SEASON] Normalizing {len(updates)} season names (removing leading zeros)")
        for old_name, new_name in updates:
            con.execute("UPDATE time_season SET t_season = ? WHERE t_season = ?;", (new_name, old_name))
            # Also update references in other tables
            for table in ["time_seasons_per_period", "time_season_per_period", "SegFrac", 
                          "DemandSpecificDistribution", "DemandSpecific_Distribution", "CapacityFactorTech"]:
                if table_exists(con, table):
                    try:
                        con.execute(f"UPDATE {table} SET season_name = ? WHERE season_name = ?;", (new_name, old_name))
                    except Exception:
                        pass  # Column might not exist in this table


def ensure_all_52_weeks_in_time_season(con):
    """
    Ensure all 52 weeks (p1 through p52) exist in time_season table.
    If any are missing, insert them.
    """
    if not table_exists(con, "time_season"):
        return
    
    # Get existing seasons
    existing = {r[0] for r in con.execute("SELECT t_season FROM time_season;").fetchall()}
    
    # Check what's missing
    needed = [f"p{i}" for i in range(1, 53)]
    missing = [s for s in needed if s not in existing]
    
    if missing:
        print(f"[TIME_SEASON] Adding {len(missing)} missing weeks to time_season: {missing[:10]}{'...' if len(missing) > 10 else ''}")
        # Insert missing seasons - use INSERT OR IGNORE to be safe
        for season in missing:
            con.execute("INSERT OR IGNORE INTO time_season (t_season) VALUES (?);", (season,))
    else:
        print(f"[TIME_SEASON] All 52 weeks already present in time_season")

# ---------- Transplant 52w weekly tables into 20w base ----------
def transplant_intra_year_tables(con_target, src_db_path: Path):
    original_fk = con_target.execute("PRAGMA foreign_keys;").fetchone()[0]
    con_target.execute("PRAGMA foreign_keys = OFF;")
    orig_journal = con_target.execute("PRAGMA journal_mode;").fetchone()[0]
    con_target.execute("PRAGMA journal_mode = MEMORY;")
    orig_sync = con_target.execute("PRAGMA synchronous;").fetchone()[0]
    con_target.execute("PRAGMA synchronous = OFF;")
    con_target.execute("PRAGMA temp_store = MEMORY;")
    con_target.execute("PRAGMA cache_size = -200000;")
    con_target.execute("ATTACH DATABASE ? AS src;", (str(src_db_path),))

    src_dds = "DemandSpecificDistribution"
    if table_exists(con_target, "src.DemandSpecific_Distribution"):
        src_dds = "DemandSpecific_Distribution"
    dest_dds = "DemandSpecificDistribution"
    if table_exists(con_target, "DemandSpecific_Distribution"):
        dest_dds = "DemandSpecific_Distribution"

    con_target.execute("BEGIN;")
    if table_exists(con_target, "src.time_season") and table_exists(con_target, "time_season"):
        con_target.execute("DELETE FROM time_season;")
        con_target.execute("INSERT INTO time_season SELECT * FROM src.time_season;")
        print("transplanted: time_season")
    if table_exists(con_target, "src.time_seasons_per_period") and table_exists(con_target, "time_seasons_per_period"):
        con_target.execute("DELETE FROM time_seasons_per_period;")
        con_target.execute("INSERT INTO time_seasons_per_period SELECT * FROM src.time_seasons_per_period;")
        print("transplanted: time_seasons_per_period -> time_seasons_per_period")
    if table_exists(con_target, "src.SegFrac") and table_exists(con_target, "SegFrac"):
        con_target.execute("DELETE FROM SegFrac;")
        con_target.execute("INSERT INTO SegFrac SELECT * FROM src.SegFrac;")
        print("transplanted: SegFrac")
    if table_exists(con_target, f"src.{src_dds}") and table_exists(con_target, dest_dds):
        con_target.execute(f"DELETE FROM {dest_dds};")
        con_target.execute(f"INSERT INTO {dest_dds} SELECT * FROM src.{src_dds};")
        print(f"transplanted: {src_dds} -> {dest_dds}")
    if table_exists(con_target, "src.CapacityFactorTech") and table_exists(con_target, "CapacityFactorTech"):
        src_count = con_target.execute("SELECT COUNT(1) FROM src.CapacityFactorTech;").fetchone()[0]
        periods = [row[0] for row in con_target.execute("SELECT t_periods FROM time_periods ORDER BY t_periods;")]
        print(f"CapacityFactorTech: source rows={src_count}, periods={len(periods)}, expected inserts≈{src_count * len(periods):,}")
        con_target.execute("DELETE FROM CapacityFactorTech;")
        t0 = time.time()
        for i, p in enumerate(periods, 1):
            con_target.execute("""
                INSERT INTO CapacityFactorTech (regions, periods, season_name, time_of_day_name, tech, cf_tech)
                SELECT s.regions, ? AS periods, s.season_name, s.time_of_day_name, s.tech, s.cf_tech
                FROM src.CapacityFactorTech AS s;
            """, (p,))
            if i % 2 == 0 or i == len(periods):
                dt = time.time() - t0
                print(f"  inserted for {i}/{len(periods)} periods ({dt:.1f}s elapsed)")
        print("transplanted: CapacityFactorTech (expanded across target periods)")
    con_target.execute("COMMIT;")
    con_target.execute("DETACH DATABASE src;")
    con_target.execute(f"PRAGMA journal_mode = {orig_journal};")
    con_target.execute(f"PRAGMA synchronous = {orig_sync};")
    con_target.execute(f"PRAGMA foreign_keys = {original_fk};")
    
    # Normalize time_season to remove leading zeros (p01 -> p1, p02 -> p2, etc.)
    normalize_time_season_names(con_target)
    
    # Ensure all 52 weeks exist in time_season
    ensure_all_52_weeks_in_time_season(con_target)
    
    # Ensure all periods have all 52 weeks in time_seasons_per_period
    ensure_all_52_weeks_for_all_periods(con_target)
    
    con_target.commit()

def trim_everything_after(con, cutoff=2040):
    """
    FK-safe global trim of rows with period/vintage/year > cutoff.

    Strategy improvements:
      1) Build the FK graph once (child -> parent).
      2) For each table, BEFORE deleting from a parent, delete from all of its children
         using an EXISTS join to the parent WHERE parent's period-like column > cutoff.
      3) Still delete rows directly from each table using its own period-like columns.
      4) Delete from time_periods last.
      5) On any IntegrityError, run PRAGMA foreign_key_check and print the first few offenders.
    """
    print(f"\n[TRIM] Removing rows beyond {cutoff} across the DB")
    con.execute("PRAGMA foreign_keys = ON;")

    # 0) discover all user tables
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
    ).fetchall()]
    table_set = set(tables)

    # 1) build FK graph and map details
    #    PRAGMA foreign_key_list(tbl): id,seq,table,from,to,on_update,on_delete,match
    edges = []                       # (child -> parent)
    fk_map = {}                      # child -> list of (parent, from_col, to_col)
    parents_of = {t: set() for t in tables}
    children_of = {t: set() for t in tables}
    for child in tables:
        try:
            fks = list(con.execute(f"PRAGMA foreign_key_list({child});").fetchall())
        except sqlite3.OperationalError:
            fks = []
        for (_, _, parent, from_col, to_col, *_rest) in fks:
            if parent in table_set:
                edges.append((child, parent))
                fk_map.setdefault(child, []).append((parent, from_col, to_col))
                parents_of[child].add(parent)
                children_of[parent].add(child)

    # 2) topo order (children before parents) using Kahn
    no_parent = [t for t in tables if not parents_of[t]]
    deletion_order = []
    while no_parent:
        n = no_parent.pop()
        deletion_order.append(n)
        for ch in list(children_of[n]):
            parents_of[ch].discard(n)
            if not parents_of[ch]:
                no_parent.append(ch)
        children_of[n].clear()
    # Append leftovers if any cycles/views exist
    for t in tables:
        if t not in deletion_order:
            deletion_order.append(t)

    # 3) helper: find "period-like" columns in a table
    periodish_names = {"period", "periods", "t_period", "t_periods", "vintage", "year", "years"}
    def periodish_cols(table):
        try:
            cols = con.execute(f"PRAGMA table_info({table});").fetchall()
        except sqlite3.OperationalError:
            return []
        out = []
        for _cid, name, _ctype, *_rest in cols:
            if name.lower() in periodish_names:
                out.append(name)
        return out

    # 4) we’ll try to use *parent’s* own period-ish column for FK-join cleanup
    parent_period_col = {}
    for t in tables:
        cols = periodish_cols(t)
        parent_period_col[t] = cols[0] if cols else None

    # 5) trimming pass
    con.execute("BEGIN;")
    try:
        touched_tables = set()

        for parent in deletion_order:
            # (A) Clean all children that reference this parent, by joining to parent's
            #     period-like column > cutoff. This catches children that lack their own period columns.
            pcol = parent_period_col.get(parent)
            if pcol:
                for child in [c for c in tables if parent in [p for (p, *_x) in fk_map.get(c, [])]]:
                    # child may have multiple FKs to same parent; do each mapping
                    for (pname, from_col, to_col) in fk_map.get(child, []):
                        if pname != parent:
                            continue
                        # DELETE child WHERE EXISTS (SELECT 1 FROM parent WHERE parent.to_col = child.from_col AND CAST(parent.pcol AS INTEGER) > cutoff)
                        q = f"""
                            DELETE FROM {child}
                             WHERE EXISTS (
                               SELECT 1 FROM {parent} AS p
                               WHERE p.{to_col} = {child}.{from_col}
                                 AND CAST(p.{pcol} AS INTEGER) > ?
                             );
                        """
                        cur = con.execute(q, (cutoff,))
                        if cur.rowcount:
                            print(f"  [child<-parent] deleted {cur.rowcount} from {child} via {parent}.{pcol}")

            # (B) Delete rows from this parent using its own period-ish columns (if any)
            cols = periodish_cols(parent)
            if cols:
                total_deleted = 0
                for col in cols:
                    try:
                        print(f"  [table] deleting from {parent}.{col}> {cutoff} ...", end="")
                        cur = con.execute(f"DELETE FROM {parent} WHERE CAST({col} AS INTEGER) > ?;", (cutoff,))
                        n = (cur.rowcount or 0)
                        total_deleted += n
                        print(f" {n} rows")
                    except sqlite3.IntegrityError as ie:
                        print(" FK FAIL")
                        # Diagnose immediately
                        print("  [FKCHECK] foreign_key_check results (first 10):")
                        rows = con.execute("PRAGMA foreign_key_check;").fetchmany(10)
                        for r in rows:
                            # (table, rowid, parent, fkid)
                            print("   ", r)
                        raise
                    except sqlite3.OperationalError as oe:
                        print(f"  [SKIP] {parent}.{col}: {oe}")
                if total_deleted:
                    print(f"  deleted {total_deleted:>8} rows from {parent}")

        # (C) time_periods last
        try:
            cur = con.execute("DELETE FROM time_periods WHERE CAST(t_periods AS INTEGER) > ?;", (cutoff,))
            print(f"  deleted {cur.rowcount or 0:>8} rows from time_periods")
        except sqlite3.IntegrityError:
            print("  [FKFAIL] While pruning time_periods. Running PRAGMA foreign_key_check...")
            rows = con.execute("PRAGMA foreign_key_check;").fetchmany(20)
            for r in rows:
                print("   ", r)
            raise

        con.commit()
        print("[TRIM] Done.")
    except Exception as e:
        con.rollback()
        print("[TRIM][ERROR] rolled back:", e)
        raise

# ---------- Subtransmission helpers ----------
def ensure_subtransmission_tech(con):
    """Ensure sector/labels exist and create elec_subtransmission tech."""
    ensure_sector_labels(con)        # already defines 'transmission'
    ensure_technology_labels(con)    # 'p', 'ps'
    # Use sector 'transmission' so it sits "before" distribution by semantics
    ensure_technology(con, "elec_subtransmission", "p", "transmission")

def wire_subtransmission_core(con, region: str, eff=0.95):
    """
    Subtransmission maps bulk 'electricity' to 'electricity_distribution' @ eff.
    """
    ensure_subtransmission_tech(con)
    # ensure the output commodity exists with flag 'p'
    ensure_commodity_with_flag(con, "electricity_distribution", "p")

    vintages = [r[0] for r in con.execute("SELECT t_periods FROM time_periods;").fetchall()]
    rows = [(region, "electricity", "elec_subtransmission", int(v), "electricity_distribution", float(eff))
            for v in vintages]
    con.executemany("""
        INSERT OR REPLACE INTO Efficiency
            (regions, input_comm, tech, vintage, output_comm, efficiency)
        VALUES (?, ?, ?, ?, ?, ?);
    """, rows)
    print(f"Efficiency: wired electricity -> elec_subtransmission -> electricity_distribution @ {eff} across {len(vintages)} vintage.")


def _duplicate_with_modified_tech(con, table: str, from_tech: str, to_tech: str, tech_col: str = "tech"):
    """
    Generic: duplicate rows in `table` where tech=from_tech, but with tech set to to_tech.
    INSERT OR IGNORE to respect existing PK/FKs. Does nothing if table/column missing.
    """
    # Check table exists
    try:
        cols_info = con.execute(f"PRAGMA table_info({table});").fetchall()
    except sqlite3.OperationalError:
        return 0

    if not cols_info or tech_col not in [c[1] for c in cols_info]:
        return 0

    cols = [c[1] for c in cols_info]
    sel_exprs = [f"'{to_tech}' AS {tech_col}" if c == tech_col else c for c in cols]
    col_csv = ", ".join(cols)
    sel_csv = ", ".join(sel_exprs)

    sql = f"""
        INSERT OR IGNORE INTO {table} ({col_csv})
        SELECT {sel_csv}
        FROM {table}
        WHERE {tech_col} = ?;
    """
    cur = con.execute(sql, (from_tech,))
    return cur.rowcount or 0

def clone_distribution_capacity_to_subtransmission(con):
    """
    Make elec_subtransmission have capacity 'as large as distribution' by cloning
    from elec_distribution wherever available. We only touch ExistingCapacity if present.
    """
    ensure_subtransmission_tech(con)
    total = 0
    # ExistingCapacity is the natural place for this; if it doesn't exist, we silently skip.
    total += _duplicate_with_modified_tech(con, "ExistingCapacity", "elec_distribution", "elec_subtransmission", tech_col="tech")
    if total:
        print(f"ExistingCapacity: cloned {total} rows from elec_distribution -> elec_subtransmission")
    else:
        print("ExistingCapacity: no rows cloned (table/tech may be absent or already cloned)")

def detect_dc_demand_names(con, region: str):
    """
    Detect data center demand nodes in PJMD.
    Heuristics: Demand rows for region whose demand_comm contains
    any of ['DC','DATA','CENTER'] (case-insensitive).
    Falls back to commodities if Demand is empty.
    """
    like_patterns = ["%DC%", "%DATA%", "%CENTER%"]
    dc_names = set()

    # Prefer what actually exists in Demand for given region
    for pat in like_patterns:
        q = """SELECT DISTINCT demand_comm FROM Demand
               WHERE regions=? AND UPPER(demand_comm) LIKE UPPER(?);"""
        dc_names.update([r[0] for r in con.execute(q, (region, pat)).fetchall()])

    # Fallback to commodities if nothing found
    if not dc_names:
        for pat in like_patterns:
            q = """SELECT DISTINCT comm_name FROM commodities
                   WHERE UPPER(comm_name) LIKE UPPER(?);"""
            dc_names.update([r[0] for r in con.execute(q, (pat,)).fetchall()])

    return sorted(dc_names)

def wire_dc_demands_via_subtransmission(con, region: str):
    """
    Route DC-related demands directly from subtransmission:
      (region, 'electricity') --[elec_subtransmission, eff=1.0]--> (DEMAND_* for DC)
    All other DEMAND_ELC* remain wired via elec_distribution by existing code.
    """
    ensure_subtransmission_tech(con)
    vintages = [r[0] for r in con.execute("SELECT t_periods FROM time_periods;").fetchall()]
    dc_demands = detect_dc_demand_names(con, region)

    if not dc_demands:
        print("DC wiring: no DC-like demand names detected; skipped.")
        return

    rows = []
    for d in dc_demands:
        for v in vintages:
            rows.append((region, "electricity", "elec_subtransmission", int(v), d, 1.0))

    con.executemany("""
        INSERT OR REPLACE INTO Efficiency
            (regions, input_comm, tech, vintage, output_comm, efficiency)
        VALUES (?, ?, ?, ?, ?, ?);
    """, rows)
    print(f"Efficiency: wired elec_subtransmission directly to {len(dc_demands)} DC demands across {len(vintages)} vintage.")


def ensure_electricity_distribution_comm(con):
    # commodity 'electricity_distribution' with flag 'p'
    if not con.execute("SELECT 1 FROM commodities WHERE comm_name = 'electricity_distribution';").fetchone():
        con.execute("INSERT INTO commodities (comm_name, flag, comm_desc) VALUES ('electricity_distribution','p','');")

def purge_legacy_distribution_wiring(con, region: str):
    # remove old path: electricity -> elec_distribution -> DEMAND_ELC*
    con.execute("""
        DELETE FROM Efficiency
        WHERE regions=? AND tech='elec_distribution' AND input_comm='electricity';
    """, (region,))
    # if any accidental subtransmission -> DEMAND_ELC* were created, remove them
    con.execute("""
        DELETE FROM Efficiency
        WHERE regions=? AND tech='elec_subtransmission' AND output_comm LIKE 'DEMAND_ELC%';
    """, (region,))

def wire_subtransmission_output_distcommodity(con, region: str, eff=0.95):
    """
    electricity --[elec_subtransmission, eff]--> electricity_distribution   (for all vintages)
    """
    ensure_subtransmission_tech(con)
    ensure_electricity_distribution_comm(con)
    vintages = [r[0] for r in con.execute("SELECT t_periods FROM time_periods;").fetchall()]
    rows = [(region, "electricity", "elec_subtransmission", int(v), "electricity_distribution", float(eff)) for v in vintages]
    con.executemany("""
        INSERT OR REPLACE INTO Efficiency
            (regions, input_comm, tech, vintage, output_comm, efficiency)
        VALUES (?, ?, ?, ?, ?, ?);
    """, rows)

def non_dc_demand_names(con, region: str):
    """
    DEMAND_* electricity demands excluding any that look DC-related.
    """
    # start from what’s actually in Demand for this region
    names = [r[0] for r in con.execute("""
        SELECT DISTINCT demand_comm FROM Demand
        WHERE regions=? AND demand_comm LIKE 'DEMAND_ELC%';
    """, (region,)).fetchall()]
    # filter out DC-like
    dc_like = {"%DC%", "%DATA%", "%CENTER%"}
    out = []
    for name in names:
        u = name.upper()
        if any(tok.strip('%') in u for tok in ["DC","DATA","CENTER"]):
            continue
        out.append(name)
    return sorted(set(out))

def wire_distribution_from_distcommodity(con, region: str):
    """
    electricity_distribution --[elec_distribution, eff=1.0]--> DEMAND_ELC* (non-DC)
    """
    ensure_technology(con, "elec_distribution", "p", "distribution")
    ensure_electricity_distribution_comm(con)
    vintages = [r[0] for r in con.execute("SELECT t_periods FROM time_periods;").fetchall()]
    demands = non_dc_demand_names(con, region)
    rows = []
    for d in demands:
        for v in vintages:
            rows.append((region, "electricity_distribution", "elec_distribution", int(v), d, 1.0))
    if rows:
        con.executemany("""
            INSERT OR REPLACE INTO Efficiency
                (regions, input_comm, tech, vintage, output_comm, efficiency)
            VALUES (?, ?, ?, ?, ?, ?);
        """, rows)

# --- Cleanup ---
def delete_checkpoint_file():
    """Remove the pre-trim checkpoint if it exists."""
    try:
        if CHECKPOINT_DB.exists():
            CHECKPOINT_DB.unlink()
            print(f"[CLEANUP] Deleted checkpoint: {CHECKPOINT_DB}")
    except Exception as e:
        print(f"[CLEANUP][WARN] Could not delete checkpoint: {e}")

# ---------- Gas demand wiring ----------
def ensure_gas_distribution_tech(con):
    """
    Create a simple end-use tech 'gas_distribution' in the 'distribution' sector
    so we can map the natural gas commodity to DEMAND_GAS* nodes.
    """
    ensure_sector_labels(con)       # already seeds 'distribution'
    ensure_technology_labels(con)   # 'p', 'ps'
    ensure_technology(con, "gas_distribution", "p", "distribution")

def detect_gas_demand_names(con, region: str):
    """
    Return DEMAND_GAS* names present for this region (prefer Demand table).
    """
    names = [r[0] for r in con.execute(
        "SELECT DISTINCT demand_comm FROM Demand WHERE regions=? AND UPPER(demand_comm) LIKE 'DEMAND_GAS%';",
        (region,)
    ).fetchall()]
    if names:
        return sorted(names)
    # Fallback to commodities if needed
    names = [r[0] for r in con.execute(
        "SELECT DISTINCT comm_name FROM commodities WHERE UPPER(comm_name) LIKE 'DEMAND_GAS%';"
    ).fetchall()]
    return sorted(names)

def wire_gas_demands_via_distribution(con, region: str, input_gas_comm="south_atlantic_reference_naturalgas", eff=1.0):
    """
    Create: (region, input_gas_comm) --[gas_distribution, eff]--> DEMAND_GAS*
    for all vintages in time_periods.
    """
    ensure_gas_distribution_tech(con)

    # Ensure the input gas commodity exists (don’t create silently if your DB already has it)
    if not con.execute("SELECT 1 FROM commodities WHERE comm_name=?;", (input_gas_comm,)).fetchone():
        raise RuntimeError(f"Commodity '{input_gas_comm}' not found; cannot wire gas demands.")

    gas_demands = detect_gas_demand_names(con, region)
    if not gas_demands:
        print("Gas wiring: no DEMAND_GAS* nodes detected; skipped.")
        return

    vintages = [r[0] for r in con.execute("SELECT t_periods FROM time_periods;").fetchall()]
    rows = []
    for d in gas_demands:
        for v in vintages:
            rows.append((region, input_gas_comm, "gas_distribution", int(v), d, float(eff)))

    con.executemany("""
        INSERT OR REPLACE INTO Efficiency
            (regions, input_comm, tech, vintage, output_comm, efficiency)
        VALUES (?, ?, ?, ?, ?, ?);
    """, rows)
    print(f"Efficiency: wired {input_gas_comm} -> gas_distribution -> {len(gas_demands)} gas demand nodes across {len(vintages)} vintages.")

# --- Generic helpers already present: _duplicate_with_modified_tech(con, table, from_tech, to_tech, tech_col="tech")

def _cols(con, table):
    try:
        return [r[1] for r in con.execute(f"PRAGMA table_info({table});").fetchall()]
    except sqlite3.OperationalError:
        return []

def _has_cols(con, table, needed):
    cols = set(_cols(con, table))
    return all(c in cols for c in needed)

# --- Gas: mirror subtransmission bootstrap ---

def ensure_gas_distribution_tech(con):
    ensure_sector_labels(con)      # makes sure 'distribution' exists
    ensure_technology_labels(con)  # 'p', 'ps'
    ensure_technology(con, "gas_distribution", "p", "distribution")

def clone_distribution_rows_as_gas(con):
    """
    Try to duplicate elec_distribution rows to gas_distribution across common tech tables.
    Works only if those tables have a 'tech' column that we can rewrite.
    """
    tables = [
        "ExistingCapacity", "CapacityFactorTech", "NewCapacityMax", "NewCapacityMin",
        "ReserveMarginTagTime", "TechEmissions", "EmissionActivity", "TechRampUp",
        "TechRampDown", "TechMinUp", "TechMinDown", "TechMinLoad", "TechLifetime"
    ]
    total = 0
    for t in tables:
        total += _duplicate_with_modified_tech(con, t, "elec_distribution", "gas_distribution", tech_col="tech")
    if total:
        print(f"[GAS] Cloned {total} rows from elec_distribution -> gas_distribution across tech tables.")
    else:
        print("[GAS] No rows cloned from elec_distribution (tables/rows may not exist).")

def seed_gas_existcap_schema_aware(con, region: str, cap=1e12, units="MW"):
    """
    Seed ExistingCapacity for gas_distribution regardless of column naming.
    Supports both:
      - ExistingCapacity(regions, tech, vintage, exist_cap, exist_cap_units, exist_cap_notes)
      - ExistingCapacity(regions, vintage, tech, exist_cap, exist_cap_units, exist_cap_notes)
    """
    if not table_exists(con, "ExistingCapacity"):
        return
    ensure_gas_distribution_tech(con)
    vintages = [r[0] for r in con.execute("SELECT t_periods FROM time_periods ORDER BY t_periods;")]

    cols = _cols(con, "ExistingCapacity")
    # normalize column order
    if {"regions","tech","vintage","exist_cap"}.issubset(cols):
        sql = """INSERT OR REPLACE INTO ExistingCapacity
                 (regions, tech, vintage, exist_cap, exist_cap_units, exist_cap_notes)
                 VALUES (?, ?, ?, ?, ?, ?);"""
        rows = [(region, "gas_distribution", int(v), float(cap), units, "") for v in vintages]
    elif {"regions","vintage","tech","exist_cap"}.issubset(cols):
        sql = """INSERT OR REPLACE INTO ExistingCapacity
                 (regions, vintage, tech, exist_cap, exist_cap_units, exist_cap_notes)
                 VALUES (?, ?, ?, ?, ?, ?);"""
        rows = [(region, int(v), "gas_distribution", float(cap), units, "") for v in vintages]
    else:
        print("[GAS][WARN] ExistingCapacity schema not recognized; skipping seeding.")
        return

    # delete any preexisting for clean insert
    con.execute("DELETE FROM ExistingCapacity WHERE tech='gas_distribution' AND regions=?;", (region,))
    con.executemany(sql, rows)
    print(f"[GAS] ExistingCapacity: seeded {len(rows)} rows for gas_distribution @ {cap:g} {units}.")

def zero_costs_for_gas_schema_aware(con, region: str):
    """
    Insert zero CostFixed/CostVariable for gas_distribution no matter if tables use 'periods' or 'vintage'.
    If both columns exist, set vintage = periods.
    """
    periods = [r[0] for r in con.execute("SELECT t_periods FROM time_periods ORDER BY t_periods;")]
    # CostFixed
    if table_exists(con, "CostFixed"):
        cf = set(_cols(con, "CostFixed"))
        con.execute("DELETE FROM CostFixed WHERE regions=? AND tech='gas_distribution';", (region,))
        if {"regions","periods","tech","cost_fixed"}.issubset(cf) and "vintage" not in cf:
            sql = "INSERT OR REPLACE INTO CostFixed (regions, periods, tech, cost_fixed) VALUES (?, ?, ?, ?);"
            rows = [(region, int(p), "gas_distribution", 0.0) for p in periods]
        elif {"regions","periods","vintage","tech","cost_fixed"}.issubset(cf):
            sql = "INSERT OR REPLACE INTO CostFixed (regions, periods, vintage, tech, cost_fixed) VALUES (?, ?, ?, ?, ?);"
            rows = [(region, int(p), int(p), "gas_distribution", 0.0) for p in periods]
        elif {"regions","vintage","tech","cost_fixed"}.issubset(cf):
            sql = "INSERT OR REPLACE INTO CostFixed (regions, vintage, tech, cost_fixed) VALUES (?, ?, ?, ?);"
            rows = [(region, int(p), "gas_distribution", 0.0) for p in periods]
        else:
            sql, rows = None, []
        if sql and rows:
            con.executemany(sql, rows)
            print(f"[GAS] CostFixed set to 0 for {len(rows)} periods.")
        else:
            print("[GAS][WARN] CostFixed schema not recognized; skipped.")
    # CostVariable
    if table_exists(con, "CostVariable"):
        cv = set(_cols(con, "CostVariable"))
        con.execute("DELETE FROM CostVariable WHERE regions=? AND tech='gas_distribution';", (region,))
        if {"regions","periods","tech","cost_variable"}.issubset(cv) and "vintage" not in cv:
            sql = "INSERT OR REPLACE INTO CostVariable (regions, periods, tech, cost_variable) VALUES (?, ?, ?, ?);"
            rows = [(region, int(p), "gas_distribution", 0.0) for p in periods]
        elif {"regions","periods","vintage","tech","cost_variable"}.issubset(cv):
            sql = "INSERT OR REPLACE INTO CostVariable (regions, periods, vintage, tech, cost_variable) VALUES (?, ?, ?, ?, ?);"
            rows = [(region, int(p), int(p), "gas_distribution", 0.0) for p in periods]
        elif {"regions","vintage","tech","cost_variable"}.issubset(cv):
            sql = "INSERT OR REPLACE INTO CostVariable (regions, vintage, tech, cost_variable) VALUES (?, ?, ?, ?);"
            rows = [(region, int(p), "gas_distribution", 0.0) for p in periods]
        else:
            sql, rows = None, []
        if sql and rows:
            con.executemany(sql, rows)
            print(f"[GAS] CostVariable set to 0 for {len(rows)} periods.")
        else:
            print("[GAS][WARN] CostVariable schema not recognized; skipped.")

def bootstrap_gas_distribution_like_elec_distribution(con, region: str):
    """
    End-to-end: make gas_distribution exist everywhere similar to how we bootstrapped subtransmission.
    Steps:
      1) create gas_distribution tech
      2) clone rows from elec_distribution where possible
      3) seed huge ExistingCapacity for gas_distribution (so constraints don’t bind)
      4) force zero costs for gas_distribution across all periods, schema-aware
    """
    ensure_gas_distribution_tech(con)
    clone_distribution_rows_as_gas(con)          # harmless if nothing to copy
    seed_gas_existcap_schema_aware(con, region)  # ensures capacity exists even if 1) did nothing
    zero_costs_for_gas_schema_aware(con, region)
    print("[GAS] Bootstrap complete.")

def _first_col(cols, preferred_exact=None, preferred_contains=None):
    preferred_exact = preferred_exact or []
    preferred_contains = preferred_contains or []
    low = [c.lower() for c in cols]
    # exact first
    for cand in preferred_exact:
        if cand in low:
            return cols[low.index(cand)]
    # contains next
    for frag in preferred_contains:
        for i, c in enumerate(low):
            if frag in c:
                return cols[i]
    return None

def upsert_gas_existcap_one_row(con, region: str, vintage: int = 2000, cap: float = 105444, units: str = "MW"):
    # ensure tech exists
    ensure_gas_distribution_tech(con)

    # ensure vintage exists in time_periods; if not, fall back to earliest available
    have_v = bool(con.execute("SELECT 1 FROM time_periods WHERE CAST(t_periods AS INTEGER)=?;", (vintage,)).fetchone())
    if not have_v:
        row = con.execute("SELECT MIN(CAST(t_periods AS INTEGER)) FROM time_periods;").fetchone()
        if row and row[0] is not None:
            print(f"[GAS] vintage {vintage} not in time_periods; using {row[0]} instead.")
            vintage = int(row[0])
        else:
            raise RuntimeError("time_periods is empty; cannot seed ExistingCapacity")

    # detect ExistingCapacity column order
    cols = [r[1] for r in con.execute("PRAGMA table_info(ExistingCapacity);").fetchall()]
    if not cols:
        raise RuntimeError("ExistingCapacity table missing")

    # normalize to two common schemas
    if {"regions","tech","vintage","exist_cap","exist_cap_units"}.issubset(set(cols)):
        # wipe any prior row for this key, then upsert one row
        con.execute("DELETE FROM ExistingCapacity WHERE regions=? AND tech='gas_distribution' AND CAST(vintage AS INTEGER)=?;",
                    (region, vintage))
        con.execute("""
            INSERT OR REPLACE INTO ExistingCapacity
                (regions, tech, vintage, exist_cap, exist_cap_units, exist_cap_notes)
            VALUES (?, 'gas_distribution', ?, ?, ?, '');
        """, (region, vintage, float(cap), units))
    elif {"regions","vintage","tech","exist_cap","exist_cap_units"}.issubset(set(cols)):
        con.execute("DELETE FROM ExistingCapacity WHERE regions=? AND tech='gas_distribution' AND CAST(vintage AS INTEGER)=?;",
                    (region, vintage))
        con.execute("""
            INSERT OR REPLACE INTO ExistingCapacity
                (regions, vintage, tech, exist_cap, exist_cap_units, exist_cap_notes)
            VALUES (?, ?, 'gas_distribution', ?, ?, '');
        """, (region, vintage, float(cap), units))
    else:
        raise RuntimeError(f"ExistingCapacity schema not recognized: {cols}")

    # quick sanity check
    n, s = con.execute("""
        SELECT COUNT(1), SUM(CAST(exist_cap AS FLOAT))
        FROM ExistingCapacity
        WHERE regions=? AND tech='gas_distribution';
    """, (region,)).fetchone()
    print(f"[GAS][EC] rows for gas_distribution in {region}: {n}   sum(exist_cap)={s or 0:.3f} {units}")


def clear_capacity_bounds(con, region: str | None = None) -> None:
    """
    Delete rows from MaxCapacity and MaxNewCapacity/NewCapacityMax.
    If region is None: delete all rows.
    If region is provided:
      - MaxCapacity: rows where regions == region
      - MaxNewCapacity/NewCapacityMax: rows whose pair-region includes region (A-REGION or REGION-B)
    """
    def _tbl_exists(name: str) -> bool:
        return con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?;", (name,)
        ).fetchone() is not None

    def _delete_from_maxcapacity(region_upper: str | None) -> int:
        if not _tbl_exists("MaxCapacity"):
            return 0
        if region_upper is None:
            cur = con.execute("DELETE FROM MaxCapacity;")
        else:
            cur = con.execute(
                "DELETE FROM MaxCapacity WHERE UPPER(regions)=?;",
                (region_upper,)
            )
        return cur.rowcount or 0

    def _delete_from_maxnewcapacity_like(table: str, region_upper: str | None) -> int:
        if not _tbl_exists(table):
            return 0
        if region_upper is None:
            cur = con.execute(f"DELETE FROM {table};")
        else:
            # plain LIKE to avoid regex; anchor with wildcards on either side
            cur = con.execute(
                f"""
                DELETE FROM {table}
                 WHERE UPPER(regions)=?
                    OR UPPER(regions) LIKE ?
                    OR UPPER(regions) LIKE ?;
                """,
                (region_upper, f"{region_upper}-%", f"%-{region_upper}")
            )
        return cur.rowcount or 0

    region_upper = region.upper() if isinstance(region, str) else None

    # Use a SAVEPOINT so this works even if a broader transaction is already open
    con.execute("SAVEPOINT clear_capacity_bounds;")
    try:
        deleted_mc  = _delete_from_maxcapacity(region_upper)
        deleted_mnc = _delete_from_maxnewcapacity_like("MaxNewCapacity", region_upper)
        # Some schemas use NewCapacityMax
        deleted_ncm = _delete_from_maxnewcapacity_like("NewCapacityMax", region_upper)

        con.execute("RELEASE SAVEPOINT clear_capacity_bounds;")
        print(f"[CLEAR] MaxCapacity deleted rows: {deleted_mc}")
        print(f"[CLEAR] MaxNewCapacity deleted rows: {deleted_mnc}")
        if deleted_ncm:
            print(f"[CLEAR] NewCapacityMax deleted rows: {deleted_ncm}")
    except Exception as e:
        con.execute("ROLLBACK TO SAVEPOINT clear_capacity_bounds;")
        con.execute("RELEASE SAVEPOINT clear_capacity_bounds;")
        print("[CLEAR][ERROR] rolled back:", e)
        raise

def purge_output_tables(con, reset_autoinc: bool = True, vacuum: bool = True) -> None:
    """
    Empty all tables whose name starts with 'Output'.
    Keeps schemas intact; only DELETEs rows.
    Resets AUTOINCREMENT counters if present, and optionally VACUUMs.
    """
    # discover candidate tables
    rows = con.execute("""
        SELECT name FROM sqlite_master
        WHERE type='table' AND name LIKE 'Output%';
    """).fetchall()
    out_tables = [r[0] for r in rows]

    if not out_tables:
        print("[OUTPUT PURGE] No Output* tables found.")
        return

    print(f"[OUTPUT PURGE] Purging {len(out_tables)} Output* table(s): {', '.join(out_tables[:6])}{' …' if len(out_tables) > 6 else ''}")

    # disable FK to avoid incidental constraints during bulk clear
    fk_before = con.execute("PRAGMA foreign_keys;").fetchone()[0]
    con.execute("PRAGMA foreign_keys = OFF;")
    con.execute("BEGIN;")
    try:
        for t in out_tables:
            try:
                con.execute(f"DELETE FROM {t};")
                if reset_autoinc:
                    # reset AUTOINCREMENT sequence if table had one
                    try:
                        con.execute("DELETE FROM sqlite_sequence WHERE name=?;", (t,))
                    except sqlite3.OperationalError:
                        pass  # sqlite_sequence may not exist
                print(f"[OUTPUT PURGE] Cleared: {t}")
            except Exception as e:
                print(f"[OUTPUT PURGE][WARN] Could not clear {t}: {e}")
        con.commit()
    except Exception as e:
        con.rollback()
        print("[OUTPUT PURGE][ERROR] rolled back:", e)
        raise
    finally:
        con.execute(f"PRAGMA foreign_keys = {int(bool(fk_before))};")

    if vacuum:
        try:
            con.execute("VACUUM;")
            print("[OUTPUT PURGE] VACUUM complete.")
        except sqlite3.OperationalError:
            # VACUUM not allowed inside transaction or for some connections
            print("[OUTPUT PURGE][INFO] VACUUM skipped (not permitted on this connection).")

def ensure_c2a_for_pjmd(con):
	"""
	Add 8760 capacity-to-activity rows for PJMD elec_subtransmission and gas_distribution
	if the table exists.
	"""
	if not table_exists(con, "CapacityToActivity"):
		print("[C2A] CapacityToActivity not found; skipping.")
		return

	region = "PJMD"
	techs = ["elec_subtransmission", "gas_distribution"]
	rows = [(region, t, 8760.0, "") for t in techs]

	con.executemany("""
		INSERT OR IGNORE INTO CapacityToActivity
			(regions, tech, c2a, c2a_notes)
		VALUES (?, ?, ?, ?);
	""", rows)
	print(f"[C2A] inserted/ensured {len(rows)} rows for {region}: {', '.join(techs)}")


def ensure_lifetime_for_pjmd_infra(con):
	"""
	Ensure PJMD infra-like techs have lifetime = 100 in LifetimeTech.
	Targets: elec_subtransmission, gas_distribution, elec_distribution.
	"""
	if not table_exists(con, "LifetimeTech"):
		print("[LIFETIME] LifetimeTech not found; skipping.")
		return

	region = "PJMD"
	techs = ["elec_subtransmission", "gas_distribution", "elec_distribution"]

	# make sure the techs exist first (harmless if they already do)
	for t in techs:
		ensure_technology(con, t, "p", "distribution")

	rows = [(region, t, 100) for t in techs]

	con.executemany("""
		INSERT OR IGNORE INTO LifetimeTech
			(regions, tech, life)
		VALUES (?, ?, ?);
	""", rows)

	print(f"[LIFETIME] ensured lifetime=100 for {region} techs: {', '.join(techs)}")

def clear_min_constraints(con):
	"""
	Delete all rows from the 'min*' constraint tables so none of those
	lower-bound constraints survive in the rewritten DB.
	We check both correct and misspelled variants.
	"""
	candidates = [
		"MinActivityGroup",
		"MinAnnualCapacityFactor",   # correct
		"MinAnnualCapactiyFactor",   # typo
		"MinCapacity",               # correct
		"MinCapactity",              # typo
		"MinCapacityGroup",          # correct
		"MinCapactiyGroup",          # typo
	]
	for tbl in candidates:
		if table_exists(con, tbl):
			cur = con.execute(f"DELETE FROM {tbl};")
			print(f"[MINCLR] cleared {cur.rowcount or 0} rows from {tbl}")

def seed_one_gas_cap(con, region="PJMD", vintage=2000, cap=1e12, units="MW"):
	# make sure the tech exists (still good to keep)
	ensure_gas_distribution_tech(con)

	# make sure the vintage exists, or pick the earliest one
	row = con.execute("SELECT t_periods FROM time_periods ORDER BY CAST(t_periods AS INTEGER) ASC;").fetchone()
	if not row:
		raise RuntimeError("time_periods is empty")
	if not con.execute("SELECT 1 FROM time_periods WHERE CAST(t_periods AS INTEGER)=?;", (vintage,)).fetchone():
		vintage = int(row[0])

	# overwrite any previous row
	con.execute("""
		DELETE FROM ExistingCapacity
		WHERE regions=? AND tech='gas_distribution' AND CAST(vintage AS INTEGER)=?;
	""", (region, vintage))

	con.execute("""
		INSERT INTO ExistingCapacity
			(regions, tech, vintage, exist_cap, exist_cap_units, exist_cap_notes)
		VALUES (?, 'gas_distribution', ?, ?, ?, '');
	""", (region, vintage, float(cap), units))

	print(f"[GAS][EC] seeded gas_distribution in {region} for {vintage} with {cap} {units}")


def main():
	global SCENARIO, TARGET_DB, CHECKPOINT_DB, BASE_52W, INPUT_PATHS
	for SCENARIO in SCENARIOS:
		TARGET_DB = OUTPUT_DIR / f"52_week_{SCENARIO}_with_Constraints_2025.sqlite"
		CHECKPOINT_DB = TARGET_DB.with_name(TARGET_DB.stem + "_pretrim.sqlite")
		BASE_52W = DATA_TABLES_52 / SCENARIO
		INPUT_PATHS = get_input_paths(SCENARIO)
		print(f"\n{'='*60}\nBuilding scenario: {SCENARIO}\n{'='*60}")

		# If we already have a checkpoint, restore it and jump to trimming
		if CHECKPOINT_DB.exists():
			print(f"[RESUME] Checkpoint found: {CHECKPOINT_DB}")
			if TARGET_DB.exists():
				TARGET_DB.unlink()
			shutil.copy2(CHECKPOINT_DB, TARGET_DB)
			print(f"[RESUME] Restored checkpoint to working DB: {TARGET_DB}")

			con = sqlite3.connect(TARGET_DB)
			try:
				con.execute("PRAGMA foreign_keys = ON;")
				con.execute("PRAGMA busy_timeout = 60000;")

				ensure_c2a_for_pjmd(con)
				ensure_lifetime_for_pjmd_infra(con)

				trim_everything_after(con, cutoff=2040)
				purge_output_tables(con, reset_autoinc=True, vacuum=True)

				delete_checkpoint_file()
				print(f"\n[OK] {SCENARIO}: sqlite rewrite complete (resumed from checkpoint)")
			finally:
				con.close()
			continue

		# Fresh run (no checkpoint yet)
		copy_db(BASE_DB_20W, TARGET_DB)
		print(f"\nconnected to: {TARGET_DB}")
		con = sqlite3.connect(TARGET_DB)
		con.execute("PRAGMA foreign_keys = ON;")
		con.execute("PRAGMA busy_timeout = 60000;")

		try:
			# Heavy steps
			transplant_intra_year_tables(con, SRC_DB_52W)
			seed_2025_period_defaults(con, src=2027, dst=2025)
			con.commit()
			ensure_labels_dpe(con)

			print("clearing PJMD rows in Demand and DemandSpecificDistribution...")
			for dds_name in ["DemandSpecificDistribution", "DemandSpecific_Distribution"]:
				if table_exists(con, dds_name):
					con.execute(f"DELETE FROM {dds_name} WHERE regions = ?;", (REGION,))
			con.execute("DELETE FROM Demand WHERE regions = ?;", (REGION,))
			con.commit()

			for sector, paths in INPUT_PATHS.items():
				process_sector(con, sector, paths, REGION)

			ensure_sector_labels(con)
			ensure_technology_labels(con)
			purge_legacy_distribution_wiring(con, REGION)
			wire_subtransmission_output_distcommodity(con, REGION, eff=0.95)
			wire_distribution_from_distcommodity(con, REGION)
			clone_distribution_capacity_to_subtransmission(con)
			wire_dc_demands_via_subtransmission(con, REGION)
			wire_gas_demands_via_distribution(con, REGION, input_gas_comm="south_atlantic_reference_naturalgas", eff=1.0)
			seed_one_gas_cap(con, region=REGION, vintage=2000, cap=105444, units="MW")
			insert_ng_efficiency_rows(con)
			ensure_c2a_for_pjmd(con)
			ensure_lifetime_for_pjmd_infra(con)

			con.commit()

			con.close()
			shutil.copy2(TARGET_DB, CHECKPOINT_DB)
			print(f"[CHECKPOINT] Saved pre-trim DB to: {CHECKPOINT_DB}")

			con = sqlite3.connect(TARGET_DB)
			con.execute("PRAGMA foreign_keys = ON;")
			con.execute("PRAGMA busy_timeout = 60000;")

			trim_everything_after(con, cutoff=2040)
			purge_output_tables(con, reset_autoinc=True, vacuum=True)

			delete_checkpoint_file()
			print(f"\n[OK] {SCENARIO}: sqlite rewrite complete (weekly tables + demand/DDS + trim + outputs purged)")
		finally:
			try:
				con.close()
			except Exception:
				pass



if __name__ == "__main__":
    main()
