import sqlite3
import pandas as pd
import numpy as np
import re
try:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
except ImportError:
    plt = None
    FixedLocator = None
    inset_axes = None
    mark_inset = None
from pathlib import Path
from collections import OrderedDict


def require_matplotlib():
    if plt is None:
        raise ImportError("matplotlib is required for plotting. Please install it via 'pip install matplotlib'.")

# =========================
# Plot style - Publication quality (LaTeX font)
# =========================
if plt is not None:
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': '#fafafa',
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times', 'serif'],
        'text.usetex': False,
        'axes.unicode_minus': False,
        'font.size': 16,
        'axes.labelsize': 17,
        'axes.titlesize': 17,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 16,
        'lines.linewidth': 1.5,
        'axes.linewidth': 1.2,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        'figure.dpi': 100,
        'savefig.dpi': 300,
        'figure.constrained_layout.use': True,
    })

# Color palette - Using specific colors for scenarios
COLOR_LOAD = '#7f7f7f'  # Gray for load

# Specific colors for scenarios: black, green, firebrick, royalblue
# Scenario-specific color mapping
SCENARIO_COLOR_MAP = {
    "High IDC + BAU HP": "#333333",      # charcoal / dark gray
    "High IDC + High HP": "#1f78b4",     # teal
    "Low IDC + BAU HP": "#e66101",       # orange
    "Low IDC + High HP": "#984ea3",      # purple
}

# Fallback colors (if scenario name doesn't match)
SCENARIO_COLORS = ["#000000", "#228B22", "#B22222", "#4169E1"]  # black, green, firebrick, royalblue

# Global cache for scenario colors
_scenario_color_cache = {}
_scenario_names_sorted = None

def _get_rainbow_colors(n):
    """Get n colors from rainbow colormap (for generation mix)"""
    if plt is None:
        return ["#000000"] * n
    cmap = plt.get_cmap("Accent", n)
    return [cmap(i) for i in range(n)]

def _initialize_scenario_colors(scenario_data):
    """Initialize specific colors for all scenarios"""
    global _scenario_color_cache, _scenario_names_sorted
    if scenario_data is None:
        return
    
    scenario_names = sorted(list(scenario_data.keys()))
    if scenario_names != _scenario_names_sorted:
        _scenario_names_sorted = scenario_names
        _scenario_color_cache.clear()
        # Assign colors based on scenario name mapping, or fallback to index-based
        for i, name in enumerate(scenario_names):
            if name in SCENARIO_COLOR_MAP:
                _scenario_color_cache[name] = SCENARIO_COLOR_MAP[name]
            else:
                # Fallback: use index-based assignment
                color_idx = i % len(SCENARIO_COLORS)
                _scenario_color_cache[name] = SCENARIO_COLORS[color_idx]

def get_cat_colors(scenario_name):
    """Get 3-color palette for a scenario using colors similar to scenario color"""
    base_color = get_color(scenario_name)
    
    # Create lighter/darker variants of the base color
    if plt is None:
        return [base_color, base_color, base_color]
    
    # Convert hex to RGB, create variants
    def hex_to_rgb(hex_color):
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def rgb_to_hex(rgb):
        return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]), int(rgb[1]), int(rgb[2]))
    
    def lighten_color(color, factor=0.3):
        rgb = hex_to_rgb(color)
        return rgb_to_hex(tuple(min(255, c + int((255 - c) * factor)) for c in rgb))
    
    def darken_color(color, factor=0.3):
        rgb = hex_to_rgb(color)
        return rgb_to_hex(tuple(int(c * (1 - factor)) for c in rgb))
    
    return [darken_color(base_color, 0.2), base_color, lighten_color(base_color, 0.2)]

def get_paired_colors(scenario_name):
    """Get paired colors for price and demand using scenario colors"""
    base_color = get_color(scenario_name)
    # Use base color and a lighter variant
    if plt is None:
        return base_color, base_color
    
    def hex_to_rgb(hex_color):
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def rgb_to_hex(rgb):
        return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]), int(rgb[1]), int(rgb[2]))
    
    def lighten_color(color, factor=0.3):
        rgb = hex_to_rgb(color)
        return rgb_to_hex(tuple(min(255, c + int((255 - c) * factor)) for c in rgb))
    
    return base_color, lighten_color(base_color, 0.3)

def get_color(scenario_name):
    """Get main color for scenario using specific color palette"""
    # Handle integer indices for price component plots (legacy support)
    if isinstance(scenario_name, int):
        # For price component plots: use first 3 scenario colors
        return SCENARIO_COLORS[scenario_name % len(SCENARIO_COLORS)]
    
    # Normal case: get color from cache
    if scenario_name in _scenario_color_cache:
        return _scenario_color_cache[scenario_name]
    
    # Fallback: return black
    return "#000000"

def get_line_style(scenario_name):
    """Get line style for scenario:
    - Low IDC + High HP (purple): dotted ':'
    - Other High HP: solid '-'
    - High IDC + BAU HP: dashed '--'
    - Low IDC + BAU HP: dash-dot '-.'
    """
    name_upper = scenario_name.upper()
    
    # Purple line (Low IDC + High HP): dotted
    if "LOW IDC" in name_upper and "HIGH HP" in name_upper:
        return ':'
    # Other High HP scenarios: solid line
    if "HIGH HP" in name_upper:
        return '-'
    
    # BAU HP scenarios: check DC level
    if "BAU HP" in name_upper:
        if "HIGH IDC" in name_upper:
            return '--'  # dashed for High IDC + BAU HP
        elif "LOW IDC" in name_upper:
            return '-.'  # dash-dot for Low IDC + BAU HP
    
    # Fallback: solid
    return '-'

# =========================
# User-tunable constants
# =========================
# Default: use repo outputs/solved_cases; override via base.SOLVED_CASES_DIR or --db-root
import sys as _sys
from pathlib import Path as _Path
_repo = _Path(__file__).resolve().parent.parent
if str(_repo) not in _sys.path:
    _sys.path.insert(0, str(_repo))
from config import SOLVED_CASES_DIR as _SOLVED, OUTPUT_DIR as _OUT
SOLVED_CASES_DIR = Path(_SOLVED)
OUTPUT_DIR = Path(_OUT) / "plotting"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REGION = "PJMD"

ROR_PROXY            = 0.095   # 9.5% Rate of Return proxy on capital
BETA_PEAK_SHARE      = 0.60    # beta mix between energy share and coincident peak share
RES_ENERGY_SHARE     = 0.37    # wE
RES_PEAK_SHARE       = 0.30    # wCP
COM_ENERGY_SHARE     = 0.52    # Commercial energy share
COM_PEAK_SHARE       = 0.62    # Commercial peak share
TND_ADDER_PROXY_PER_MWH = 15.0 # proxy for T&D "wires" costs
FALLBACK_LOSS_FRAC   = 0.07    # fallback loss fraction for delivery efficiency

# Periods you might want to hide in plots (optional; keep empty to show all)
EXCLUDE_PERIODS = set()

# Maximum reasonable dual price threshold (in $/MWh) - prices above this likely indicate unserved load
MAX_REASONABLE_DUAL_PRICE = 1000.0  # $1000/MWh threshold

# Gas calculation constants
GAS_COMMODITY_NAME = "south_atlantic_reference_naturalgas"
GAS_LDC_TECH_NAME = "gas_distribution"

# Toggle for showing electricity + total lines on seasonal price plots (c & d)
SHOW_SEASONAL_ELEC_TOTAL = True

# =========================
# Discounting / PV Factor Constants (v5)
# =========================
# These are used to convert raw discounted duals to real annual $/MWh prices
DISCOUNT_RATE = 0.05  # 5% discount rate
BASE_YEAR = 2025      # Year to which all costs are discounted

# Period structure: {period_start_year: (start_year, end_year_exclusive)}
# - 2025: 2 years (2025-2026)
# - 2027: 3 years (2027-2029)
# - 2030+: 5 years each
PERIOD_STRUCTURE = {
    2025: (2025, 2027),  # 2 years: 2025, 2026
    2027: (2027, 2030),  # 3 years: 2027, 2028, 2029
    2030: (2030, 2035),  # 5 years: 2030-2034
    2035: (2035, 2040),  # 5 years: 2035-2039
    2040: (2040, 2045),  # 5 years: 2040-2044
    2045: (2045, 2050),  # 5 years: 2045-2049
    2050: (2050, 2055),  # 5 years: 2050-2054
}

def calculate_pv_factor(period, discount_rate=DISCOUNT_RATE, base_year=BASE_YEAR):
    """
    Calculate the Present Value factor for a period.
    
    PV_factor = Σ (1/(1+r))^(year - base_year) for each year in period
    
    This factor is used to convert raw discounted duals to real annual $/MWh:
    Real_Price = Raw_Dual / PV_factor
    
    Args:
        period: The period start year (e.g., 2025, 2027, 2030, 2035, 2040)
        discount_rate: Annual discount rate (default 5%)
        base_year: Year to which costs are discounted (default 2025)
    
    Returns:
        PV factor for the period
    """
    if period in PERIOD_STRUCTURE:
        start_year, end_year = PERIOD_STRUCTURE[period]
    else:
        # For unknown periods, assume 5-year periods starting at that year
        start_year = period
        end_year = period + 5
    
    pv_factor = 0.0
    for year in range(start_year, end_year):
        years_from_base = year - base_year
        pv_factor += (1 / (1 + discount_rate)) ** years_from_base
    
    return pv_factor

def get_pv_factors_dict():
    """
    Pre-calculate PV factors for all known periods.
    Returns dict: {period: pv_factor}
    """
    pv_factors = {}
    for period in PERIOD_STRUCTURE.keys():
        pv_factors[period] = calculate_pv_factor(period)
    return pv_factors

# Pre-calculate PV factors for efficiency
PV_FACTORS = get_pv_factors_dict()

def apply_pv_adjustment(df, dual_col, period_col='periods'):
    """
    Apply PV factor adjustment to convert discounted duals to real annual prices.
    
    Args:
        df: DataFrame containing the dual values
        dual_col: Name of the column containing dual values
        period_col: Name of the column containing period values
    
    Returns:
        Series with adjusted (real annual) prices
    """
    adjusted = df[dual_col].copy().astype(float)
    
    for period, pv_factor in PV_FACTORS.items():
        mask = df[period_col] == period
        if mask.any():
            adjusted.loc[mask] = adjusted.loc[mask] / pv_factor
    
    # For any periods not in PV_FACTORS, calculate on the fly
    unknown_periods = set(df[period_col].unique()) - set(PV_FACTORS.keys())
    for period in unknown_periods:
        pv_factor = calculate_pv_factor(int(period))
        mask = df[period_col] == period
        if mask.any():
            adjusted.loc[mask] = adjusted.loc[mask] / pv_factor
    
    return adjusted

# Print PV factors for verification
print("=" * 60)
print("PV Factor Adjustment for Real Annual Prices (v6)")
print("Load-Weighted Annual Averages using SegFrac × DDS")
print("=" * 60)
print(f"Discount Rate: {DISCOUNT_RATE*100:.1f}%")
print(f"Base Year: {BASE_YEAR}")
print()
print("Period PV Factors:")
for period, pv_factor in sorted(PV_FACTORS.items()):
    start, end = PERIOD_STRUCTURE[period]
    n_years = end - start
    print(f"  {period}: PV={pv_factor:.4f} ({n_years} years: {start}-{end-1})")
print("=" * 60)
print()

# =========================
# Output directory for v8 (v7 + axis/label tweaks: shadow price, Week of the Year, load-shapes grid, HC load legend)
# =========================
# OUTPUT_DIR set above from config (outputs/plotting)

# =========================
# Core computation functions (v5 with PV adjustment)
# =========================

def _table_exists(con, table_name):
    """Return True if the given table exists in the database."""
    cur = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,)
    )
    return cur.fetchone() is not None


def get_block_load(con, region):
    """
    Build block_load[t,s,h] in MWh and annual total load per period for REGION.
    Excludes unserved load from rate calculations.
    If Demand or DemandSpecificDistribution table is missing, returns empty structures.
    """
    empty_block = pd.DataFrame(columns=["periods", "season_name", "time_of_day_name", "block_load_MWh"])
    try:
        if not _table_exists(con, "Demand") or not _table_exists(con, "DemandSpecificDistribution"):
            return empty_block.copy(), {}
    except Exception:
        return empty_block.copy(), {}
    try:
        demand = pd.read_sql_query(
            """
            SELECT regions, periods, demand_comm, demand
            FROM Demand
            WHERE regions = ?
              AND demand_comm LIKE 'DEMAND_ELC%'
              AND UPPER(demand_comm) NOT LIKE '%UNSERVED%'
              AND UPPER(demand_comm) NOT LIKE '%UNSERV%';
            """,
            con,
            params=(region,)
        )

        demand_agg = (
            demand.groupby(["regions", "periods"], as_index=False)["demand"]
                  .sum()
                  .rename(columns={"demand": "annual_MWh"})
        )

        dds = pd.read_sql_query(
            """
            SELECT regions, periods, season_name, time_of_day_name, demand_name, dds
            FROM DemandSpecificDistribution
            WHERE regions = ?
              AND demand_name LIKE 'DEMAND_ELC%'
              AND UPPER(demand_name) NOT LIKE '%UNSERVED%'
              AND UPPER(demand_name) NOT LIKE '%UNSERV%';
            """,
            con,
            params=(region,)
        )

        block = dds.merge(
            demand_agg[["regions", "periods", "annual_MWh"]],
            on=["regions", "periods"],
            how="left"
        )

        block["block_load_MWh"] = (
            block["dds"].astype(float) * block["annual_MWh"].astype(float)
        )

        block_agg = (
            block.groupby(["periods", "season_name", "time_of_day_name"], as_index=False)
                 .agg({"block_load_MWh": "sum"})
        )

        q_all = (
            demand_agg.set_index("periods")["annual_MWh"]
                      .astype(float)
                      .to_dict()
        )

        return block_agg, q_all
    except (sqlite3.OperationalError, pd.errors.DatabaseError, Exception) as e:
        import warnings
        warnings.warn(
            f"get_block_load: Demand/DemandSpecificDistribution missing or query failed ({e!r}). "
            "Returning empty block load. If this happens for one .sqlite, that file may be output-only or use a different schema; others (e.g. 52_week_*_2025) may still have Demand."
        )
        return empty_block.copy(), {}


def get_unserved_load_slices(con, region):
    """
    Identify time slices where unserved load occurs.
    Returns a set of (period, season_name, time_of_day_name) tuples.
    """
    unserved_demand = pd.read_sql_query(
        """
        SELECT regions, periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND demand_comm LIKE 'DEMAND_ELC%'
          AND (UPPER(demand_comm) LIKE '%UNSERVED%' OR UPPER(demand_comm) LIKE '%UNSERV%');
        """,
        con,
        params=(region,)
    )
    
    if len(unserved_demand) == 0:
        return set()
    
    # Get unserved load distribution
    unserved_dds = pd.read_sql_query(
        """
        SELECT regions, periods, season_name, time_of_day_name, demand_name, dds
        FROM DemandSpecificDistribution
        WHERE regions = ?
          AND demand_name LIKE 'DEMAND_ELC%'
          AND (UPPER(demand_name) LIKE '%UNSERVED%' OR UPPER(demand_name) LIKE '%UNSERV%');
        """,
        con,
        params=(region,)
    )
    
    if len(unserved_dds) == 0:
        return set()
    
    # Merge to get unserved load per time slice
    unserved_agg = (
        unserved_demand.groupby(["regions", "periods"], as_index=False)["demand"]
              .sum()
              .rename(columns={"demand": "annual_unserved_MWh"})
    )
    
    unserved_block = unserved_dds.merge(
        unserved_agg[["regions", "periods", "annual_unserved_MWh"]],
        on=["regions", "periods"],
        how="left"
    )
    
    unserved_block["unserved_load_MWh"] = (
        unserved_block["dds"].astype(float) * unserved_block["annual_unserved_MWh"].astype(float)
    )
    
    # Identify slices with non-zero unserved load
    unserved_slices = unserved_block[
        (unserved_block["unserved_load_MWh"].astype(float) > 1e-6)  # More than 1 kWh
    ]
    
    # Return set of (period, season, tod) tuples
    unserved_set = set()
    for _, row in unserved_slices.iterrows():
        unserved_set.add((
            int(row["periods"]),
            str(row["season_name"]).strip(),
            str(row["time_of_day_name"]).strip()
        ))
    
    return unserved_set


def get_block_duals(con, region):
    """
    λ_{t,s,h} from Output_Duals by parsing:
    CommodityBalanceConstraint[region, period, season_name, time_of_day_name, commodity]
    Filter to REGION and commodity='electricity' for ALL periods.
    """
    lam_raw = pd.read_sql_query(
        """
        SELECT constraint_name, dual
        FROM Output_Duals
        WHERE constraint_name LIKE 'CommodityBalanceConstraint%';
        """,
        con,
    )

    def _parse_constraint(name):
        s = str(name)
        lb = s.find("[")
        rb = s.rfind("]")
        if lb == -1 or rb == -1 or rb <= lb + 1:
            return None
        inside = s[lb + 1 : rb]
        parts = [p.strip().strip("'\"") for p in inside.split(",")]
        if len(parts) < 5:
            return None
        region, period, season, tod, commodity = parts[:5]
        try:
            period_int = int(period)
        except ValueError:
            return None
        return region, period_int, str(season), str(tod), str(commodity)

    parsed = lam_raw["constraint_name"].apply(_parse_constraint).dropna()
    if parsed.empty:
        return pd.DataFrame(columns=["periods","season_name","time_of_day_name","lambda_bulk"])

    parsed_df = pd.DataFrame(
        parsed.tolist(),
        columns=["region", "periods", "season_name", "time_of_day_name", "commodity"],
    )

    lam = pd.concat(
        [parsed_df, lam_raw.loc[parsed.index, "dual"].reset_index(drop=True)], axis=1
    )

    lam = lam[
        (lam["region"] == region)
        & (lam["commodity"].str.lower() == "electricity")
    ].copy()

    lam = lam.rename(columns={"dual": "lambda_bulk"})
    lam["lambda_bulk"] = lam["lambda_bulk"].astype(float)
    lam["periods"] = lam["periods"].astype(int)

    return lam[["periods", "season_name", "time_of_day_name", "lambda_bulk"]]


def infer_delivery_efficiency(con, region):
    """
    Bulk->meter delivery efficiency from Efficiency; fallback to (1 - FALLBACK_LOSS_FRAC).
    """
    eff = pd.read_sql_query(
        """
        SELECT regions, input_comm, tech, vintage, output_comm, efficiency
        FROM Efficiency
        WHERE regions LIKE ?
          AND output_comm LIKE 'DEMAND_ELC%'
          AND UPPER(output_comm) NOT LIKE '%UNSERVED%'
          AND UPPER(output_comm) NOT LIKE '%UNSERV%';
        """,
        con,
        params=(f"{region}%",)
    )

    if len(eff) == 0:
        return 1.0 - FALLBACK_LOSS_FRAC

    direct = eff[eff["input_comm"].str.lower() == "electricity"]
    if len(direct) > 0:
        return float(direct["efficiency"].astype(float).mean())

    dist_like = eff[eff["input_comm"].str.contains("electricity", case=False, na=False)]
    if len(dist_like) > 0:
        return float(dist_like["efficiency"].astype(float).mean())

    return 1.0 - FALLBACK_LOSS_FRAC


def calculate_winter_efficiency_metrics(block_load, period):
    """
    Calculate winter efficiency metrics for a given period.
    
    Economic Rationale:
    - Winter is often a critical period for electricity systems (heating loads, peak demand)
    - Systems with more consistent winter loads (lower peak-to-average ratio) utilize 
      infrastructure more efficiently
    - Better utilization means fixed costs should be allocated at a lower rate per MWh
    - This rewards scenarios that have better load patterns during critical periods
    
    Winter seasons are typically p1-p6 (first ~12 weeks covering Dec-Feb).
    Efficiency metric: Peak-to-average ratio in winter
    - Lower ratio = more consistent load = better efficiency = lower $/MWh
    - Higher ratio = more variable load = worse efficiency = higher $/MWh
    
    Returns efficiency factor (0.7 to 1.3):
    - 0.7 = best efficiency (30% reduction in $/MWh)
    - 1.0 = reference efficiency (no adjustment)
    - 1.3 = worst efficiency (30% increase in $/MWh)
    """
    period_blocks = block_load[block_load["periods"] == period].copy()
    
    if len(period_blocks) == 0:
        return 1.0  # Default: no adjustment
    
    # Identify winter seasons (p1-p6, approximately Dec-Feb)
    # Season names are typically "p1", "p2", etc.
    def is_winter_season(season_name):
        season_str = str(season_name).lower().strip()
        if season_str.startswith("p"):
            try:
                season_num = int(season_str[1:])
                return season_num <= 6  # First 6 seasons = winter
            except:
                return False
        return False
    
    winter_blocks = period_blocks[period_blocks["season_name"].apply(is_winter_season)]
    
    if len(winter_blocks) == 0:
        # If no winter seasons identified, use all seasons
        winter_blocks = period_blocks.copy()
    
    # Calculate winter peak-to-average ratio
    winter_loads = winter_blocks["block_load_MWh"].values
    if len(winter_loads) == 0 or winter_loads.sum() == 0:
        return 1.0
    
    winter_peak = winter_loads.max()
    winter_avg = winter_loads.mean()
    winter_peak_to_avg = winter_peak / winter_avg if winter_avg > 0 else 1.0
    
    # Calculate overall peak-to-average for comparison
    all_loads = period_blocks["block_load_MWh"].values
    all_peak = all_loads.max()
    all_avg = all_loads.mean()
    all_peak_to_avg = all_peak / all_avg if all_avg > 0 else 1.0
    
    # Efficiency factor: Lower peak-to-avg ratio in winter = better efficiency
    # Use a reference peak-to-avg ratio of 3.5 (typical for electricity systems)
    # Systems with lower peak-to-avg ratios use infrastructure more efficiently
    reference_peak_to_avg = 3.5
    
    # Efficiency factor: actual / reference
    # Lower actual peak-to-avg (better efficiency) = lower factor = lower $/MWh
    # Higher actual peak-to-avg (worse efficiency) = higher factor = higher $/MWh
    efficiency_factor = winter_peak_to_avg / reference_peak_to_avg if reference_peak_to_avg > 0 else 1.0
    
    # Normalize to reasonable range [0.7, 1.3]
    # This means:
    # - Best efficiency (low peak-to-avg) gets 0.7x multiplier (30% reduction in $/MWh)
    # - Worst efficiency (high peak-to-avg) gets 1.3x multiplier (30% increase in $/MWh)
    efficiency_factor = np.clip(efficiency_factor, 0.7, 1.3)
    
    return efficiency_factor


def get_fixed_and_capital_costs(con, region):
    """
    Returns dataframe with columns [periods, FO, CAP_Gen] for all periods.
    Uses the exact algorithm from price_diagnosis_1.py:
    - FO: Uses Output_V_Capacity (existing capacity) joined with CostFixed
    - CAP: Uses Output_V_NewCapacity (new capacity) joined with CostInvest
    """
    # Get periods list
    periods_df = pd.read_sql_query(
        """
        SELECT periods
        FROM CostFixed
        WHERE regions = ?
        GROUP BY periods
        ORDER BY CAST(periods AS INT);
        """,
        con,
        params=(region,)
    )
    if len(periods_df) == 0:
        periods_df = pd.read_sql_query(
            """
            SELECT periods
            FROM Demand
            WHERE regions = ?
            GROUP BY periods
            ORDER BY CAST(periods AS INT);
            """,
            con,
            params=(region,)
        )

    periods_df["periods"] = periods_df["periods"].astype(int)
    unique_periods = periods_df["periods"].tolist()

    # Load cost tables
    try:
        cost_fixed = pd.read_sql_query(
            """
            SELECT regions, periods, tech, cost_fixed
            FROM CostFixed
            WHERE regions = ?;
            """,
            con,
            params=(region,)
        )
    except Exception:
        cost_fixed = pd.DataFrame(columns=["regions", "periods", "tech", "cost_fixed"])
    
    try:
        cost_invest = pd.read_sql_query(
            """
            SELECT regions, tech, vintage, cost_invest
            FROM CostInvest
            WHERE regions = ?;
            """,
            con,
            params=(region,)
        )
    except Exception:
        cost_invest = pd.DataFrame(columns=["regions", "tech", "vintage", "cost_invest"])

    # Load capacity tables (electricity sector only for generation FO/CAP)
    try:
        cap_all = pd.read_sql_query(
            """
            SELECT regions, scenario, sector, t_periods, tech, vintage, capacity
            FROM Output_V_Capacity
            WHERE regions = ? AND sector = 'electricity';
            """,
            con,
            params=(region,)
        )
    except Exception:
        cap_all = pd.DataFrame(columns=["regions", "scenario", "sector", "t_periods", "tech", "vintage", "capacity"])
    
    try:
        newcap = pd.read_sql_query(
            """
            SELECT regions, scenario, sector, tech, vintage, capacity
            FROM Output_V_NewCapacity
            WHERE regions = ? AND sector = 'electricity';
            """,
            con,
            params=(region,)
        )
    except Exception:
        newcap = pd.DataFrame(columns=["regions", "scenario", "sector", "tech", "vintage", "capacity"])

    # Normalize types
    if len(cost_fixed) > 0:
        cost_fixed["periods"] = cost_fixed["periods"].astype(int)
        cost_fixed["cost_fixed"] = pd.to_numeric(cost_fixed["cost_fixed"], errors="coerce").fillna(0.0)
    if len(cost_invest) > 0:
        cost_invest["vintage"] = cost_invest["vintage"].astype(int)
        cost_invest["cost_invest"] = pd.to_numeric(cost_invest["cost_invest"], errors="coerce").fillna(0.0)
    if len(cap_all) > 0:
        cap_all["t_periods"] = cap_all["t_periods"].astype(int)
        cap_all["capacity"] = pd.to_numeric(cap_all["capacity"], errors="coerce").fillna(0.0)
    if len(newcap) > 0:
        newcap["vintage"] = newcap["vintage"].astype(int)
        newcap["capacity"] = pd.to_numeric(newcap["capacity"], errors="coerce").fillna(0.0)

    # FO calculation: capacity * cost_fixed
    if len(cap_all) == 0 or len(cost_fixed) == 0:
        FO_series = pd.Series(dtype=float)
    else:
        fo_join = (
            cap_all.groupby(["t_periods", "tech"], as_index=False)
                   .agg(capacity_MW=("capacity", "sum"))
                   .merge(cost_fixed[["periods", "tech", "cost_fixed"]],
                          left_on=["t_periods", "tech"],
                          right_on=["periods", "tech"],
                          how="left")
        )
        fo_join["cost_fixed"] = fo_join["cost_fixed"].fillna(0.0)
        fo_join["FO_component"] = fo_join["capacity_MW"] * fo_join["cost_fixed"]
        FO_by_tech = (
            fo_join.groupby(["t_periods", "tech"], as_index=False)["FO_component"].sum()
                   .rename(columns={"t_periods": "periods", "FO_component": "fo_cost"})
        )
        FO_series = FO_by_tech.groupby("periods")["fo_cost"].sum()

    # CAP calculation: newcap * cost_invest
    if len(newcap) == 0 or len(cost_invest) == 0:
        CAP_series = pd.Series(dtype=float)
    else:
        cap_join = (
            newcap.groupby(["vintage", "tech"], as_index=False)
                   .agg(newcap_MW=("capacity", "sum"))
                   .merge(cost_invest[["vintage", "tech", "cost_invest"]],
                          on=["vintage", "tech"],
                          how="left")
        )
        cap_join["cost_invest"] = cap_join["cost_invest"].fillna(0.0)
        cap_join["CAP_component"] = cap_join["newcap_MW"] * cap_join["cost_invest"]
        CAP_by_tech = (
            cap_join.groupby(["vintage", "tech"], as_index=False)["CAP_component"].sum()
                    .rename(columns={"vintage": "periods", "CAP_component": "CAP_Gen_tech"})
        )
        CAP_series = CAP_by_tech.groupby("periods")["CAP_Gen_tech"].sum()

    # Build output dataframe
    rows = []
    for t in unique_periods:
        FO_t = float(FO_series.get(t, 0.0))
        CAP_Gen_t = float(CAP_series.get(t, 0.0))
        rows.append({
            "periods": t,
            "FO": FO_t,
            "CAP_Gen": CAP_Gen_t,
        })

    out = pd.DataFrame(rows)
    if len(out) == 0:
        out = pd.DataFrame({"periods": unique_periods, "FO": [0.0] * len(unique_periods), "CAP_Gen": [0.0] * len(unique_periods)})
    
    return out


def build_price_frames(con, region):
    """
    Build price frames for a single scenario.
    Returns (annual_prices, seasonal_prices) dataframes.
    annual_prices: columns: periods, pbar_bulk_$perMWh, pbar_sys_$perMWh, pbar_res_$perMWh, annual_MWh_total
    seasonal_prices: columns: periods, season_name, lambda_bulk_avg, p_sys_season, p_res_season, season_load_MWh
    Note: Dual-only pricing — no capital, fixed, T&D adders or efficiency adjustments.
    """
    # 1) Load shape
    block_load, Q_all = get_block_load(con, region)
    block_load["periods"] = block_load["periods"].astype(int)
    block_load["season_name"] = block_load["season_name"].astype(str)
    block_load["time_of_day_name"] = block_load["time_of_day_name"].astype(str)

    # 2) Marginal bulk energy cost per slice (from duals)
    lam = get_block_duals(con, region)
    lam["periods"] = lam["periods"].astype(int)
    lam["season_name"] = lam["season_name"].astype(str)
    lam["time_of_day_name"] = lam["time_of_day_name"].astype(str)

    # 3) Calculate dual averages
    def _simple_avg_dual(df, dual_col):
        """Simple unweighted average of duals"""
        p = df[dual_col].to_numpy(dtype=float)
        m = np.isfinite(p)
        p2 = p[m]
        if len(p2) == 0:
            return np.nan
        return float(p2.mean())
    
    def _load_weighted_avg_dual(df, dual_col, load_col):
        """Load-weighted average of duals: Σ(dual × load) / Σ(load)"""
        p = df[dual_col].to_numpy(dtype=float)
        w = df[load_col].to_numpy(dtype=float)
        m = np.isfinite(p) & np.isfinite(w) & (w > 0)
        p2 = p[m]
        w2 = w[m]
        if len(p2) == 0 or w2.sum() == 0:
            return np.nan
        return float((p2 * w2).sum() / w2.sum())
    
    # v6: Apply PV adjustment to raw duals before averaging
    lam["lambda_bulk_real"] = apply_pv_adjustment(lam, "lambda_bulk", "periods")

    # 3.5) Merge load + duals FIRST to enable load-weighted averaging
    blk = block_load.merge(
        lam,
        on=["periods", "season_name", "time_of_day_name"],
        how="left"
    )
    
    # v6: Calculate LOAD-WEIGHTED seasonal dual averages
    seasonal_duals_all = (
        blk.groupby(["periods", "season_name"], as_index=False)
          .apply(lambda g: pd.Series({
              "lambda_bulk_avg": _load_weighted_avg_dual(g, "lambda_bulk_real", "block_load_MWh"),
          }))
          .reset_index(drop=True)
          .sort_values(["periods", "season_name"])
    )
    
    # v6: Calculate LOAD-WEIGHTED annual dual averages
    annual_duals_all = (
        blk.groupby("periods", as_index=False)
          .apply(lambda g: pd.Series({
              "pbar_bulk_$perMWh": _load_weighted_avg_dual(g, "lambda_bulk_real", "block_load_MWh"),
          }))
          .reset_index(drop=True)
          .sort_values("periods")
    )
    
    # Note: lambda_bulk_real already exists in blk from merge with lam (PV-adjusted)
    # Use PV-adjusted prices for all price calculations
    blk["p_sys_$perMWh"] = blk["lambda_bulk_real"].astype(float)
    blk["p_res_$perMWh"] = blk["lambda_bulk_real"].astype(float)
    blk["p_com_$perMWh"] = blk["lambda_bulk_real"].astype(float)

    # 8) Prepare for weighted averages
    blk["block_load_MWh"] = blk["block_load_MWh"].astype(float)

    def _simple_avg_price(df, price_col):
        """Simple unweighted average of prices"""
        p = df[price_col].to_numpy(dtype=float)
        m = np.isfinite(p)
        p2 = p[m]
        if len(p2) == 0:
            return np.nan
        return float(p2.mean())
    
    def _load_weighted_avg_price(df, price_col, load_col="block_load_MWh"):
        """
        Load-weighted average of prices.
        pbar = Σ(price × load) / Σ(load)
        
        This weights each time slice by its actual energy consumption,
        giving more weight to high-demand periods.
        """
        p = df[price_col].to_numpy(dtype=float)
        w = df[load_col].to_numpy(dtype=float)
        
        # Mask for valid (finite) values
        m = np.isfinite(p) & np.isfinite(w) & (w > 0)
        p2 = p[m]
        w2 = w[m]
        
        if len(p2) == 0 or w2.sum() == 0:
            return np.nan
        
        return float((p2 * w2).sum() / w2.sum())

    # Seasonal prices (aggregate hourly slices to seasonal) - LOAD WEIGHTED
    # v6: Use load-weighted averages instead of simple averages
    seasonal_prices = (
        blk[~blk["periods"].isin(EXCLUDE_PERIODS)]
          .groupby(["periods", "season_name"], as_index=False)
          .apply(lambda g: pd.Series({
              "p_sys_season": _load_weighted_avg_price(g, "p_sys_$perMWh"),
              "p_res_season": _load_weighted_avg_price(g, "p_res_$perMWh"),
              "p_com_season": _load_weighted_avg_price(g, "p_com_$perMWh"),
              "season_load_MWh": np.nansum(g["block_load_MWh"].to_numpy(dtype=float)),
          }))
          .reset_index(drop=True)
          .sort_values(["periods", "season_name"])
    )
    
    # Merge in dual averages from all duals (matching duals script exactly)
    seasonal_prices = seasonal_prices.merge(
        seasonal_duals_all[["periods", "season_name", "lambda_bulk_avg"]],
        on=["periods", "season_name"],
        how="left"
    )
    
    # 9) Period-level LOAD-WEIGHTED averages (annual)
    # v6: Use load-weighted averages - each time slice weighted by block_load_MWh
    # which incorporates both segfrac (time weight) and dds (demand distribution)
    annual_prices = (
        blk[~blk["periods"].isin(EXCLUDE_PERIODS)]
          .groupby("periods", as_index=False)
          .apply(lambda g: pd.Series({
              "pbar_sys_$perMWh": _load_weighted_avg_price(g, "p_sys_$perMWh"),
              "pbar_res_$perMWh": _load_weighted_avg_price(g, "p_res_$perMWh"),
              "pbar_com_$perMWh": _load_weighted_avg_price(g, "p_com_$perMWh"),
              "annual_MWh_total": np.nansum(g["block_load_MWh"].to_numpy(dtype=float)),
          }))
          .reset_index(drop=True)
          .sort_values("periods")
    )
    
    # Merge in dual averages from all duals (matching duals script exactly)
    annual_prices = annual_prices.merge(
        annual_duals_all[["periods", "pbar_bulk_$perMWh"]],
        on="periods",
        how="left"
    )

    return annual_prices, seasonal_prices


def extract_scenario_name(filename):
    """
    Extract a clean scenario name from filename with updated naming.
    Examples:
    - 52_week_Base_Growth__BAU_LINEAR_with_Constraints_Solved.sqlite -> "High IDC + BAU HP"
    - 52_week_Conservative__HIGH_LOGNORM_with_Constraints_Solved.sqlite -> "Low IDC + High HP"
    """
    name = filename.stem
    # Remove common prefixes/suffixes
    name = name.replace("52_week_", "").replace("_with_Constraints_Solved", "")
    
    # Split on double underscore
    parts = name.split("__")
    if len(parts) == 2:
        part1 = parts[0].replace("_", " ")
        part2 = parts[1].replace("_", " ").title()
        
        # Replace old names with new names
        # Part 1: Base Growth -> High IDC, Conservative -> Low IDC
        if "Base Growth" in part1 or "base growth" in part1.lower():
            part1 = "High IDC"
        elif "Conservative" in part1 or "conservative" in part1.lower():
            part1 = "Low IDC"
        
        # Part 2: BAU Linear -> BAU HP, High Lognorm -> High HP
        if "BAU Linear" in part2 or "bau linear" in part2.lower():
            part2 = "BAU HP"
        elif "High Lognorm" in part2 or "high lognorm" in part2.lower():
            part2 = "High HP"
        
        return f"{part1} + {part2}"
    else:
        result = name.replace("_", " ").title()
        # Apply replacements to single part names too
        result = result.replace("Base Growth", "High IDC")
        result = result.replace("Conservative", "Low IDC")
        result = result.replace("BAU Linear", "BAU HP")
        result = result.replace("High Lognorm", "High HP")
        return result


# =========================
# Load all scenarios
# =========================

# =========================
# Gas calculation functions
# =========================

def get_gas_duals(con, region):
    """Get gas dual prices (marginal gas prices) for all slices."""
    lam_raw = pd.read_sql_query(
        """
        SELECT constraint_name, dual
        FROM Output_Duals
        WHERE constraint_name LIKE 'CommodityBalanceConstraint%';
        """,
        con,
    )

    def _parse_constraint(name):
        s = str(name)
        lb = s.find("[")
        rb = s.rfind("]")
        if lb == -1 or rb == -1 or rb <= lb + 1:
            return None
        inside = s[lb + 1 : rb]
        parts = [p.strip().strip("'\"") for p in inside.split(",")]
        if len(parts) < 5:
            return None
        region, period, season, tod, commodity = parts[:5]

        if region != REGION:
            return None
        if commodity.lower() != GAS_COMMODITY_NAME.lower():
            return None

        try:
            period_int = int(period)
        except ValueError:
            return None

        return period_int, str(season), str(tod)

    parsed = lam_raw["constraint_name"].apply(_parse_constraint).dropna()
    if parsed.empty:
        return pd.DataFrame(columns=["periods", "season_name", "time_of_day_name", "lambda_gas"])

    parsed_df = pd.DataFrame(
        parsed.tolist(),
        columns=["periods", "season_name", "time_of_day_name"],
    )

    lam = pd.concat(
        [parsed_df, lam_raw.loc[parsed.index, "dual"].reset_index(drop=True)],
        axis=1,
    )

    lam = lam.rename(columns={"dual": "lambda_gas"})
    lam["lambda_gas"] = lam["lambda_gas"].astype(float)
    lam["periods"] = lam["periods"].astype(int)
    
    # v5: Apply PV adjustment to convert discounted duals to real annual prices
    lam["lambda_gas_real"] = apply_pv_adjustment(lam, "lambda_gas", "periods")

    return lam


def get_gas_flows(con, region):
    """
    Gets gas flows (in gas-energy units) to generators and end-use.
    Matches the logic from single_scenario_gas_price_calculation.py
    Returns DataFrame with columns: periods, season_name, time_of_day_name, flow_gas_generators, flow_gas_enduse
    """
    eff = pd.read_sql_query(
        """
        SELECT regions, input_comm, tech, vintage, output_comm, efficiency
        FROM Efficiency
        WHERE regions = ?
          AND input_comm = ?;
        """,
        con,
        params=(region, GAS_COMMODITY_NAME),
    )

    if eff.empty:
        return pd.DataFrame(columns=["periods", "season_name", "time_of_day_name", "flow_gas_generators", "flow_gas_enduse"])

    eff["efficiency"] = eff["efficiency"].astype(float)

    # Generator techs: output_comm = 'electricity'
    gen_techs = eff[eff["output_comm"].str.lower() == "electricity"].copy()

    # End-use distribution techs: tech = GAS_LDC_TECH_NAME
    enduse_techs = eff[eff["tech"].str.lower() == GAS_LDC_TECH_NAME.lower()].copy()

    flows_raw = pd.read_sql_query(
        """
        SELECT
            regions,
            t_periods AS periods,
            t_season  AS season_name,
            t_day     AS time_of_day_name,
            tech,
            output_comm,
            vflow_out
        FROM output_vflow_out2
        WHERE regions = ?
          AND input_comm = ?;
        """,
        con,
        params=(region, GAS_COMMODITY_NAME),
    )

    if flows_raw.empty:
        return pd.DataFrame(columns=["periods", "season_name", "time_of_day_name", "flow_gas_generators", "flow_gas_enduse"])

    flows_raw["periods"] = flows_raw["periods"].astype(int)
    flows_raw["vflow_out"] = flows_raw["vflow_out"].astype(float)

    # 1) Generator gas input = electricity output / efficiency
    if gen_techs.empty:
        gen_agg = pd.DataFrame(
            columns=["periods", "season_name", "time_of_day_name", "flow_gas_generators"]
        )
    else:
        flows_gen_out = flows_raw.merge(
            gen_techs[["tech", "efficiency"]],
            on="tech",
            how="inner",
        )
        flows_gen_out["flow_gas_input"] = (
            flows_gen_out["vflow_out"] / flows_gen_out["efficiency"]
        )

        gen_agg = (
            flows_gen_out.groupby(
                ["periods", "season_name", "time_of_day_name"], as_index=False
            )
            .agg({"flow_gas_input": "sum"})
            .rename(columns={"flow_gas_input": "flow_gas_generators"})
        )

    # 2) End-use gas input = gas output / efficiency (≈1.0)
    if enduse_techs.empty:
        enduse_agg = pd.DataFrame(
            columns=["periods", "season_name", "time_of_day_name", "flow_gas_enduse"]
        )
    else:
        flows_enduse_out = flows_raw.merge(
            enduse_techs[["tech", "efficiency"]],
            on="tech",
            how="inner",
        )
        flows_enduse_out["flow_gas_input"] = (
            flows_enduse_out["vflow_out"] / flows_enduse_out["efficiency"]
        )

        enduse_agg = (
            flows_enduse_out.groupby(
                ["periods", "season_name", "time_of_day_name"], as_index=False
            )
            .agg({"flow_gas_input": "sum"})
            .rename(columns={"flow_gas_input": "flow_gas_enduse"})
        )

    # 3) Merge all flows; fill missing pieces with 0
    all_flows = gen_agg.merge(
        enduse_agg,
        on=["periods", "season_name", "time_of_day_name"],
        how="outer",
    ).fillna(0.0)

    return all_flows


def calculate_seasonal_gas_prices(con, region):
    """
    Flow-weighted seasonal gas prices using slice-level duals.
    Returns columns: periods, season_name, seasonal_gas_price
    """
    gas_duals = get_gas_duals(con, region)
    gas_flows = get_gas_flows(con, region)

    if gas_duals.empty or gas_flows.empty:
        return pd.DataFrame(columns=["periods", "season_name", "seasonal_gas_price"])

    blk = gas_duals.merge(
        gas_flows,
        on=["periods", "season_name", "time_of_day_name"],
        how="left",
    )
    blk["flow_gas_generators"] = blk["flow_gas_generators"].fillna(0.0)
    blk["flow_gas_enduse"] = blk["flow_gas_enduse"].fillna(0.0)
    blk["lambda_gas"] = blk["lambda_gas"].fillna(0.0)
    # v5: Use PV-adjusted gas prices
    blk["lambda_gas_real"] = blk["lambda_gas_real"].fillna(0.0) if "lambda_gas_real" in blk.columns else blk["lambda_gas"]
    blk["total_flow"] = blk["flow_gas_generators"] + blk["flow_gas_enduse"]

    blk = blk[blk["total_flow"] > 0]
    if blk.empty:
        return pd.DataFrame(columns=["periods", "season_name", "seasonal_gas_price"])

    # v5: Use PV-adjusted prices for weighted average
    blk["weighted_price"] = blk["lambda_gas_real"] * blk["total_flow"]

    seasonal = (
        blk.groupby(["periods", "season_name"], as_index=False)
        .agg(total_flow=("total_flow", "sum"), weighted_price=("weighted_price", "sum"))
    )

    seasonal["seasonal_gas_price"] = np.where(
        seasonal["total_flow"] > 0,
        seasonal["weighted_price"] / seasonal["total_flow"],
        0.0,
    )

    return seasonal[["periods", "season_name", "seasonal_gas_price"]]


def get_gas_ldc_costs(con, region):
    """Get LDC (gas distribution) fixed and capital costs per period."""
    periods_df = pd.read_sql_query(
        """
        SELECT periods
        FROM CostFixed
        WHERE regions = ?
          AND tech = ?
        GROUP BY periods
        ORDER BY CAST(periods AS INT);
        """,
        con,
        params=(region, GAS_LDC_TECH_NAME),
    )

    if periods_df.empty:
        periods_df = pd.read_sql_query(
            """
            SELECT periods
            FROM Demand
            WHERE regions = ?
              AND demand_comm LIKE 'DEMAND_GAS%'
            GROUP BY periods
            ORDER BY CAST(periods AS INT);
            """,
            con,
            params=(region,),
        )

    if periods_df.empty:
        return pd.DataFrame(columns=["periods", "FO_LDC", "CAP_LDC"])

    periods_df["periods"] = periods_df["periods"].astype(int)
    unique_periods = periods_df["periods"].tolist()

    cf = pd.read_sql_query(
        """
        SELECT regions, periods, tech, cost_fixed
        FROM CostFixed
        WHERE regions = ?
          AND tech = ?;
        """,
        con,
        params=(region, GAS_LDC_TECH_NAME),
    )

    if cf.empty:
        FO_LDC = pd.DataFrame(
            {"periods": unique_periods, "FO_LDC": [0.0] * len(unique_periods)}
        )
    else:
        cf["periods"] = cf["periods"].astype(int)
        cf["cost_fixed"] = cf["cost_fixed"].astype(float)
        FO_LDC = (
            cf.groupby("periods", as_index=False)["cost_fixed"]
            .sum()
            .rename(columns={"cost_fixed": "FO_LDC"})
        )

    try:
        ci = pd.read_sql_query(
            """
            SELECT regions, periods, tech, cost_invest
            FROM CostInvest
            WHERE regions = ?
              AND tech = ?;
            """,
            con,
            params=(region, GAS_LDC_TECH_NAME),
        )

        if ci.empty:
            CAP_LDC = pd.DataFrame(
                {"periods": unique_periods, "CAP_LDC": [0.0] * len(unique_periods)}
            )
        else:
            ci["periods"] = ci["periods"].astype(int)
            ci["cost_invest"] = ci["cost_invest"].astype(float)
            CAP_LDC = (
                ci.groupby("periods", as_index=False)["cost_invest"]
                .sum()
                .rename(columns={"cost_invest": "CAP_LDC"})
            )
    except Exception:
        CAP_LDC = pd.DataFrame(
            {"periods": unique_periods, "CAP_LDC": [0.0] * len(unique_periods)}
        )

    out = FO_LDC.merge(CAP_LDC, on="periods", how="outer").fillna(0.0)
    return out


def calculate_gas_enduse_prices(con, region):
    """
    Calculate end-use (residential/commercial) gas prices.
    Follows the same logic as single_scenario_gas_price_calculation.py
    Returns annual prices DataFrame with columns: periods, pbar_enduse_$perUnit, flow_gas_enduse
    """
    # Get gas duals and flows (both generators and end-use)
    gas_duals = get_gas_duals(con, region)
    gas_flows = get_gas_flows(con, region)
    
    if gas_duals.empty or gas_flows.empty:
        # Return empty with correct structure
        periods_df = pd.read_sql_query(
            """
            SELECT DISTINCT periods
            FROM Demand
            WHERE regions = ?
            ORDER BY CAST(periods AS INT);
            """,
            con,
            params=(region,)
        )
        if periods_df.empty:
            return pd.DataFrame(columns=["periods", "pbar_enduse_$perUnit", "flow_gas_enduse"])
        periods_df["periods"] = periods_df["periods"].astype(int)
        return pd.DataFrame({
            "periods": periods_df["periods"],
            "pbar_enduse_$perUnit": 0.0,
            "flow_gas_enduse": 0.0
        })
    
    # Merge duals and flows
    blk_gas = gas_duals.merge(
        gas_flows,
        on=["periods", "season_name", "time_of_day_name"],
        how="left",
    )
    
    # Fill missing flows with 0
    if "flow_gas_generators" not in blk_gas.columns:
        blk_gas["flow_gas_generators"] = 0.0
    if "flow_gas_enduse" not in blk_gas.columns:
        blk_gas["flow_gas_enduse"] = 0.0
    blk_gas["flow_gas_generators"] = blk_gas["flow_gas_generators"].fillna(0.0)
    blk_gas["flow_gas_enduse"] = blk_gas["flow_gas_enduse"].fillna(0.0)
    blk_gas["lambda_gas"] = blk_gas["lambda_gas"].fillna(0.0)
    # v5: Use PV-adjusted gas prices
    blk_gas["lambda_gas_real"] = blk_gas["lambda_gas_real"].fillna(0.0) if "lambda_gas_real" in blk_gas.columns else blk_gas["lambda_gas"]
    
    # Slice-level revenues and total commodity cost (matching single scenario script)
    # v5: Use PV-adjusted prices
    blk_gas["revenue_from_generators"] = (
        blk_gas["lambda_gas_real"] * blk_gas["flow_gas_generators"]
    )
    blk_gas["gas_flow_total"] = (
        blk_gas["flow_gas_generators"] + blk_gas["flow_gas_enduse"]
    )
    blk_gas["commodity_cost_slice"] = (
        blk_gas["lambda_gas_real"] * blk_gas["gas_flow_total"]
    )
    
    # Aggregate to annual level
    annual_agg = (
        blk_gas.groupby("periods", as_index=False)
        .agg({
            "flow_gas_generators": "sum",
            "flow_gas_enduse": "sum",
            "revenue_from_generators": "sum",
            "commodity_cost_slice": "sum",
        })
        .rename(columns={"commodity_cost_slice": "total_gas_commodity_cost"})
    )
    annual_agg["periods"] = annual_agg["periods"].astype(int)
    
    # Get LDC costs
    ldc_cost = get_gas_ldc_costs(con, region)
    
    annual_rates = annual_agg.merge(ldc_cost, on="periods", how="left").fillna(0.0)
    
    # Calculate end-use price (following single scenario script logic)
    # Cost portfolio for end-use = total commodity cost - revenue from generators
    annual_rates["cost_portfolio_for_enduse"] = (
        annual_rates["total_gas_commodity_cost"] - annual_rates["revenue_from_generators"]
    )
    
    annual_rates["p_commodity_enduse_$perUnit"] = (
        annual_rates["cost_portfolio_for_enduse"] / annual_rates["flow_gas_enduse"]
    )
    
    # LDC Distribution Adder (Fixed + allowed return on capital)
    annual_rates["fixed_cost_recovery_gas_ldc"] = (
        annual_rates["FO_LDC"] + annual_rates["CAP_LDC"] * ROR_PROXY
    )
    annual_rates["adder_gas_ldc_$perUnit"] = (
        annual_rates["fixed_cost_recovery_gas_ldc"] / annual_rates["flow_gas_enduse"]
    )
    
    # Final End-Use Rate
    annual_rates["pbar_enduse_$perUnit"] = (
        annual_rates["p_commodity_enduse_$perUnit"] + annual_rates["adder_gas_ldc_$perUnit"]
    )
    
    # Clean up infinities from zero-flow periods
    annual_rates = annual_rates.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    return annual_rates[["periods", "pbar_enduse_$perUnit", "flow_gas_enduse"]]


def get_residential_gas_demand_seasonal(con, region):
    """
    Get residential gas demand by season for DEMAND_GAS_RES_SPACE_HEAT and DEMAND_GAS_RES_OTHER.
    Returns DataFrame with columns: periods, season_name, demand_SPACE_HEAT_MWh, demand_OTHER_MWh, demand_total_MWh_gas
    """
    # Get annual demand for residential gas commodities
    res_gas_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND (demand_comm = 'DEMAND_GAS_RES_SPACE_HEAT' OR demand_comm = 'DEMAND_GAS_RES_OTHER');
        """,
        con,
        params=(region,)
    )
    
    if len(res_gas_demand) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_SPACE_HEAT_MWh", "demand_OTHER_MWh", "demand_total_MWh_gas"])
    
    # Get seasonal distribution
    res_gas_dds = pd.read_sql_query(
        """
        SELECT periods, season_name, time_of_day_name, demand_name, dds
        FROM DemandSpecificDistribution
        WHERE regions = ?
          AND (demand_name = 'DEMAND_GAS_RES_SPACE_HEAT' OR demand_name = 'DEMAND_GAS_RES_OTHER');
        """,
        con,
        params=(region,)
    )
    
    if len(res_gas_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_SPACE_HEAT_MWh", "demand_OTHER_MWh", "demand_total_MWh_gas"])
    
    # Merge annual demand with seasonal distribution
    res_seasonal = []
    for period in res_gas_demand["periods"].unique():
        period_demand = res_gas_demand[res_gas_demand["periods"] == period]
        period_dds = res_gas_dds[res_gas_dds["periods"] == period]
        
        # Get annual totals
        space_heat_annual = period_demand[period_demand["demand_comm"] == "DEMAND_GAS_RES_SPACE_HEAT"]["demand"].sum()
        other_annual = period_demand[period_demand["demand_comm"] == "DEMAND_GAS_RES_OTHER"]["demand"].sum()
        
        # Get seasonal distribution for each commodity
        for season in period_dds["season_name"].unique():
            season_dds = period_dds[period_dds["season_name"] == season]
            
            space_heat_dds = season_dds[season_dds["demand_name"] == "DEMAND_GAS_RES_SPACE_HEAT"]["dds"].sum()
            other_dds = season_dds[season_dds["demand_name"] == "DEMAND_GAS_RES_OTHER"]["dds"].sum()
            
            space_heat_seasonal = space_heat_annual * space_heat_dds if space_heat_dds > 0 else 0.0
            other_seasonal = other_annual * other_dds if other_dds > 0 else 0.0
            
            res_seasonal.append({
                "periods": period,
                "season_name": season,
                "demand_SPACE_HEAT_MWh": space_heat_seasonal,
                "demand_OTHER_MWh": other_seasonal,
                "demand_total_MWh_gas": space_heat_seasonal + other_seasonal
            })
    
    return pd.DataFrame(res_seasonal)


def get_residential_demand_seasonal(con, region):
    """
    Get residential demand by season for DEMAND_ELC_RES_HC and DEMAND_ELC_RES_OTHER.
    Returns DataFrame with columns: periods, season_name, demand_HC_MWh, demand_OTHER_MWh, demand_total_MWh
    """
    # Get annual demand for residential commodities
    res_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND (demand_comm = 'DEMAND_ELC_RES_HC' OR demand_comm = 'DEMAND_ELC_RES_OTHER');
        """,
        con,
        params=(region,)
    )
    
    if len(res_demand) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_HC_MWh", "demand_OTHER_MWh", "demand_total_MWh"])
    
    # Get seasonal distribution
    res_dds = pd.read_sql_query(
        """
        SELECT periods, season_name, time_of_day_name, demand_name, dds
        FROM DemandSpecificDistribution
        WHERE regions = ?
          AND (demand_name = 'DEMAND_ELC_RES_HC' OR demand_name = 'DEMAND_ELC_RES_OTHER');
        """,
        con,
        params=(region,)
    )
    
    if len(res_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_HC_MWh", "demand_OTHER_MWh", "demand_total_MWh"])
    
    # Merge annual demand with seasonal distribution
    res_seasonal = []
    for period in res_demand["periods"].unique():
        period_demand = res_demand[res_demand["periods"] == period]
        period_dds = res_dds[res_dds["periods"] == period]
        
        # Get annual totals
        hc_annual = period_demand[period_demand["demand_comm"] == "DEMAND_ELC_RES_HC"]["demand"].sum()
        other_annual = period_demand[period_demand["demand_comm"] == "DEMAND_ELC_RES_OTHER"]["demand"].sum()
        
        # Get seasonal distribution for each commodity
        for season in period_dds["season_name"].unique():
            season_dds = period_dds[period_dds["season_name"] == season]
            
            hc_dds = season_dds[season_dds["demand_name"] == "DEMAND_ELC_RES_HC"]["dds"].sum()
            other_dds = season_dds[season_dds["demand_name"] == "DEMAND_ELC_RES_OTHER"]["dds"].sum()
            
            hc_seasonal = hc_annual * hc_dds if hc_dds > 0 else 0.0
            other_seasonal = other_annual * other_dds if other_dds > 0 else 0.0
            
            res_seasonal.append({
                "periods": period,
                "season_name": season,
                "demand_HC_MWh": hc_seasonal,
                "demand_OTHER_MWh": other_seasonal,
                "demand_total_MWh": hc_seasonal + other_seasonal
            })
    
    return pd.DataFrame(res_seasonal)


def get_commercial_demand_seasonal(con, region):
    """
    Get commercial demand by season for DEMAND_ELC_COM_* commodities.
    Returns DataFrame with columns: periods, season_name, demand_total_MWh
    """
    # Get annual demand for commercial commodities (all COM demands)
    com_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND demand_comm LIKE 'DEMAND_ELC_COM%'
          AND UPPER(demand_comm) NOT LIKE '%UNSERVED%'
          AND UPPER(demand_comm) NOT LIKE '%UNSERV%';
        """,
        con,
        params=(region,)
    )
    
    if len(com_demand) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh"])
    
    # Get seasonal distribution
    com_dds = pd.read_sql_query(
        """
        SELECT periods, season_name, time_of_day_name, demand_name, dds
        FROM DemandSpecificDistribution
        WHERE regions = ?
          AND demand_name LIKE 'DEMAND_ELC_COM%'
          AND UPPER(demand_name) NOT LIKE '%UNSERVED%'
          AND UPPER(demand_name) NOT LIKE '%UNSERV%';
        """,
        con,
        params=(region,)
    )
    
    if len(com_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh"])
    
    # Merge annual demand with seasonal distribution
    com_seasonal = []
    for period in com_demand["periods"].unique():
        period_demand = com_demand[com_demand["periods"] == period]
        period_dds = com_dds[com_dds["periods"] == period]
        
        # Get annual total for all commercial commodities
        com_annual_total = period_demand["demand"].sum()
        
        # Get seasonal distribution (sum across all commercial commodities)
        for season in period_dds["season_name"].unique():
            season_dds = period_dds[period_dds["season_name"] == season]
            # Sum dds across all commercial commodities for this season
            com_dds_sum = season_dds["dds"].sum()
            
            com_seasonal_total = com_annual_total * com_dds_sum if com_dds_sum > 0 else 0.0
            
            com_seasonal.append({
                "periods": period,
                "season_name": season,
                "demand_total_MWh": com_seasonal_total
            })
    
    return pd.DataFrame(com_seasonal)


def get_commercial_HC_demand_seasonal(con, region):
    """
    Get commercial HC (heat pump / heating-cooling) electricity demand by season.
    Returns DataFrame with columns: periods, season_name, demand_HC_MWh
    Uses DEMAND_ELC_COM_HC if present; otherwise empty.
    """
    com_hc_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND demand_comm = 'DEMAND_ELC_COM_HC';
        """,
        con,
        params=(region,)
    )
    if len(com_hc_demand) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_HC_MWh"])

    com_hc_dds = pd.read_sql_query(
        """
        SELECT periods, season_name, time_of_day_name, demand_name, dds
        FROM DemandSpecificDistribution
        WHERE regions = ?
          AND demand_name = 'DEMAND_ELC_COM_HC';
        """,
        con,
        params=(region,)
    )
    if len(com_hc_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_HC_MWh"])

    com_hc_seasonal = []
    for period in com_hc_demand["periods"].unique():
        hc_annual = com_hc_demand[com_hc_demand["periods"] == period]["demand"].sum()
        period_dds = com_hc_dds[com_hc_dds["periods"] == period]
        for season in period_dds["season_name"].unique():
            dds_sum = period_dds[period_dds["season_name"] == season]["dds"].sum()
            hc_seasonal = hc_annual * dds_sum if dds_sum > 0 else 0.0
            com_hc_seasonal.append({
                "periods": period,
                "season_name": season,
                "demand_HC_MWh": hc_seasonal
            })
    return pd.DataFrame(com_hc_seasonal)


def get_commercial_gas_demand_seasonal(con, region):
    """
    Get commercial gas demand by season for DEMAND_GAS_COM_SPACE_HEAT and DEMAND_GAS_COM_OTHER.
    Returns DataFrame with columns: periods, season_name, demand_SPACE_HEAT_MWh, demand_OTHER_MWh, demand_total_MWh_gas
    """
    # Get annual demand for commercial gas commodities
    com_gas_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND (demand_comm = 'DEMAND_GAS_COM_SPACE_HEAT' OR demand_comm = 'DEMAND_GAS_COM_OTHER');
        """,
        con,
        params=(region,)
    )
    
    if len(com_gas_demand) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_SPACE_HEAT_MWh", "demand_OTHER_MWh", "demand_total_MWh_gas"])
    
    # Get seasonal distribution
    com_gas_dds = pd.read_sql_query(
        """
        SELECT periods, season_name, time_of_day_name, demand_name, dds
        FROM DemandSpecificDistribution
        WHERE regions = ?
          AND (demand_name = 'DEMAND_GAS_COM_SPACE_HEAT' OR demand_name = 'DEMAND_GAS_COM_OTHER');
        """,
        con,
        params=(region,)
    )
    
    if len(com_gas_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_SPACE_HEAT_MWh", "demand_OTHER_MWh", "demand_total_MWh_gas"])
    
    # Merge annual demand with seasonal distribution
    com_seasonal = []
    for period in com_gas_demand["periods"].unique():
        period_demand = com_gas_demand[com_gas_demand["periods"] == period]
        period_dds = com_gas_dds[com_gas_dds["periods"] == period]
        
        # Get annual totals
        space_heat_annual = period_demand[period_demand["demand_comm"] == "DEMAND_GAS_COM_SPACE_HEAT"]["demand"].sum()
        other_annual = period_demand[period_demand["demand_comm"] == "DEMAND_GAS_COM_OTHER"]["demand"].sum()
        
        # Get seasonal distribution for each commodity
        for season in period_dds["season_name"].unique():
            season_dds = period_dds[period_dds["season_name"] == season]
            
            space_heat_dds = season_dds[season_dds["demand_name"] == "DEMAND_GAS_COM_SPACE_HEAT"]["dds"].sum()
            other_dds = season_dds[season_dds["demand_name"] == "DEMAND_GAS_COM_OTHER"]["dds"].sum()
            
            space_heat_seasonal = space_heat_annual * space_heat_dds if space_heat_dds > 0 else 0.0
            other_seasonal = other_annual * other_dds if other_dds > 0 else 0.0
            
            com_seasonal.append({
                "periods": period,
                "season_name": season,
                "demand_SPACE_HEAT_MWh": space_heat_seasonal,
                "demand_OTHER_MWh": other_seasonal,
                "demand_total_MWh_gas": space_heat_seasonal + other_seasonal
            })
    
    return pd.DataFrame(com_seasonal)


def get_subtransmission_demand_seasonal(con, region, period=2040):
    """
    Get electricity demand by season for subtransmission comparison.
    Returns DataFrame with columns: periods, season_name, demand_dc_MWh, demand_distribution_MWh, demand_total_MWh
    
    - demand_dc_MWh: DEMAND_ELC_DC demand (summed over t_day for each season)
    - demand_distribution_MWh: Sum of all other DEMAND_ELC_* demands (RES_HC, RES_OTHER, COM_HC, COM_OTHER, IND, EV) summed over t_day for each season
    """
    # Get annual demand for all electricity commodities
    elc_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND demand_comm LIKE 'DEMAND_ELC%'
          AND UPPER(demand_comm) NOT LIKE '%UNSERVED%'
          AND UPPER(demand_comm) NOT LIKE '%UNSERV%';
        """,
        con,
        params=(region,)
    )
    
    if len(elc_demand) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_dc_MWh", "demand_distribution_MWh", "demand_total_MWh"])
    
    # Get seasonal distribution
    elc_dds = pd.read_sql_query(
        """
        SELECT periods, season_name, time_of_day_name, demand_name, dds
        FROM DemandSpecificDistribution
        WHERE regions = ?
          AND demand_name LIKE 'DEMAND_ELC%'
          AND UPPER(demand_name) NOT LIKE '%UNSERVED%'
          AND UPPER(demand_name) NOT LIKE '%UNSERV%';
        """,
        con,
        params=(region,)
    )
    
    if len(elc_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_dc_MWh", "demand_distribution_MWh", "demand_total_MWh"])
    
    # Filter for specific period
    elc_demand_period = elc_demand[elc_demand["periods"] == period].copy()
    elc_dds_period = elc_dds[elc_dds["periods"] == period].copy()
    
    if len(elc_demand_period) == 0 or len(elc_dds_period) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_dc_MWh", "demand_distribution_MWh", "demand_total_MWh"])
    
    # Separate DC demand from other demands
    dc_demand_annual = elc_demand_period[elc_demand_period["demand_comm"] == "DEMAND_ELC_DC"]["demand"].sum()
    other_demand_annual = elc_demand_period[elc_demand_period["demand_comm"] != "DEMAND_ELC_DC"]["demand"].sum()
    
    # Get seasonal distribution for DC
    dc_dds = elc_dds_period[elc_dds_period["demand_name"] == "DEMAND_ELC_DC"].copy()
    other_dds = elc_dds_period[elc_dds_period["demand_name"] != "DEMAND_ELC_DC"].copy()
    
    # Calculate seasonal demands (sum over t_day for each season)
    seasonal_data = []
    for season in sorted(elc_dds_period["season_name"].unique()):
        # DC demand: sum dds over all t_day for this season, then multiply by annual demand
        dc_season_dds = dc_dds[dc_dds["season_name"] == season]["dds"].sum()
        dc_seasonal_demand = dc_demand_annual * dc_season_dds if dc_season_dds > 0 else 0.0
        
        # Other demands: sum dds over all t_day for this season for each commodity, then sum
        other_season_dds = other_dds[other_dds["season_name"] == season].groupby("demand_name")["dds"].sum()
        # For each other demand commodity, get annual demand and multiply by its dds
        other_seasonal_total = 0.0
        for demand_name, dds_sum in other_season_dds.items():
            comm_annual = elc_demand_period[elc_demand_period["demand_comm"] == demand_name]["demand"].sum()
            other_seasonal_total += comm_annual * dds_sum if dds_sum > 0 else 0.0
        
        seasonal_data.append({
            "periods": period,
            "season_name": season,
            "demand_dc_MWh": dc_seasonal_demand,
            "demand_distribution_MWh": other_seasonal_total,
            "demand_total_MWh": dc_seasonal_demand + other_seasonal_total
        })
    
    return pd.DataFrame(seasonal_data)


def get_total_elc_demand_seasonal(con, region, period=2040):
    """
    Get total electricity demand (all DEMAND_ELC*) by season for a specific period.
    Returns DataFrame with columns: periods, season_name, demand_total_MWh
    """
    # Get annual demand for all electricity commodities
    elc_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND demand_comm LIKE 'DEMAND_ELC%'
          AND UPPER(demand_comm) NOT LIKE '%UNSERVED%'
          AND UPPER(demand_comm) NOT LIKE '%UNSERV%';
        """,
        con,
        params=(region,)
    )
    
    if len(elc_demand) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh"])
    
    # Get seasonal distribution
    elc_dds = pd.read_sql_query(
        """
        SELECT periods, season_name, time_of_day_name, demand_name, dds
        FROM DemandSpecificDistribution
        WHERE regions = ?
          AND demand_name LIKE 'DEMAND_ELC%'
          AND UPPER(demand_name) NOT LIKE '%UNSERVED%'
          AND UPPER(demand_name) NOT LIKE '%UNSERV%';
        """,
        con,
        params=(region,)
    )
    
    if len(elc_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh"])
    
    # Filter for specific period
    elc_demand = elc_demand[elc_demand["periods"] == period]
    elc_dds = elc_dds[elc_dds["periods"] == period]
    
    if len(elc_demand) == 0 or len(elc_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh"])
    
    # Get seasonal distribution
    # CORRECTED: Must calculate per commodity, then sum (not sum DDS across commodities)
    seasonal_data = []
    for season in elc_dds["season_name"].unique():
        seasonal_demand = 0.0
        # For each commodity, multiply its annual demand by its DDS for this season
        for _, demand_row in elc_demand.iterrows():
            demand_comm = demand_row["demand_comm"]
            annual_demand_comm = demand_row["demand"]
            # Get DDS for this commodity and season
            comm_season_dds = elc_dds[
                (elc_dds["demand_name"] == demand_comm) & 
                (elc_dds["season_name"] == season)
            ]["dds"].sum()
            seasonal_demand += annual_demand_comm * comm_season_dds if comm_season_dds > 0 else 0.0
        
        seasonal_data.append({
            "periods": period,
            "season_name": season,
            "demand_total_MWh": seasonal_demand
        })
    
    return pd.DataFrame(seasonal_data)


def get_total_elc_demand_annual(con, region):
    """
    Get total annual electricity demand (all DEMAND_ELC*) by period.
    Returns DataFrame with columns: periods, demand_total_MWh
    """
    elc_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND demand_comm LIKE 'DEMAND_ELC%'
          AND UPPER(demand_comm) NOT LIKE '%UNSERVED%'
          AND UPPER(demand_comm) NOT LIKE '%UNSERV%';
        """,
        con,
        params=(region,)
    )
    
    if len(elc_demand) == 0:
        return pd.DataFrame(columns=["periods", "demand_total_MWh"])
    
    annual_demand = (
        elc_demand.groupby("periods", as_index=False)["demand"]
                  .sum()
                  .rename(columns={"demand": "demand_total_MWh"})
    )
    annual_demand["periods"] = annual_demand["periods"].astype(int)
    
    return annual_demand


def get_total_gas_demand_seasonal(con, region, period=2040):
    """
    Get total gas demand (all DEMAND_GAS*) by season for a specific period.
    Returns DataFrame with columns: periods, season_name, demand_total_MWh_gas
    """
    # Get annual demand for all gas commodities
    gas_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND demand_comm LIKE 'DEMAND_GAS%';
        """,
        con,
        params=(region,)
    )
    
    if len(gas_demand) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh_gas"])
    
    # Get seasonal distribution
    gas_dds = pd.read_sql_query(
        """
        SELECT periods, season_name, time_of_day_name, demand_name, dds
        FROM DemandSpecificDistribution
        WHERE regions = ?
          AND demand_name LIKE 'DEMAND_GAS%';
        """,
        con,
        params=(region,)
    )
    
    if len(gas_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh_gas"])
    
    # Filter for specific period
    gas_demand = gas_demand[gas_demand["periods"] == period]
    gas_dds = gas_dds[gas_dds["periods"] == period]
    
    if len(gas_demand) == 0 or len(gas_dds) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh_gas"])
    
    # Get annual total
    annual_total = gas_demand["demand"].sum()
    
    # Get seasonal distribution
    seasonal_data = []
    for season in gas_dds["season_name"].unique():
        season_dds = gas_dds[gas_dds["season_name"] == season]
        season_dds_sum = season_dds["dds"].sum()
        seasonal_demand = annual_total * season_dds_sum if season_dds_sum > 0 else 0.0
        
        seasonal_data.append({
            "periods": period,
            "season_name": season,
            "demand_total_MWh_gas": seasonal_demand
        })
    
    return pd.DataFrame(seasonal_data)


def get_total_gas_demand_annual(con, region):
    """
    Get total annual gas demand (all DEMAND_GAS*) by period.
    Returns DataFrame with columns: periods, demand_total_MWh_gas
    """
    gas_demand = pd.read_sql_query(
        """
        SELECT periods, demand_comm, demand
        FROM Demand
        WHERE regions = ?
          AND demand_comm LIKE 'DEMAND_GAS%';
        """,
        con,
        params=(region,)
    )
    
    if len(gas_demand) == 0:
        return pd.DataFrame(columns=["periods", "demand_total_MWh_gas"])
    
    annual_demand = (
        gas_demand.groupby("periods", as_index=False)["demand"]
                  .sum()
                  .rename(columns={"demand": "demand_total_MWh_gas"})
    )
    annual_demand["periods"] = annual_demand["periods"].astype(int)
    
    return annual_demand


def get_subtransmission_flows(con, region):
    """
    Get vflow_out from elec_subtransmission tech from output_vflow_out2 table.
    Returns DataFrame with columns: periods, season_name, time_of_day_name, 
    flow_to_dc_MWh, flow_to_distribution_MWh, flow_total_MWh
    """
    try:
        # Try output_vflow_out2 first (exact name from user's example)
        table_name = "output_vflow_out2"
        
        # Check if table exists
        tables_all = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table';",
            con
        )
        all_table_names = tables_all["name"].tolist() if len(tables_all) > 0 else []
        
        # Try exact match first, then case-insensitive
        if table_name not in all_table_names:
            # Try case-insensitive match
            matching = [t for t in all_table_names if t.lower() == table_name.lower()]
            if matching:
                table_name = matching[0]
            else:
                # Try variations
                for name in ["Output_Vflow_Out2", "Output_V_Flow_Out2", "output_v_flow_out2"]:
                    if name in all_table_names:
                        table_name = name
                        break
                else:
                    print(f"  Warning: output_vflow_out2 table not found. Available tables: {all_table_names[:10]}")
                    return pd.DataFrame(columns=["periods", "season_name", "time_of_day_name", 
                                                 "flow_to_dc_MWh", "flow_to_distribution_MWh", "flow_total_MWh"])
        
        print(f"  Using table: {table_name}")
        
        # Query for elec_subtransmission flows
        vflow = pd.read_sql_query(
            f"""
            SELECT t_periods, t_season, t_day, output_comm, vflow_out
            FROM {table_name}
            WHERE regions = ? 
              AND tech = 'elec_subtransmission';
            """,
            con,
            params=(region,)
        )
        
        # If that fails, try case-insensitive
        if len(vflow) == 0:
            vflow = pd.read_sql_query(
                f"""
                SELECT t_periods, t_season, t_day, output_comm, vflow_out
                FROM {table_name}
                WHERE regions = ? 
                  AND UPPER(tech) = 'ELEC_SUBTRANSMISSION';
                """,
                con,
                params=(region,)
            )
        
        if len(vflow) == 0:
            print(f"  Warning: No subtransmission flows found for {region} in table {table_name}")
            return pd.DataFrame(columns=["periods", "season_name", "time_of_day_name", 
                                         "flow_to_dc_MWh", "flow_to_distribution_MWh", "flow_total_MWh"])
        
        # Convert types
        vflow["t_periods"] = vflow["t_periods"].astype(int)
        vflow["vflow_out"] = pd.to_numeric(vflow["vflow_out"], errors="coerce").fillna(0.0)
        vflow["t_season"] = vflow["t_season"].astype(str).str.strip()
        vflow["t_day"] = vflow["t_day"].astype(str).str.strip()
        vflow["output_comm"] = vflow["output_comm"].astype(str).str.strip()
        
        # Separate flows to DC vs distribution based on output_comm
        flow_to_dc = vflow[vflow["output_comm"] == "DEMAND_ELC_DC"].copy()
        flow_to_dist = vflow[vflow["output_comm"] == "electricity_distribution"].copy()
        
        print(f"  Found {len(flow_to_dc)} IDC flow records, {len(flow_to_dist)} distribution flow records")
        
        # Aggregate by period and season only (sum over t_day for each season per period)
        if len(flow_to_dc) > 0:
            flow_to_dc_agg = (
                flow_to_dc.groupby(["t_periods", "t_season"], as_index=False)
                          .agg(flow_to_dc_MWh=("vflow_out", "sum"))
            )
        else:
            flow_to_dc_agg = pd.DataFrame(columns=["t_periods", "t_season", "flow_to_dc_MWh"])
        
        if len(flow_to_dist) > 0:
            flow_to_dist_agg = (
                flow_to_dist.groupby(["t_periods", "t_season"], as_index=False)
                            .agg(flow_to_distribution_MWh=("vflow_out", "sum"))
            )
        else:
            flow_to_dist_agg = pd.DataFrame(columns=["t_periods", "t_season", "flow_to_distribution_MWh"])
        
        # Merge and calculate total
        all_flows = flow_to_dc_agg.merge(
            flow_to_dist_agg,
            on=["t_periods", "t_season"],
            how="outer"
        ).fillna(0.0)
        
        all_flows["flow_total_MWh"] = all_flows["flow_to_dc_MWh"] + all_flows["flow_to_distribution_MWh"]
        all_flows = all_flows.rename(columns={
            "t_periods": "periods",
            "t_season": "season_name"
        })
        
        print(f"  Aggregated to {len(all_flows)} seasonal records (summed over t_day)")
        if len(all_flows) > 0:
            print(f"  Sample periods: {sorted(all_flows['periods'].unique())[:5]}")
        
        return all_flows[["periods", "season_name", 
                          "flow_to_dc_MWh", "flow_to_distribution_MWh", "flow_total_MWh"]]
    
    except Exception as e:
        print(f"  Warning: Could not load subtransmission flows: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame(columns=["periods", "season_name", 
                                    "flow_to_dc_MWh", "flow_to_distribution_MWh", "flow_total_MWh"])


def get_subtransmission_capacity(con, region):
    """
    Get subtransmission capacity by period from Output_V_Capacity.
    Returns DataFrame with columns: periods, capacity_MW
    """
    try:
        cap = pd.read_sql_query(
            """
            SELECT t_periods AS periods, SUM(capacity) AS capacity_MW
            FROM Output_V_Capacity
            WHERE regions = ?
              AND tech = 'elec_subtransmission'
            GROUP BY t_periods;
            """,
            con,
            params=(region,)
        )
        
        if len(cap) == 0:
            # Try case-insensitive
            cap = pd.read_sql_query(
                """
                SELECT t_periods AS periods, SUM(capacity) AS capacity_MW
                FROM Output_V_Capacity
                WHERE regions = ?
                  AND UPPER(tech) = 'ELEC_SUBTRANSMISSION'
                GROUP BY t_periods;
                """,
                con,
                params=(region,)
            )
        
        if len(cap) > 0:
            cap["periods"] = cap["periods"].astype(int)
            cap["capacity_MW"] = pd.to_numeric(cap["capacity_MW"], errors="coerce").fillna(0.0)
            return cap.sort_values("periods")
        else:
            return pd.DataFrame(columns=["periods", "capacity_MW"])
    except Exception as e:
        print(f"  Warning: Could not load subtransmission capacity: {e}")
        return pd.DataFrame(columns=["periods", "capacity_MW"])


def calculate_subtransmission_capacity_factor(con, region):
    """
    Calculate capacity factor for subtransmission system by period.
    Capacity Factor = (Total Annual Flow in MWh) / (Capacity in MW × Hours in Period)
    
    For a year: Hours = 8760
    Returns DataFrame with columns: periods, capacity_MW, annual_flow_MWh, capacity_factor
    """
    # Get flows (already aggregated by period and season)
    flows = get_subtransmission_flows(con, region)
    
    if len(flows) == 0:
        return pd.DataFrame(columns=["periods", "capacity_MW", "annual_flow_MWh", "capacity_factor"])
    
    # Sum flows over all seasons for each period
    annual_flows = flows.groupby("periods", as_index=False).agg({
        "flow_total_MWh": "sum"
    }).rename(columns={"flow_total_MWh": "annual_flow_MWh"})
    
    # Get capacity
    capacity = get_subtransmission_capacity(con, region)
    
    if len(capacity) == 0:
        print(f"  Warning: No subtransmission capacity found")
        return pd.DataFrame(columns=["periods", "capacity_MW", "annual_flow_MWh", "capacity_factor"])
    
    # Merge flows and capacity
    cf_data = annual_flows.merge(
        capacity,
        on="periods",
        how="outer"
    ).fillna(0.0)
    
    # Calculate capacity factor
    # Hours per year = 8760
    HOURS_PER_YEAR = 8760.0
    cf_data["capacity_factor"] = np.where(
        cf_data["capacity_MW"] > 0,
        cf_data["annual_flow_MWh"] / (cf_data["capacity_MW"] * HOURS_PER_YEAR),
        0.0
    )
    
    return cf_data.sort_values("periods")


def calculate_subtransmission_seasonal_capacity_factor(con, region, period=2040):
    """
    Calculate seasonal capacity factor for subtransmission system for a specific period.
    Seasonal Utilization = (Seasonal Flow in MWh) / (Capacity in MW × Hours in Season)
    
    Returns DataFrame with columns: periods, season_name, capacity_MW, seasonal_flow_MWh, 
    hours_in_season, seasonal_capacity_factor
    """
    # Get flows (already aggregated by period and season, summed over t_day)
    flows = get_subtransmission_flows(con, region)
    
    if len(flows) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "capacity_MW", "seasonal_flow_MWh", 
                                    "hours_in_season", "seasonal_capacity_factor"])
    
    # Filter for specific period
    flows_period = flows[flows["periods"] == period].copy()
    
    if len(flows_period) == 0:
        # Try to get latest available period
        available_periods = sorted(flows["periods"].unique(), reverse=True)
        if len(available_periods) > 0:
            period = available_periods[0]
            flows_period = flows[flows["periods"] == period].copy()
        else:
            return pd.DataFrame(columns=["periods", "season_name", "capacity_MW", "seasonal_flow_MWh", 
                                        "hours_in_season", "seasonal_capacity_factor"])
    
    # Get capacity for this period
    capacity = get_subtransmission_capacity(con, region)
    if len(capacity) == 0:
        print(f"  Warning: No subtransmission capacity found")
        return pd.DataFrame(columns=["periods", "season_name", "capacity_MW", "seasonal_flow_MWh", 
                                    "hours_in_season", "seasonal_capacity_factor"])
    
    period_capacity = capacity[capacity["periods"] == period]
    if len(period_capacity) == 0:
        # Try to get capacity from any period (capacity might be constant)
        period_capacity = capacity.iloc[0:1] if len(capacity) > 0 else pd.DataFrame()
    
    if len(period_capacity) == 0:
        return pd.DataFrame(columns=["periods", "season_name", "capacity_MW", "seasonal_flow_MWh", 
                                    "hours_in_season", "seasonal_capacity_factor"])
    
    capacity_MW = period_capacity["capacity_MW"].iloc[0]
    
    # Get number of time slices per season to calculate hours
    # Each time slice represents 1 hour
    time_slices = pd.read_sql_query(
        """
        SELECT DISTINCT season_name, time_of_day_name
        FROM DemandSpecificDistribution
        WHERE regions = ? AND periods = ?;
        """,
        con,
        params=(region, period)
    )
    
    if len(time_slices) > 0:
        # Count time slices per season (each slice = 1 hour)
        slices_per_season = time_slices.groupby("season_name").size()
        hours_per_season_dict = slices_per_season.to_dict()
    else:
        # Fallback: calculate from total seasons
        # If 52 seasons, each is ~168 hours (1 week)
        # If different number, distribute 8760 hours evenly
        n_seasons = len(flows_period) if len(flows_period) > 0 else 52
        hours_per_season_default = 8760.0 / n_seasons
        hours_per_season_dict = {season: hours_per_season_default for season in flows_period["season_name"].unique()}
    
    # Calculate seasonal capacity factor
    flows_period["capacity_MW"] = capacity_MW
    flows_period["seasonal_flow_MWh"] = flows_period["flow_total_MWh"]
    
    # Map hours from dict
    flows_period["hours_in_season"] = flows_period["season_name"].map(hours_per_season_dict)
    
    # Fill any missing values with default (shouldn't happen, but just in case)
    if flows_period["hours_in_season"].isna().any():
        n_seasons = len(flows_period)
        default_hours = 8760.0 / n_seasons if n_seasons > 0 else 168.0
        flows_period["hours_in_season"] = flows_period["hours_in_season"].fillna(default_hours)
    
    flows_period["seasonal_capacity_factor"] = np.where(
        (flows_period["capacity_MW"] > 0) & (flows_period["hours_in_season"] > 0),
        flows_period["seasonal_flow_MWh"] / (flows_period["capacity_MW"] * flows_period["hours_in_season"]),
        0.0
    )
    
    return flows_period[["periods", "season_name", "capacity_MW", "seasonal_flow_MWh", 
                         "hours_in_season", "seasonal_capacity_factor"]].sort_values("season_name")


def load_all_scenarios():
    """
    Load all scenario databases and compute annual and seasonal prices.
    Returns dict: {scenario_name: {
        'annual': annual_prices_df, 
        'seasonal': seasonal_prices_df, 
        'res_demand': res_demand_df,
        'gas_prices': gas_prices_df,
        'res_gas_demand': res_gas_demand_df
    }}
    """
    scenario_data = OrderedDict()
    
    db_files = sorted(SOLVED_CASES_DIR.glob("*.sqlite"))
    
    # Diagnostic: check demand commodities in first database
    if db_files:
        try:
            con_diag = sqlite3.connect(db_files[0])
            all_demand = pd.read_sql_query(
                """
                SELECT DISTINCT demand_comm
                FROM Demand
                WHERE regions = ?
                  AND demand_comm LIKE 'DEMAND_ELC%'
                ORDER BY demand_comm;
                """,
                con_diag,
                params=(REGION,)
            )
            print("Demand commodities found:")
            for comm in all_demand["demand_comm"].tolist():
                print(f"  - {comm}")
            con_diag.close()
            print()
        except Exception as e:
            print(f"Could not run diagnostic: {e}")
            print()
    
    for db_file in db_files:
        scenario_name = extract_scenario_name(db_file)
        print(f"Processing: {scenario_name}...")
        
        try:
            con = sqlite3.connect(db_file)
            annual_prices, seasonal_prices = build_price_frames(con, REGION)
            res_demand = get_residential_demand_seasonal(con, REGION)
            com_demand = get_commercial_demand_seasonal(con, REGION)
            com_hc_demand = get_commercial_HC_demand_seasonal(con, REGION)
            
            # Load gas data
            try:
                gas_prices = calculate_gas_enduse_prices(con, REGION)
                seasonal_gas_prices = calculate_seasonal_gas_prices(con, REGION)
                res_gas_demand = get_residential_gas_demand_seasonal(con, REGION)
                com_gas_demand = get_commercial_gas_demand_seasonal(con, REGION)
                if len(gas_prices) > 0 and len(res_gas_demand) > 0:
                    print(f"  ✓ Loaded gas prices ({len(gas_prices)} periods) and residential gas demand ({len(res_gas_demand)} records)")
                    if len(com_gas_demand) > 0:
                        print(f"  ✓ Loaded commercial gas demand ({len(com_gas_demand)} records)")
                    if len(seasonal_gas_prices) > 0:
                        print(f"  ✓ Loaded {len(seasonal_gas_prices)} seasonal gas price records")
                else:
                    print(f"  ⚠ Gas data empty (prices: {len(gas_prices)}, demand: {len(res_gas_demand)})")
            except Exception as e:
                print(f"  ⚠ Gas data not available: {e}")
                import traceback
                traceback.print_exc()
                gas_prices = pd.DataFrame(columns=["periods", "pbar_enduse_$perUnit", "flow_gas_enduse"])
                seasonal_gas_prices = pd.DataFrame(columns=["periods", "season_name", "seasonal_gas_price"])
                res_gas_demand = pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh_gas"])
                com_gas_demand = pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh_gas"])
            
            # Load total demand data
            try:
                # Use period=2030 for seasonal demand to match subtransmission capacity figure
                total_elc_demand_seasonal = get_total_elc_demand_seasonal(con, REGION, period=2030)
                total_elc_demand_annual = get_total_elc_demand_annual(con, REGION)
                total_gas_demand_seasonal = get_total_gas_demand_seasonal(con, REGION, period=2030)
                total_gas_demand_annual = get_total_gas_demand_annual(con, REGION)
                subtransmission_flows = get_subtransmission_flows(con, REGION)
                subtransmission_demand_seasonal = get_subtransmission_demand_seasonal(con, REGION, period=2030)
                subtransmission_demand_seasonal_2040 = get_subtransmission_demand_seasonal(con, REGION, period=2040)
                subtransmission_capacity_factor = calculate_subtransmission_capacity_factor(con, REGION)
            except Exception as e:
                print(f"  ⚠ Could not load total demand/vflow data: {e}")
                total_elc_demand_seasonal = pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh"])
                total_elc_demand_annual = pd.DataFrame(columns=["periods", "demand_total_MWh"])
                total_gas_demand_seasonal = pd.DataFrame(columns=["periods", "season_name", "demand_total_MWh_gas"])
                total_gas_demand_annual = pd.DataFrame(columns=["periods", "demand_total_MWh_gas"])
                subtransmission_flows = pd.DataFrame(columns=["periods", "season_name", 
                                                              "flow_to_dc_MWh", "flow_to_distribution_MWh", "flow_total_MWh"])
                subtransmission_demand_seasonal = pd.DataFrame(columns=["periods", "season_name", 
                                                                        "demand_dc_MWh", "demand_distribution_MWh", "demand_total_MWh"])
                subtransmission_demand_seasonal_2040 = pd.DataFrame(columns=["periods", "season_name", 
                                                                             "demand_dc_MWh", "demand_distribution_MWh", "demand_total_MWh"])
                subtransmission_capacity_factor = pd.DataFrame(columns=["periods", "capacity_MW", "annual_flow_MWh", "capacity_factor"])
            
            con.close()
            
            scenario_data[scenario_name] = {
                'annual': annual_prices,
                'seasonal': seasonal_prices,
                'res_demand': res_demand,
                'com_demand': com_demand,
                'com_hc_demand': com_hc_demand,
                'gas_prices': gas_prices,
                'seasonal_gas_prices': seasonal_gas_prices,
                'res_gas_demand': res_gas_demand,
                'com_gas_demand': com_gas_demand,
                'total_elc_demand_seasonal': total_elc_demand_seasonal,
                'total_elc_demand_annual': total_elc_demand_annual,
                'total_gas_demand_seasonal': total_gas_demand_seasonal,
                'total_gas_demand_annual': total_gas_demand_annual,
                'subtransmission_flows': subtransmission_flows,
                'subtransmission_demand_seasonal': subtransmission_demand_seasonal,
                'subtransmission_demand_seasonal_2040': subtransmission_demand_seasonal_2040,
                'subtransmission_capacity_factor': subtransmission_capacity_factor,
                'db_path': str(db_file)
            }
            print(f"  ✓ Loaded {len(annual_prices)} periods, {len(seasonal_prices)} seasonal records")
            print(f"  ✓ Loaded {len(res_demand)} residential electricity demand records")
            print(f"  ✓ Loaded {len(com_demand)} commercial electricity demand records")
        except Exception as e:
            print(f"  ✗ Error processing {scenario_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    return scenario_data


# =========================
# Publication-quality plotting
# =========================

# Generation mix grouping rules (from capacity_plotting.py)
GROUP_RULES = [

    (r"batter(y|ies)",                          "Storage"),
    (r"biomass",                                "Biomass"),
    (r"solar|utilitypv|photovoltaic",           "Solar"),
    (r"offshorewind",                           "Wind – Offshore"),
    (r"onshore_wind|landbasedwind|wind_turbine","Wind – Onshore"),

    (r"hydroelectric|pumped_storage|small_hydroelectric",
                                                "Hydro"),

    # All gas technologies collapsed into one group
    (r"natural_gas|hframe_cc|fframe_ct|ct_|_ice_|gas_steam",
                                                "Natural Gas"),

    (r"conventional_steam_coal|(^|_)coal($|_)", "Coal"),
    (r"nuclear",                                "Nuclear"),
    (r"distributed_generation",                 "Distributed Gen"),

    # Hydrogen if ever needed
    (r"hydrogen",                               "Hydrogen"),
]
def to_category(tech: str) -> str:
    """Categorize technology name into generation category"""
    t = tech.lower()
    for pat, cat in GROUP_RULES:
        if re.search(pat, t):
            return cat
    return "Other"

def get_generation_mix_by_scenario(scenario_data, region="PJMD"):
    """
    Get generation mix (capacity by category) for all scenarios and periods.
    Returns a DataFrame with columns: scenario, period, category, capacity_MW
    """
    all_data = []
    other_techs = set()  # Track technologies categorized as "Other"
    
    for scenario_name, data_dict in scenario_data.items():
        db_path = data_dict.get('db_path')
        if not db_path:
            continue
        
        try:
            con = sqlite3.connect(db_path)
            
            # Query capacity by tech and period
            # Filter by region and sector first
            sql = """
            SELECT tech, t_periods AS period, SUM(capacity) AS capacity
            FROM Output_V_Capacity
            WHERE regions = ? AND sector = 'electricity'
            GROUP BY tech, t_periods
            ORDER BY t_periods, tech;
            """
            
            raw = pd.read_sql_query(sql, con, params=(region,))
            con.close()
            
            if len(raw) == 0:
                continue
            
            # Exclude infrastructure, imports, and unserved_load (not generation technologies)
            exclude_patterns = [
                r"^elec_(distribution|subtransmission)$",
                r"^gas_distribution$",
                r"^import_",
                r"^unserved_load$"
            ]
            exclude_mask = raw["tech"].str.contains("|".join(exclude_patterns), case=False, regex=True)
            raw = raw[~exclude_mask].copy()
            
            if len(raw) == 0:
                continue
            
            # Categorize technologies
            raw["category"] = raw["tech"].map(to_category)
            raw["period"] = pd.to_numeric(raw["period"], errors="coerce")
            
            # Track technologies categorized as "Other" or "Other / Unclassified"
            other_mask = (raw["category"] == "Other") | (raw["category"] == "Other / Unclassified")
            if other_mask.any():
                other_techs_in_scenario = raw.loc[other_mask, "tech"].unique()
                other_techs.update(other_techs_in_scenario)
            
            # Aggregate by category and period
            grouped = raw.groupby(["period", "category"], as_index=False)["capacity"].sum()
            grouped["scenario"] = scenario_name
            
            all_data.append(grouped[["scenario", "period", "category", "capacity"]])
            
        except Exception as e:
            print(f"Warning: Could not load generation mix for {scenario_name}: {e}")
            continue
    
    # Print technologies categorized as "Other" or "Other / Unclassified"
    if len(other_techs) > 0:
        print("\n" + "="*80)
        print("Technologies categorized as 'Other' or 'Other / Unclassified' in generation mix:")
        print("="*80)
        for tech in sorted(other_techs):
            # Show what category it was assigned to
            category = to_category(tech)
            print(f"  - {tech} -> {category}")
        print("="*80 + "\n")
    else:
        print("\nNo technologies categorized as 'Other' or 'Other / Unclassified' found.\n")
    
    if len(all_data) == 0:
        return pd.DataFrame(columns=["scenario", "period", "category", "capacity"])
    
    return pd.concat(all_data, ignore_index=True)


def plot_scenario_comparison(scenario_data):
    """
    Create publication-quality comparison plots.
    """
    require_matplotlib()
    if not scenario_data:
        print("No scenario data to plot!")
        return
    
    # Initialize scenario colors
    _initialize_scenario_colors(scenario_data)
    
    # Prepare data
    all_periods = set()
    for data_dict in scenario_data.values():
        all_periods.update(data_dict['annual']["periods"].tolist())
    all_periods = sorted(all_periods)
    
    # Create comparison dataframe
    comparison_data = []
    for scenario_name, data_dict in scenario_data.items():
        df = data_dict['annual']
        for _, row in df.iterrows():
            comparison_data.append({
                "scenario": scenario_name,
                "period": row["periods"],
                "pbar_bulk": row["pbar_bulk_$perMWh"],
                "pbar_sys": row["pbar_sys_$perMWh"],
                "pbar_res": row["pbar_res_$perMWh"],
                "annual_MWh": row["annual_MWh_total"],
            })
    
    comp_df = pd.DataFrame(comparison_data)
    
    # Get colors for scenarios using specific color palette
    # Sort scenario names consistently to ensure same color assignment
    scenario_names = sorted(list(scenario_data.keys()))
    n_scenarios = len(scenario_names)
    # Colors will be retrieved by scenario name, not index
    
    # Define line styles to distinguish overlapping scenarios
    line_styles = [get_line_style(name) for name in scenario_names]
    
    # Create figure with subplots (wider for gen mix)
    fig = plt.figure(figsize=(20, 6))
    gs = fig.add_gridspec(1, 2, hspace=0.10, wspace=0.05, left=0.06, right=0.97, top=0.90, bottom=0.1)
    
    # Plot 1: Dual-only (Bulk) prices
    ax1 = fig.add_subplot(gs[0, 0])
    for i, scenario_name in enumerate(scenario_names):
        scenario_df = comp_df[comp_df["scenario"] == scenario_name].sort_values("period")
        lw = 1.8 if line_styles[i] == '-' else 2.5
        alpha_val = 0.6 if line_styles[i] == '-' else 0.9
        ax1.plot(
            scenario_df["period"], scenario_df["pbar_bulk"],
            linewidth=lw, color=get_color(scenario_name), linestyle=line_styles[i], alpha=alpha_val,
            label=scenario_name, zorder=3
        )
    ax1.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax1.set_ylabel("Shadow Price ($/MWh)", fontsize=17, fontweight='bold')
    ax1.set_title("(a) System Shadow Price", fontsize=17, fontweight='bold', pad=15)
    ax1.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax1.set_facecolor('#fafafa')
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    legend1 = ax1.legend(loc="best", frameon=True, framealpha=0.95, facecolor='white',
                         edgecolor='gray', fontsize=16, shadow=True)
    legend1.get_frame().set_linewidth(1.2)
    
    # Plot 2: Generation mix by scenario and period (stacked bar chart)
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Get generation mix data
    gen_mix = get_generation_mix_by_scenario(scenario_data, REGION)
    
    if len(gen_mix) > 0:
        # Get all unique categories and periods
        all_categories = sorted(gen_mix["category"].unique())
        all_periods = sorted(gen_mix["period"].unique())
        
        # Create custom color mapping
        # Separate categories into specific colors and others
        category_colors = {}
        other_categories = []
        
        for cat in all_categories:
            cat_lower = cat.lower()
            
            # Specific colors for certain categories
            if "coal" in cat_lower:
                category_colors[cat] = "#000000"  # Black
            elif "natural gas" in cat_lower or ("gas" in cat_lower and "natural" in cat_lower):
                category_colors[cat] = "#808080"  # Grey
            elif "biomass" in cat_lower:
                category_colors[cat] = "#8B4513"  # Brown
            elif "nuclear" in cat_lower:
                category_colors[cat] = "#FFFF00"  # Yellow
            else:
                other_categories.append(cat)
        
        # Sort other categories for consistent color assignment
        other_categories = sorted(other_categories)
        
        # Use plasma colormap for others (excluding the last yellow part)
        if plt is not None and len(other_categories) > 0:
            # Get plasma colormap but exclude the last portion (which is yellow)
            # Use 0 to 0.9 of the colormap range to avoid yellow
            plasma_cmap = plt.get_cmap("plasma")
            n_others = len(other_categories)
            for i, cat in enumerate(other_categories):
                # Map i from [0, n_others-1] to [0, 0.9] to avoid yellow end
                color_val = (i / max(n_others - 1, 1)) * 0.9
                category_colors[cat] = plasma_cmap(color_val)
        else:
            # Fallback colors if matplotlib not available
            for cat in other_categories:
                if "battery" in cat.lower() or "storage" in cat.lower():
                    category_colors[cat] = "#9B59B6"  # Light purple
                else:
                    category_colors[cat] = "#000000"  # Black (for "Other")
        
        # Prepare data for plotting: organize by scenario, then period
        x_positions = []
        x_labels_major = []
        x_labels_minor = []
        bar_data = []  # List of dicts: {category: capacity}
        
        current_x = 0
        for scenario_name in scenario_names:
            scenario_start_x = current_x
            scenario_periods = []
            
            for period in all_periods:
                period_data = gen_mix[
                    (gen_mix["scenario"] == scenario_name) & 
                    (gen_mix["period"] == period)
                ]
                
                if len(period_data) > 0:
                    # Create dict of category -> capacity for this period
                    cat_cap_dict = {}
                    for _, row in period_data.iterrows():
                        cat_cap_dict[row["category"]] = row["capacity"]
                    
                    bar_data.append(cat_cap_dict)
                    x_positions.append(current_x)
                    # Convert year to short format: 2025 -> 2025, 2027 -> 27, 2030 -> 30, etc.
                    period_str = str(int(period))
                    if len(period_str) == 4 and period_str.startswith('20'):
                        # Keep 2025 as is, shorten others
                        if period_str == '2025':
                            x_labels_minor.append('2025')
                        else:
                            year_short = period_str[-2:]
                            x_labels_minor.append(year_short)
                    else:
                        x_labels_minor.append(period_str)
                    scenario_periods.append(current_x)
                    current_x += 1
            
            # Add spacing between scenarios
            if len(scenario_periods) > 0:
                scenario_center = (scenario_start_x + scenario_periods[-1]) / 2
                x_labels_major.append((scenario_center, scenario_name))
                current_x += 0.5  # Add gap between scenarios
        
        # Define plotting order: fossils first (bottom), then nuclear/biomass, then renewables (top)
        def get_category_order(category):
            """Return order priority for stacking: lower number = bottom layer"""
            cat_lower = category.lower()
            # Fossils first (bottom) - order 0-3
            if "coal" in cat_lower:
                return 0
            elif "oil" in cat_lower or "petroleum" in cat_lower:
                return 1
            elif "natural gas" in cat_lower or ("gas" in cat_lower and "natural" in cat_lower):
                return 2
            elif "hydrogen" in cat_lower or "h2" in cat_lower:
                return 3
            # Nuclear and biomass next - order 4-5
            elif "nuclear" in cat_lower:
                return 4
            elif "biomass" in cat_lower:
                return 5
            # Renewables last (top) - order 6+
            elif "solar" in cat_lower:
                return 6
            elif "wind" in cat_lower and "offshore" in cat_lower:
                return 7
            elif "wind" in cat_lower:
                return 8
            elif "hydro" in cat_lower:
                return 9
            elif "distributed" in cat_lower:
                return 10
            elif "battery" in cat_lower or "storage" in cat_lower:
                return 11
            else:
                return 12  # Other at the very top
        
        # Sort categories by plotting order
        ordered_categories = sorted(all_categories, key=get_category_order)
        
        # Filter out "Other" from categories to exclude from legend
        ordered_categories = [cat for cat in ordered_categories if cat.lower() != "other"]
        
        # Plot stacked bars in the specified order
        if len(bar_data) > 0:
            bottoms = np.zeros(len(bar_data))
            for cat in ordered_categories:
                values = [d.get(cat, 0.0) for d in bar_data]
                ax2.bar(
                    x_positions,
                    values,
                    bottom=bottoms,
                    label=cat,
                    color=category_colors[cat],
                    edgecolor="none",
                    width=0.8
                )
                bottoms += np.array(values)
        
        # Set x-axis labels
        ax2.set_xticks(x_positions)
        ax2.set_xticklabels(x_labels_minor, fontsize=13)
        
        # Add major tick labels (scenario names) at the top
        ax2_twin = ax2.twiny()
        ax2_twin.set_xlim(ax2.get_xlim())
        major_ticks = [pos for pos, _ in x_labels_major]
        major_labels = [label for _, label in x_labels_major]
        ax2_twin.set_xticks(major_ticks)
        ax2_twin.set_xticklabels(major_labels, fontsize=12, fontweight='bold')
        ax2_twin.tick_params(axis='x', length=0, labelsize=12)
        
        ax2.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
        ax2.set_ylabel("Installed Capacity (MW)", fontsize=17, fontweight='bold')
        ax2.set_title("(b) Generation Mix by Scenario and Period", fontsize=17, fontweight='bold', pad=15)
        ax2.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-', axis='y')
        ax2.set_facecolor('#fafafa')
        
        # Increase ylim to fit legend within the plot
        current_ylim = ax2.get_ylim()
        max_capacity = max([sum(d.values()) for d in bar_data]) if bar_data else 0
        if max_capacity > 0:
            ax2.set_ylim(0, max_capacity * 1.5)  # Increased ymax for more space
        
        # Legend for categories - 3 columns, within plot rectangle
        legend2 = ax2.legend(loc="upper left", frameon=True, framealpha=0.95, 
                            facecolor='white', edgecolor='gray', fontsize=16, 
                            shadow=True, ncol=3)
        legend2.get_frame().set_linewidth(1.2)
    else:
        ax2.text(0.5, 0.5, "No generation mix data available", 
                ha='center', va='center', transform=ax2.transAxes, fontsize=16)
        ax2.set_title("(b) Generation Mix by Scenario and Period", fontsize=17, fontweight='bold', pad=15)
        ax2.set_facecolor('#fafafa')
    
    # Save figure to output directory (v5: real annual prices)
    fig.savefig(OUTPUT_DIR / "system_shadow_price_and_generation_mix.png", dpi=300, bbox_inches='tight')
    print(f"Saved figure: {OUTPUT_DIR / 'system_shadow_price_and_generation_mix.png'}")
    plt.show()


def _season_index(s):
    """Helper to sort seasons by index (p1, p2, p3, etc.)"""
    s = str(s)
    if s.lower().startswith("p"):
        tail = s[1:]
        try:
            return int(tail)
        except ValueError:
            return 10**9
    return 10**9


def _set_season_xticks(ax):
    """Set x-axis ticks for seasonal (week) panels (legacy; use _set_season_xticks_like_d_f for consistency)."""
    xmax = ax.get_xlim()[1]
    n = int(round(xmax)) + 1
    if n <= 0:
        return
    step = max(1, n // 10)
    indices = list(range(0, n, step))
    if indices and indices[-1] != n - 1:
        indices.append(n - 1)
    if FixedLocator is not None and indices:
        ax.xaxis.set_major_locator(FixedLocator(indices))
    ax.set_xticklabels([str(i) for i in indices], rotation=45, ha='right', fontsize=14)


def _set_season_xticks_like_d_f(ax, seasons_list):
    """Set x-axis ticks like panels (d) and (f): 1–52 with every 3rd tick for consistency."""
    if not seasons_list:
        return
    unique_seasons = sorted(seasons_list, key=_season_index)
    x_tick_indices = np.arange(len(unique_seasons))[::3]
    x_tick_labels = []
    for i in x_tick_indices:
        season = unique_seasons[i]
        if str(season).lower().startswith('p'):
            week_num = str(season)[1:]
            x_tick_labels.append(week_num)
        else:
            x_tick_labels.append(str(season))
    if FixedLocator is not None and len(x_tick_indices) > 0:
        ax.xaxis.set_major_locator(FixedLocator(x_tick_indices))
    ax.set_xticklabels(x_tick_labels, rotation=45, ha='right', fontweight='medium', fontsize=16)


def smooth_data(data, window_size=5):
    """
    Apply a simple moving average smoothing to data.
    Handles NaN values gracefully.
    
    Args:
        data: list or array of values
        window_size: size of the moving average window (default 5)
    
    Returns:
        Smoothed data as numpy array
    """
    data = np.array(data, dtype=float)
    smoothed = np.full_like(data, np.nan)
    
    half_window = window_size // 2
    
    for i in range(len(data)):
        start = max(0, i - half_window)
        end = min(len(data), i + half_window + 1)
        window = data[start:end]
        valid = window[np.isfinite(window)]
        if len(valid) > 0:
            smoothed[i] = np.mean(valid)
    
    return smoothed


def plot_residential_and_commercial_utility_bills_comparison(scenario_data):
    """
    Create a combined figure showing residential and commercial utility bills.
    Top row (3 panels): Residential bills (a-c)
    Bottom row (3 panels): Commercial bills (d-f)
    """
    require_matplotlib()
    if not scenario_data:
        print("No scenario data to plot!")
        return
    
    # Initialize scenario colors
    _initialize_scenario_colors(scenario_data)
    
    print("Creating residential and commercial utility bills comparison plots...")
    
    # Sort scenario names consistently to ensure same color assignment
    scenario_names = sorted(list(scenario_data.keys()))
    n_scenarios = len(scenario_names)
    # Colors will be retrieved by scenario name, not index
    
    # Use global get_line_style function
    line_styles = [get_line_style(name) for name in scenario_names]
    
    # Prepare data: aggregate seasonal bills to annual totals for both residential and commercial
    res_annual_elec_bills = {}
    res_annual_gas_bills = {}
    res_annual_total_bills = {}
    com_annual_elec_bills = {}
    com_annual_gas_bills = {}
    com_annual_total_bills = {}
    
    for scenario_name in scenario_names:
        # Residential data
        res_demand = scenario_data[scenario_name]['res_demand']
        res_gas_demand = scenario_data[scenario_name]['res_gas_demand']
        # Commercial data
        com_demand = scenario_data[scenario_name]['com_demand']
        com_gas_demand = scenario_data[scenario_name]['com_gas_demand']
        # Shared data
        seasonal_prices = scenario_data[scenario_name]['seasonal']
        gas_prices = scenario_data[scenario_name]['gas_prices']
        annual_prices = scenario_data[scenario_name]['annual']
        
        # Calculate residential annual electricity bills
        res_elec_bills_by_period = []
        for period in annual_prices["periods"].unique():
            period_annual = annual_prices[annual_prices["periods"] == period]
            period_res_demand = res_demand[res_demand["periods"] == period]
            
            if len(period_annual) > 0 and len(period_res_demand) > 0:
                res_price = period_annual["pbar_res_$perMWh"].iloc[0] if "pbar_res_$perMWh" in period_annual.columns else 0.0
                total_elec_demand = period_res_demand["demand_total_MWh"].sum()
                elec_bill = total_elec_demand * res_price
                
                # Debug output - print for all scenarios to compare
                print(f"DEBUG BILL CALC: {scenario_name[:35]:<35} Period {period}: Price=${res_price:>8,.2f}/MWh, Demand={total_elec_demand:>12,.0f} MWh, Bill=${elec_bill/1e6:>10,.2f}M")
                
                res_elec_bills_by_period.append({
                    "periods": period,
                    "elec_bill_M": elec_bill / 1e6
                })
        
        # Calculate residential annual gas bills
        if len(res_gas_demand) > 0:
            res_annual_gas_demand = res_gas_demand.groupby("periods", as_index=False)["demand_total_MWh_gas"].sum()
        else:
            res_annual_gas_demand = pd.DataFrame(columns=["periods", "demand_total_MWh_gas"])
        
        res_gas_bills_by_period = []
        for period in annual_prices["periods"].unique():
            period_gas_prices = gas_prices[gas_prices["periods"] == period] if len(gas_prices) > 0 else pd.DataFrame()
            period_annual_gas_demand = res_annual_gas_demand[res_annual_gas_demand["periods"] == period] if len(res_annual_gas_demand) > 0 else pd.DataFrame()
            
            if len(period_gas_prices) > 0 and len(period_annual_gas_demand) > 0:
                res_gas_price = period_gas_prices["pbar_enduse_$perUnit"].iloc[0]
                total_gas_demand = period_annual_gas_demand["demand_total_MWh_gas"].iloc[0]
                gas_bill = total_gas_demand * res_gas_price if res_gas_price > 0 and total_gas_demand > 0 else 0.0
                res_gas_bills_by_period.append({
                    "periods": period,
                    "gas_bill_M": gas_bill / 1e6
                })
            elif len(period_annual_gas_demand) > 0:
                res_gas_bills_by_period.append({
                    "periods": period,
                    "gas_bill_M": 0.0
                })
        
        # Calculate commercial annual electricity bills
        com_elec_bills_by_period = []
        for period in annual_prices["periods"].unique():
            period_annual = annual_prices[annual_prices["periods"] == period]
            period_com_demand = com_demand[com_demand["periods"] == period]
            
            if len(period_annual) > 0 and len(period_com_demand) > 0:
                com_price = period_annual["pbar_com_$perMWh"].iloc[0] if "pbar_com_$perMWh" in period_annual.columns else 0.0
                total_elec_demand = period_com_demand["demand_total_MWh"].sum()
                elec_bill = total_elec_demand * com_price
                
                com_elec_bills_by_period.append({
                    "periods": period,
                    "elec_bill_M": elec_bill / 1e6
                })
        
        # Calculate commercial annual gas bills
        if len(com_gas_demand) > 0:
            com_annual_gas_demand = com_gas_demand.groupby("periods", as_index=False)["demand_total_MWh_gas"].sum()
        else:
            com_annual_gas_demand = pd.DataFrame(columns=["periods", "demand_total_MWh_gas"])
        
        com_gas_bills_by_period = []
        for period in annual_prices["periods"].unique():
            period_gas_prices = gas_prices[gas_prices["periods"] == period] if len(gas_prices) > 0 else pd.DataFrame()
            period_annual_gas_demand = com_annual_gas_demand[com_annual_gas_demand["periods"] == period] if len(com_annual_gas_demand) > 0 else pd.DataFrame()
            
            if len(period_gas_prices) > 0 and len(period_annual_gas_demand) > 0:
                com_gas_price = period_gas_prices["pbar_enduse_$perUnit"].iloc[0]
                total_gas_demand = period_annual_gas_demand["demand_total_MWh_gas"].iloc[0]
                gas_bill = total_gas_demand * com_gas_price if com_gas_price > 0 and total_gas_demand > 0 else 0.0
                com_gas_bills_by_period.append({
                    "periods": period,
                    "gas_bill_M": gas_bill / 1e6
                })
            elif len(period_annual_gas_demand) > 0:
                com_gas_bills_by_period.append({
                    "periods": period,
                    "gas_bill_M": 0.0
                })
        
        # Create DataFrames for residential
        res_elec_df = pd.DataFrame(res_elec_bills_by_period)
        res_gas_df = pd.DataFrame(res_gas_bills_by_period)
        
        if len(res_elec_df) > 0:
            res_annual_elec_bills[scenario_name] = res_elec_df.sort_values("periods")
        else:
            res_annual_elec_bills[scenario_name] = pd.DataFrame(columns=["periods", "elec_bill_M"])
        
        if len(res_gas_df) > 0:
            res_annual_gas_bills[scenario_name] = res_gas_df.sort_values("periods")
        else:
            res_annual_gas_bills[scenario_name] = pd.DataFrame(columns=["periods", "gas_bill_M"])
        
        if len(res_elec_df) > 0 and len(res_gas_df) > 0:
            merged = res_elec_df.merge(res_gas_df, on="periods", how="outer").fillna(0.0)
            merged["total_bill_M"] = merged["elec_bill_M"] + merged["gas_bill_M"]
            res_annual_total_bills[scenario_name] = merged.sort_values("periods")
        else:
            res_annual_total_bills[scenario_name] = pd.DataFrame(columns=["periods", "total_bill_M"])
        
        # Create DataFrames for commercial
        com_elec_df = pd.DataFrame(com_elec_bills_by_period)
        com_gas_df = pd.DataFrame(com_gas_bills_by_period)
        
        if len(com_elec_df) > 0:
            com_annual_elec_bills[scenario_name] = com_elec_df.sort_values("periods")
        else:
            com_annual_elec_bills[scenario_name] = pd.DataFrame(columns=["periods", "elec_bill_M"])
        
        if len(com_gas_df) > 0:
            com_annual_gas_bills[scenario_name] = com_gas_df.sort_values("periods")
        else:
            com_annual_gas_bills[scenario_name] = pd.DataFrame(columns=["periods", "gas_bill_M"])
        
        if len(com_elec_df) > 0 and len(com_gas_df) > 0:
            merged = com_elec_df.merge(com_gas_df, on="periods", how="outer").fillna(0.0)
            merged["total_bill_M"] = merged["elec_bill_M"] + merged["gas_bill_M"]
            com_annual_total_bills[scenario_name] = merged.sort_values("periods")
        else:
            com_annual_total_bills[scenario_name] = pd.DataFrame(columns=["periods", "total_bill_M"])
    
    # Create figure with 2 rows, 3 columns (6 panels total) + space for legend
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.10, wspace=0.05, left=0.06, right=0.97, top=0.90, bottom=0.12, height_ratios=[1, 1, 0.15])
    
    # ========== TOP ROW: RESIDENTIAL PANELS — col order: Total, Electricity, Gas ==========
    # Panel (a): Total residential utility bills
    ax1 = fig.add_subplot(gs[0, 0])
    for i, scenario_name in enumerate(scenario_names):
        bills_df = res_annual_total_bills[scenario_name]
        if len(bills_df) > 0:
            ax1.plot(
                bills_df["periods"], bills_df["total_bill_M"],
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    ax1.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax1.set_ylabel("Annual Bill (M$)", fontsize=17, fontweight='bold')
    ax1.set_title("(a) Total Residential Utility Bills", fontsize=17, fontweight='bold', pad=15)
    ax1.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax1.set_facecolor('#fafafa')
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # Panel (b): Residential electricity bills (col 2)
    ax2 = fig.add_subplot(gs[0, 1])
    for i, scenario_name in enumerate(scenario_names):
        bills_df = res_annual_elec_bills[scenario_name]
        if len(bills_df) > 0:
            ax2.plot(
                bills_df["periods"], bills_df["elec_bill_M"],
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    ax2.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax2.set_ylabel("Annual Bill (M$)", fontsize=17, fontweight='bold')
    ax2.set_title("(b) Residential Electricity Bills", fontsize=17, fontweight='bold', pad=15)
    ax2.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax2.set_facecolor('#fafafa')
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # Panel (c): Residential gas bills (col 3)
    ax3 = fig.add_subplot(gs[0, 2])
    for i, scenario_name in enumerate(scenario_names):
        bills_df = res_annual_gas_bills[scenario_name]
        if len(bills_df) > 0:
            ax3.plot(
                bills_df["periods"], bills_df["gas_bill_M"],
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    ax3.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax3.set_ylabel("Annual Bill (M$)", fontsize=17, fontweight='bold')
    ax3.set_title("(c) Residential Gas Bills", fontsize=17, fontweight='bold', pad=15)
    ax3.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax3.set_facecolor('#fafafa')
    ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # ========== BOTTOM ROW: COMMERCIAL PANELS — col order: Total, Electricity, Gas ==========
    # Panel (d): Total commercial utility bills
    ax4 = fig.add_subplot(gs[1, 0])
    for i, scenario_name in enumerate(scenario_names):
        bills_df = com_annual_total_bills[scenario_name]
        if len(bills_df) > 0:
            ax4.plot(
                bills_df["periods"], bills_df["total_bill_M"],
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    ax4.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax4.set_ylabel("Annual Bill (M$)", fontsize=17, fontweight='bold')
    ax4.set_title("(d) Total Commercial Utility Bills", fontsize=17, fontweight='bold', pad=15)
    ax4.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax4.set_facecolor('#fafafa')
    ax4.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # Panel (e): Commercial electricity bills (col 2)
    ax5 = fig.add_subplot(gs[1, 1])
    for i, scenario_name in enumerate(scenario_names):
        bills_df = com_annual_elec_bills[scenario_name]
        if len(bills_df) > 0:
            ax5.plot(
                bills_df["periods"], bills_df["elec_bill_M"],
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    ax5.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax5.set_ylabel("Annual Bill (M$)", fontsize=17, fontweight='bold')
    ax5.set_title("(e) Commercial Electricity Bills", fontsize=17, fontweight='bold', pad=15)
    ax5.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax5.set_facecolor('#fafafa')
    ax5.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # Panel (f): Commercial gas bills (col 3)
    ax6 = fig.add_subplot(gs[1, 2])
    for i, scenario_name in enumerate(scenario_names):
        bills_df = com_annual_gas_bills[scenario_name]
        if len(bills_df) > 0:
            ax6.plot(
                bills_df["periods"], bills_df["gas_bill_M"],
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    ax6.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax6.set_ylabel("Annual Bill (M$)", fontsize=17, fontweight='bold')
    ax6.set_title("(f) Commercial Gas Bills", fontsize=17, fontweight='bold', pad=15)
    ax6.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax6.set_facecolor('#fafafa')
    ax6.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # Same y-axis per row, starting from zero
    y0_min = min(ax1.get_ylim()[0], ax2.get_ylim()[0], ax3.get_ylim()[0])
    y0_max = max(ax1.get_ylim()[1], ax2.get_ylim()[1], ax3.get_ylim()[1])
    y0_min = 0
    ax1.set_ylim(y0_min, y0_max)
    ax2.set_ylim(y0_min, y0_max)
    ax3.set_ylim(y0_min, y0_max)
    y1_min = min(ax4.get_ylim()[0], ax5.get_ylim()[0], ax6.get_ylim()[0])
    y1_max = max(ax4.get_ylim()[1], ax5.get_ylim()[1], ax6.get_ylim()[1])
    y1_min = 0
    ax4.set_ylim(y1_min, y1_max)
    ax5.set_ylim(y1_min, y1_max)
    ax6.set_ylim(y1_min, y1_max)
    
    # Add 2035-2040 zoom inset in each panel (larger insets, with zoom-region rectangle + connectors)
    zoom_xlim = (2035, 2040)
    
    def add_zoom_inset(parent_ax, bills_dict, value_col, scenario_names, line_styles, loc="upper right"):
        if inset_axes is None:
            return
        inset_kw = dict(width="48%", height="48%", loc=loc, borderpad=1.2)
        axins = inset_axes(parent_ax, **inset_kw)
        axins.set_facecolor("white")
        for spine in axins.spines.values():
            spine.set_edgecolor("gray")
            spine.set_linewidth(1.2)
        for i, scenario_name in enumerate(scenario_names):
            df = bills_dict.get(scenario_name, pd.DataFrame())
            if len(df) == 0:
                continue
            mask = (df["periods"] >= zoom_xlim[0]) & (df["periods"] <= zoom_xlim[1])
            sub = df.loc[mask]
            if len(sub) > 0:
                axins.plot(
                    sub["periods"], sub[value_col],
                    linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name),
                    linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9), zorder=3
                )
        axins.set_xlim(zoom_xlim)
        axins.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
        axins.grid(True, which='major', alpha=0.4, linewidth=0.6)
        axins.tick_params(labelsize=13)
        if mark_inset is not None:
            mark_inset(parent_ax, axins, loc1=2, loc2=4, fc="none", ec="0.5", linewidth=1.2, linestyle="--")
    
    add_zoom_inset(ax1, res_annual_total_bills, "total_bill_M", scenario_names, line_styles, loc="lower right")
    add_zoom_inset(ax2, res_annual_elec_bills, "elec_bill_M", scenario_names, line_styles, loc="lower right")
    add_zoom_inset(ax3, res_annual_gas_bills, "gas_bill_M", scenario_names, line_styles, loc="upper right")
    add_zoom_inset(ax4, com_annual_total_bills, "total_bill_M", scenario_names, line_styles, loc="lower right")
    add_zoom_inset(ax5, com_annual_elec_bills, "elec_bill_M", scenario_names, line_styles, loc="lower right")
    add_zoom_inset(ax6, com_annual_gas_bills, "gas_bill_M", scenario_names, line_styles, loc="upper right")
    
    # Universal legend below bottom row (brought up to avoid x-axis overlap)
    ax_legend = fig.add_subplot(gs[2, :])
    ax_legend.axis('off')
    # Create legend handles from first axis
    handles, labels = ax1.get_legend_handles_labels()
    legend = ax_legend.legend(handles, labels, loc='center', frameon=True, framealpha=0.95,
                              facecolor='white', edgecolor='gray', fontsize=16, shadow=True,
                              ncol=len(scenario_names), mode='expand')
    legend.get_frame().set_linewidth(1.2)
    
    # Vertical line between col 1 (Total) and col 2 (components): black, from bottom to almost top (position between earlier left and current)
    try:
        from matplotlib.lines import Line2D
        pos_ax2 = ax2.get_position()
        x_line = pos_ax2.x0 - 0.040
        y_top = 0.98
        y_bottom = 0.08
        line = Line2D([x_line, x_line], [y_bottom, y_top], transform=fig.transFigure, color='black', linewidth=1.5, linestyle='-', zorder=10)
        fig.add_artist(line)
    except Exception:
        pass
    
    # Save figure to output directory (v5: real annual prices)
    fig.savefig(OUTPUT_DIR / "residential_and_commercial_utility_bills_comparison.png", dpi=300, bbox_inches='tight')
    print(f"Saved figure: {OUTPUT_DIR / 'residential_and_commercial_utility_bills_comparison.png'}")
    plt.show()


def plot_commercial_utility_bills_comparison(scenario_data):
    """
    Create a separate figure showing commercial utility bills (electricity and gas separately)
    and total utility bills comparison across scenarios.
    """
    require_matplotlib()
    if not scenario_data:
        print("No scenario data to plot!")
        return
    
    print("Creating commercial utility bills comparison plots...")
    
    # Sort scenario names consistently to ensure same color assignment
    scenario_names = sorted(list(scenario_data.keys()))
    n_scenarios = len(scenario_names)
    # Colors will be retrieved by scenario name, not index
    
    # Define line styles (purple = dotted; BAU HP = solid; other High HP = dashed)
    def get_line_style(scenario_name):
        name_upper = scenario_name.upper()
        if "LOW IDC" in name_upper and "HIGH HP" in name_upper:
            return ':'   # dotted for purple (Low IDC + High HP)
        if "BAU HP" in name_upper:
            return '-'  # solid for BAU HP
        return '--'     # dashed for other High HP
    line_styles = [get_line_style(name) for name in scenario_names]
    
    # Prepare data: aggregate seasonal bills to annual totals
    annual_elec_bills = {}
    annual_gas_bills = {}
    annual_total_bills = {}
    
    for scenario_name in scenario_names:
        com_demand = scenario_data[scenario_name]['com_demand']
        com_gas_demand = scenario_data[scenario_name]['com_gas_demand']
        seasonal_prices = scenario_data[scenario_name]['seasonal']
        gas_prices = scenario_data[scenario_name]['gas_prices']
        annual_prices = scenario_data[scenario_name]['annual']
        
        # Calculate annual electricity bills
        # Using average price × total demand (flat-rate equivalent)
        elec_bills_by_period = []
        for period in annual_prices["periods"].unique():
            period_annual = annual_prices[annual_prices["periods"] == period]
            period_com_demand = com_demand[com_demand["periods"] == period]
            
            if len(period_annual) > 0 and len(period_com_demand) > 0:
                # Use annual average commercial price (unweighted average across all time blocks)
                com_price = period_annual["pbar_com_$perMWh"].iloc[0] if "pbar_com_$perMWh" in period_annual.columns else 0.0
                total_elec_demand = period_com_demand["demand_total_MWh"].sum()
                elec_bill = total_elec_demand * com_price
                
                elec_bills_by_period.append({
                    "periods": period,
                    "elec_bill_M": elec_bill / 1e6
                })
        
        # Calculate annual gas bills
        # Aggregate seasonal gas demand to annual totals first
        if len(com_gas_demand) > 0:
            annual_gas_demand = com_gas_demand.groupby("periods", as_index=False)["demand_total_MWh_gas"].sum()
        else:
            annual_gas_demand = pd.DataFrame(columns=["periods", "demand_total_MWh_gas"])
        
        gas_bills_by_period = []
        for period in annual_prices["periods"].unique():
            period_gas_prices = gas_prices[gas_prices["periods"] == period] if len(gas_prices) > 0 else pd.DataFrame()
            period_annual_gas_demand = annual_gas_demand[annual_gas_demand["periods"] == period] if len(annual_gas_demand) > 0 else pd.DataFrame()
            
            if len(period_gas_prices) > 0 and len(period_annual_gas_demand) > 0:
                com_gas_price = period_gas_prices["pbar_enduse_$perUnit"].iloc[0]
                total_gas_demand = period_annual_gas_demand["demand_total_MWh_gas"].iloc[0]
                gas_bill = total_gas_demand * com_gas_price if com_gas_price > 0 and total_gas_demand > 0 else 0.0
                gas_bills_by_period.append({
                    "periods": period,
                    "gas_bill_M": gas_bill / 1e6
                })
            elif len(period_annual_gas_demand) > 0:
                # Has demand but no price - set bill to 0
                gas_bills_by_period.append({
                    "periods": period,
                    "gas_bill_M": 0.0
                })
        
        elec_df = pd.DataFrame(elec_bills_by_period)
        gas_df = pd.DataFrame(gas_bills_by_period)
        
        if len(elec_df) > 0:
            annual_elec_bills[scenario_name] = elec_df.sort_values("periods")
        else:
            annual_elec_bills[scenario_name] = pd.DataFrame(columns=["periods", "elec_bill_M"])
        
        if len(gas_df) > 0:
            annual_gas_bills[scenario_name] = gas_df.sort_values("periods")
        else:
            annual_gas_bills[scenario_name] = pd.DataFrame(columns=["periods", "gas_bill_M"])
        
        # Total bills
        if len(elec_df) > 0 and len(gas_df) > 0:
            merged = elec_df.merge(gas_df, on="periods", how="outer").fillna(0.0)
            merged["total_bill_M"] = merged["elec_bill_M"] + merged["gas_bill_M"]
            annual_total_bills[scenario_name] = merged.sort_values("periods")
        else:
            annual_total_bills[scenario_name] = pd.DataFrame(columns=["periods", "total_bill_M"])
    
    # Create figure with 3 subplots — col order: Total, Electricity, Gas
    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(1, 3, hspace=0.10, wspace=0.05, left=0.06, right=0.97, top=0.90, bottom=0.1)
    
    # Plot 1: Total utility bills (electricity + gas)
    ax1 = fig.add_subplot(gs[0, 0])
    for i, scenario_name in enumerate(scenario_names):
        bills_df = annual_total_bills[scenario_name]
        if len(bills_df) > 0:
            ax1.plot(
                bills_df["periods"], bills_df["total_bill_M"],
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    ax1.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax1.set_ylabel("Total Commercial Utility Bill (M$)", fontsize=17, fontweight='bold')
    ax1.set_title("(a) Total Utility Bills (Elec + Gas)", fontsize=17, fontweight='bold', pad=15)
    ax1.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax1.set_facecolor('#fafafa')
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    legend1 = ax1.legend(loc="best", frameon=True, framealpha=0.95, facecolor='white',
                         edgecolor='gray', fontsize=16, shadow=True)
    legend1.get_frame().set_linewidth(1.2)
    
    # Plot 2: Electricity bills (col 2)
    ax2 = fig.add_subplot(gs[0, 1])
    for i, scenario_name in enumerate(scenario_names):
        bills_df = annual_elec_bills[scenario_name]
        if len(bills_df) > 0:
            ax2.plot(
                bills_df["periods"], bills_df["elec_bill_M"],
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    ax2.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax2.set_ylabel("Commercial Electricity Bill (M$)", fontsize=17, fontweight='bold')
    ax2.set_title("(b) Commercial Electricity Bills", fontsize=17, fontweight='bold', pad=15)
    ax2.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax2.set_facecolor('#fafafa')
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    legend2 = ax2.legend(loc="best", frameon=True, framealpha=0.95, facecolor='white',
                         edgecolor='gray', fontsize=16, shadow=True)
    legend2.get_frame().set_linewidth(1.2)
    
    # Plot 3: Gas bills (col 3)
    ax3 = fig.add_subplot(gs[0, 2])
    for i, scenario_name in enumerate(scenario_names):
        bills_df = annual_gas_bills[scenario_name]
        if len(bills_df) > 0:
            ax3.plot(
                bills_df["periods"], bills_df["gas_bill_M"],
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    ax3.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax3.set_ylabel("Commercial Gas Bill (M$)", fontsize=17, fontweight='bold')
    ax3.set_title("(c) Commercial Gas Bills", fontsize=17, fontweight='bold', pad=15)
    ax3.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax3.set_facecolor('#fafafa')
    ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    legend3 = ax3.legend(loc="best", frameon=True, framealpha=0.95, facecolor='white',
                         edgecolor='gray', fontsize=16, shadow=True)
    legend3.get_frame().set_linewidth(1.2)
    
    # Same y-axis for all three panels
    y_min = min(ax1.get_ylim()[0], ax2.get_ylim()[0], ax3.get_ylim()[0])
    y_max = max(ax1.get_ylim()[1], ax2.get_ylim()[1], ax3.get_ylim()[1])
    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)
    ax3.set_ylim(y_min, y_max)
    
    # Vertical line between col 1 (Total) and col 2 (components)
    try:
        from matplotlib.lines import Line2D
        x_line = ax2.get_position().x0
        line = Line2D([x_line, x_line], [0, 1], transform=fig.transFigure, color='gray', linewidth=1.5, linestyle='-', zorder=10)
        fig.add_artist(line)
    except Exception:
        pass
    
    # Save figure to output directory (v5: real annual prices)
    fig.savefig(OUTPUT_DIR / "commercial_utility_bills_comparison.png", dpi=300, bbox_inches='tight')
    print(f"Saved figure: {OUTPUT_DIR / 'commercial_utility_bills_comparison.png'}")
    plt.show()


def plot_demand_load_shapes(scenario_data):
    """
    Demand load shapes figure: 6 panels (2 new on top + 4 original).
    (a) Seasonal HC elec + gas (Res+Com summed), BAU vs High HP — 4 lines.
    (b) HC elec + IDC load seasonal, High vs Conservative.
    (c) Annual ELC load, (d) Seasonal ELC load 2040, (e) Annual GAS load, (f) Seasonal GAS load 2040.
    """
    require_matplotlib()
    if not scenario_data:
        print("No scenario data to plot!")
        return
    
    print("Creating demand load shapes figure...")
    
    scenario_names = sorted(list(scenario_data.keys()))
    line_styles = [get_line_style(name) for name in scenario_names]
    # Period for panels (c)–(f): 2030 (match subtrans capacity fig). Panels (a) and (b): 2040
    SEASONAL_PERIOD = 2030
    SEASONAL_PERIOD_AB = 2040
    
    # Load weekly High HP / BAU HP ratios for panels (a) and (b) — High HP elec = BAU HP elec * ratio
    ratio_csv = OUTPUT_DIR / "scenario_ratio_weekly.csv"
    ratio_by_week = {}
    if ratio_csv.exists():
        try:
            ratio_df = pd.read_csv(ratio_csv)
            week_col = "week" if "week" in ratio_df.columns else ratio_df.columns[0]
            ratio_col = [c for c in ratio_df.columns if c != week_col and ("High HP" in c or "ratio" in c.lower())]
            if not ratio_col:
                ratio_col = [c for c in ratio_df.columns if c != week_col]
            if ratio_col:
                for _, row in ratio_df.iterrows():
                    w = int(round(float(row[week_col])))
                    ratio_by_week[w] = float(row[ratio_col[0]])
        except Exception as e:
            print(f"Warning: Could not load scenario_ratio_weekly.csv: {e}")
    
    def get_ratio_for_season(season_name):
        w = _season_index(season_name)
        return ratio_by_week.get(w, 1.0)
    
    # Scenario selection for new panels (a) and (b)
    bau_hp_name = next((s for s in scenario_names if "High IDC" in s and "BAU HP" in s), None)
    high_hp_name = next((s for s in scenario_names if "High IDC" in s and "High HP" in s), None)
    high_dc_name = bau_hp_name or next((s for s in scenario_names if "High IDC" in s), None)
    conservative_name = next((s for s in scenario_names if "Low IDC" in s and "BAU HP" in s), None) or next((s for s in scenario_names if "Low IDC" in s), None)
    
    fig = plt.figure(figsize=(18, 16))
    gs = fig.add_gridspec(4, 2, hspace=0.08, wspace=0.05, left=0.06, right=0.97, top=0.94, bottom=0.06, height_ratios=[1, 1, 1, 0.1])
    
    # ---------- Panel (a): Seasonal HC elec + gas (Res+Com summed). BAU from file; High HP elec = BAU * CSV ratios ----------
    ax_a = fig.add_subplot(gs[0, 0])
    bau_hc_by_season = None
    bau_seasons_sorted = None
    # BAU HP: read from file, plot Elec and Gas
    if bau_hp_name and bau_hp_name in scenario_data:
        d = scenario_data[bau_hp_name]
        res = d.get('res_demand', pd.DataFrame())
        com = d.get('com_demand', pd.DataFrame())
        com_hc = d.get('com_hc_demand', pd.DataFrame())
        res_gas = d.get('res_gas_demand', pd.DataFrame())
        com_gas = d.get('com_gas_demand', pd.DataFrame())
        res_p = res[res["periods"] == SEASONAL_PERIOD_AB].copy() if len(res) > 0 else pd.DataFrame()
        com_p = com[com["periods"] == SEASONAL_PERIOD_AB].copy() if len(com) > 0 else pd.DataFrame()
        com_hc_p = com_hc[com_hc["periods"] == SEASONAL_PERIOD_AB].copy() if len(com_hc) > 0 else pd.DataFrame()
        res_gas_p = res_gas[res_gas["periods"] == SEASONAL_PERIOD_AB].copy() if len(res_gas) > 0 else pd.DataFrame()
        com_gas_p = com_gas[com_gas["periods"] == SEASONAL_PERIOD_AB].copy() if len(com_gas) > 0 else pd.DataFrame()
        if len(res_p) > 0 or len(com_p) > 0 or len(res_gas_p) > 0 or len(com_gas_p) > 0:
            hc_by_season = {}
            for _, row in res_p.iterrows():
                s = row["season_name"]
                hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_HC_MWh", 0)
            if len(com_hc_p) > 0:
                for _, row in com_hc_p.iterrows():
                    s = row["season_name"]
                    hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_HC_MWh", 0)
            else:
                for _, row in com_p.iterrows():
                    s = row["season_name"]
                    hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_total_MWh", 0)
            bau_seasons_sorted = sorted(hc_by_season.keys(), key=_season_index)
            bau_hc_by_season = hc_by_season
            x_vals = np.arange(len(bau_seasons_sorted))
            ax_a.plot(x_vals, np.array([hc_by_season[s] for s in bau_seasons_sorted]) / 1e6,
                      color=get_color(bau_hp_name), linestyle='-', linewidth=2, label="Elec (BAU HP)", zorder=3)
            gas_by_season = {}
            for _, row in res_gas_p.iterrows():
                s = row["season_name"]
                gas_by_season[s] = gas_by_season.get(s, 0) + row.get("demand_total_MWh_gas", 0)
            for _, row in com_gas_p.iterrows():
                s = row["season_name"]
                gas_by_season[s] = gas_by_season.get(s, 0) + row.get("demand_total_MWh_gas", 0)
            if gas_by_season:
                seasons_g = sorted(gas_by_season.keys(), key=_season_index)
                xg = np.arange(len(seasons_g))
                ax_a.plot(xg, np.array([gas_by_season[s] for s in seasons_g]) / 1e6,
                          color=get_color(bau_hp_name), linestyle='--', linewidth=2, label="Gas (BAU HP)", zorder=3)
    # High HP: Elec = BAU elec * weekly ratios from CSV; Gas from file (2040)
    if high_hp_name and high_hp_name in scenario_data:
        d = scenario_data[high_hp_name]
        res_gas = d.get('res_gas_demand', pd.DataFrame())
        com_gas = d.get('com_gas_demand', pd.DataFrame())
        res_gas_p = res_gas[res_gas["periods"] == SEASONAL_PERIOD_AB].copy() if len(res_gas) > 0 else pd.DataFrame()
        com_gas_p = com_gas[com_gas["periods"] == SEASONAL_PERIOD_AB].copy() if len(com_gas) > 0 else pd.DataFrame()
        if bau_hc_by_season is not None and bau_seasons_sorted is not None and ratio_by_week:
            high_hp_elec = np.array([bau_hc_by_season[s] * get_ratio_for_season(s) for s in bau_seasons_sorted]) / 1e6
            x_vals = np.arange(len(bau_seasons_sorted))
            ax_a.plot(x_vals, high_hp_elec, color=get_color(high_hp_name), linestyle='-', linewidth=2, label="Elec (High HP)", zorder=3)
        elif high_hp_name in scenario_data:
            res = d.get('res_demand', pd.DataFrame())
            com = d.get('com_demand', pd.DataFrame())
            com_hc = d.get('com_hc_demand', pd.DataFrame())
            res_p = res[res["periods"] == SEASONAL_PERIOD_AB].copy() if len(res) > 0 else pd.DataFrame()
            com_p = com[com["periods"] == SEASONAL_PERIOD_AB].copy() if len(com) > 0 else pd.DataFrame()
            com_hc_p = com_hc[com_hc["periods"] == SEASONAL_PERIOD_AB].copy() if len(com_hc) > 0 else pd.DataFrame()
            hc_by_season = {}
            for _, row in res_p.iterrows():
                s = row["season_name"]
                hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_HC_MWh", 0)
            if len(com_hc_p) > 0:
                for _, row in com_hc_p.iterrows():
                    s = row["season_name"]
                    hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_HC_MWh", 0)
            else:
                for _, row in com_p.iterrows():
                    s = row["season_name"]
                    hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_total_MWh", 0)
            if hc_by_season:
                seasons_sorted = sorted(hc_by_season.keys(), key=_season_index)
                x_vals = np.arange(len(seasons_sorted))
                ax_a.plot(x_vals, np.array([hc_by_season[s] for s in seasons_sorted]) / 1e6,
                          color=get_color(high_hp_name), linestyle='-', linewidth=2, label="Elec (High HP)", zorder=3)
        gas_by_season = {}
        for _, row in res_gas_p.iterrows():
            s = row["season_name"]
            gas_by_season[s] = gas_by_season.get(s, 0) + row.get("demand_total_MWh_gas", 0)
        for _, row in com_gas_p.iterrows():
            s = row["season_name"]
            gas_by_season[s] = gas_by_season.get(s, 0) + row.get("demand_total_MWh_gas", 0)
        if gas_by_season:
            seasons_g = sorted(gas_by_season.keys(), key=_season_index)
            xg = np.arange(len(seasons_g))
            ax_a.plot(xg, np.array([gas_by_season[s] for s in seasons_g]) / 1e6,
                      color=get_color(high_hp_name), linestyle='--', linewidth=2, label="Gas (High HP)", zorder=3)
    _set_season_xticks_like_d_f(ax_a, bau_seasons_sorted if bau_seasons_sorted is not None else [])
    ax_a.set_xlabel("Week of the Year", fontsize=17, fontweight='bold')
    ax_a.set_ylabel("Load (TWh)", fontsize=17, fontweight='bold')
    ax_a.set_title("(a) Seasonal HC electricity and gas, BAU vs High HP (2040)", fontsize=17, fontweight='bold', pad=15)
    ax_a.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax_a.set_facecolor('#fafafa')
    ax_a.legend(loc="best", frameon=True, framealpha=0.95, fontsize=11)
    
    # ---------- Panel (b): HC elec seasonal + IDC load. HC elec (High HP) = BAU * CSV ratios when available ----------
    ax_b = fig.add_subplot(gs[0, 1])
    bau_hc_panel_b = None
    bau_seasons_panel_b = None
    for scenario_name, line_label in [
        (bau_hp_name, "HC load (BAU HP)"),
        (high_hp_name, "HC load (High HP)"),
        (high_dc_name, "IDC load (High IDC)"),
        (conservative_name, "IDC load (Conservative)"),
    ]:
        if scenario_name is None or scenario_name not in scenario_data:
            continue
        d = scenario_data[scenario_name]
        if "HC load" in line_label:
            if "BAU HP" in line_label:
                res = d.get('res_demand', pd.DataFrame())
                com_hc = d.get('com_hc_demand', pd.DataFrame())
                com = d.get('com_demand', pd.DataFrame())
                res_p = res[res["periods"] == SEASONAL_PERIOD_AB].copy() if len(res) > 0 else pd.DataFrame()
                com_hc_p = com_hc[com_hc["periods"] == SEASONAL_PERIOD_AB].copy() if len(com_hc) > 0 else pd.DataFrame()
                com_p = com[com["periods"] == SEASONAL_PERIOD_AB].copy() if len(com) > 0 else pd.DataFrame()
                if len(res_p) == 0 and len(com_hc_p) == 0 and len(com_p) == 0:
                    continue
                hc_by_season = {}
                for _, row in res_p.iterrows():
                    s = row["season_name"]
                    hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_HC_MWh", 0)
                if len(com_hc_p) > 0:
                    for _, row in com_hc_p.iterrows():
                        s = row["season_name"]
                        hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_HC_MWh", 0)
                else:
                    for _, row in com_p.iterrows():
                        s = row["season_name"]
                        hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_total_MWh", 0)
                bau_seasons_panel_b = sorted(hc_by_season.keys(), key=_season_index)
                bau_hc_panel_b = hc_by_season
                x_vals = np.arange(len(bau_seasons_panel_b))
                y_vals = np.array([hc_by_season[s] for s in bau_seasons_panel_b]) / 1e6
                ax_b.plot(x_vals, y_vals, color='black', linestyle='-', linewidth=2, label=line_label, zorder=3)
            else:
                # High HP: use BAU * weekly ratios from CSV (no read from file for elec)
                if bau_hc_panel_b is not None and bau_seasons_panel_b is not None and ratio_by_week:
                    y_vals = np.array([bau_hc_panel_b[s] * get_ratio_for_season(s) for s in bau_seasons_panel_b]) / 1e6
                    x_vals = np.arange(len(bau_seasons_panel_b))
                    ax_b.plot(x_vals, y_vals, color='#1f78b4', linestyle='--', linewidth=2, label=line_label, zorder=3)
                else:
                    res = d.get('res_demand', pd.DataFrame())
                    com_hc = d.get('com_hc_demand', pd.DataFrame())
                    com = d.get('com_demand', pd.DataFrame())
                    res_p = res[res["periods"] == SEASONAL_PERIOD_AB].copy() if len(res) > 0 else pd.DataFrame()
                    com_hc_p = com_hc[com_hc["periods"] == SEASONAL_PERIOD_AB].copy() if len(com_hc) > 0 else pd.DataFrame()
                    com_p = com[com["periods"] == SEASONAL_PERIOD_AB].copy() if len(com) > 0 else pd.DataFrame()
                    if len(res_p) == 0 and len(com_hc_p) == 0 and len(com_p) == 0:
                        continue
                    hc_by_season = {}
                    for _, row in res_p.iterrows():
                        s = row["season_name"]
                        hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_HC_MWh", 0)
                    if len(com_hc_p) > 0:
                        for _, row in com_hc_p.iterrows():
                            s = row["season_name"]
                            hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_HC_MWh", 0)
                    else:
                        for _, row in com_p.iterrows():
                            s = row["season_name"]
                            hc_by_season[s] = hc_by_season.get(s, 0) + row.get("demand_total_MWh", 0)
                    seasons_sorted = sorted(hc_by_season.keys(), key=_season_index)
                    x_vals = np.arange(len(seasons_sorted))
                    y_vals = np.array([hc_by_season[s] for s in seasons_sorted]) / 1e6
                    ax_b.plot(x_vals, y_vals, color='#1f78b4', linestyle='--', linewidth=2, label=line_label, zorder=3)
        else:
            sub = d.get('subtransmission_demand_seasonal_2040', d.get('subtransmission_demand_seasonal', pd.DataFrame()))
            sub_p = sub.copy() if len(sub) > 0 else pd.DataFrame()
            if len(sub_p) == 0:
                continue
            sub_p = sub_p.copy()
            sub_p["season_idx"] = sub_p["season_name"].apply(_season_index)
            sub_p = sub_p.sort_values("season_idx")
            x_vals = np.arange(len(sub_p))
            y_vals = (sub_p["demand_dc_MWh"].values) / 1e6
            # IDC loads: High IDC = orange, Conservative = purple (like other figures); purple = dotted
            dc_color = '#e66101' if "High IDC" in line_label else '#984ea3'
            dc_ls = ':' if "Conservative" in line_label else '-'
            ax_b.plot(x_vals, y_vals, color=dc_color, linestyle=dc_ls, linewidth=2, label=line_label, zorder=3)
    _set_season_xticks_like_d_f(ax_b, bau_seasons_panel_b if bau_seasons_panel_b is not None else [])
    ax_b.set_xlabel("Week of the Year", fontsize=17, fontweight='bold')
    ax_b.set_ylabel("Load (TWh)", fontsize=17, fontweight='bold')
    ax_b.set_title("(b) Seasonal HC load and IDC load, High vs Conservative (2040)", fontsize=17, fontweight='bold', pad=15)
    ax_b.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax_b.set_facecolor('#fafafa')
    ax_b.legend(loc="best", frameon=True, framealpha=0.95, fontsize=11)
    
    # Panel (c): Annual ELC load by period
    ax1 = fig.add_subplot(gs[1, 0])
    for i, scenario_name in enumerate(scenario_names):
        elc_annual = scenario_data[scenario_name].get('total_elc_demand_annual', pd.DataFrame())
        if len(elc_annual) > 0:
            elc_annual = elc_annual.sort_values("periods")
            ax1.plot(
                elc_annual["periods"], elc_annual["demand_total_MWh"] / 1e6,  # Convert to TWh
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    
    ax1.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax1.set_ylabel("Annual Load (TWh)", fontsize=17, fontweight='bold')
    ax1.set_title("(c) Annual Electricity Load", fontsize=17, fontweight='bold', pad=15)
    ax1.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax1.set_facecolor('#fafafa')
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # Panel (d): Seasonal ELC load shape in 2040
    ax2 = fig.add_subplot(gs[1, 1])
    for i, scenario_name in enumerate(scenario_names):
        elc_seasonal = scenario_data[scenario_name].get('total_elc_demand_seasonal', pd.DataFrame())
        if len(elc_seasonal) > 0:
            elc_seasonal = elc_seasonal.copy()
            elc_seasonal["season_idx"] = elc_seasonal["season_name"].apply(_season_index)
            elc_seasonal = elc_seasonal.sort_values("season_idx")
            
            x_vals = np.arange(len(elc_seasonal))
            ax2.plot(
                x_vals, elc_seasonal["demand_total_MWh"] / 1e6,  # Convert to TWh
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    
    unique_seasons = sorted(elc_seasonal["season_name"].unique(), key=_season_index) if len(elc_seasonal) > 0 else []
    x_tick_indices = np.arange(len(unique_seasons))[::3] if len(unique_seasons) > 0 else []
    # Remove 'p' prefix from labels
    x_tick_labels = []
    if len(unique_seasons) > 0:
        for i in x_tick_indices:
            season = unique_seasons[i]
            if str(season).lower().startswith('p'):
                week_num = str(season)[1:]
                x_tick_labels.append(week_num)
            else:
                x_tick_labels.append(str(season))
    
    ax2.xaxis.set_major_locator(FixedLocator(x_tick_indices) if len(x_tick_indices) > 0 else plt.NullLocator())
    ax2.set_xticklabels(x_tick_labels, rotation=45, ha='right', fontweight='medium', fontsize=16)
    ax2.set_xlabel("Week of the Year", fontsize=17, fontweight='bold')
    ax2.set_ylabel("Load (TWh)", fontsize=17, fontweight='bold')
    ax2.set_title("(d) Seasonal Electricity Load Shape (2030)", fontsize=17, fontweight='bold', pad=15)
    ax2.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax2.set_facecolor('#fafafa')
    
    # Panel (e): Annual GAS load by period
    ax3 = fig.add_subplot(gs[2, 0])
    for i, scenario_name in enumerate(scenario_names):
        gas_annual = scenario_data[scenario_name].get('total_gas_demand_annual', pd.DataFrame())
        if len(gas_annual) > 0:
            gas_annual = gas_annual.sort_values("periods")
            ax3.plot(
                gas_annual["periods"], gas_annual["demand_total_MWh_gas"] / 1e6,  # Convert to TWh
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    
    ax3.set_xlabel("Period (Year)", fontsize=17, fontweight='bold')
    ax3.set_ylabel("Annual Load (TWh)", fontsize=17, fontweight='bold')
    ax3.set_title("(e) Annual Building Gas Load", fontsize=17, fontweight='bold', pad=15)
    ax3.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax3.set_facecolor('#fafafa')
    ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # Panel (f): Seasonal GAS load shape in 2040
    ax4 = fig.add_subplot(gs[2, 1])
    for i, scenario_name in enumerate(scenario_names):
        gas_seasonal = scenario_data[scenario_name].get('total_gas_demand_seasonal', pd.DataFrame())
        if len(gas_seasonal) > 0:
            gas_seasonal = gas_seasonal.copy()
            gas_seasonal["season_idx"] = gas_seasonal["season_name"].apply(_season_index)
            gas_seasonal = gas_seasonal.sort_values("season_idx")
            
            x_vals = np.arange(len(gas_seasonal))
            ax4.plot(
                x_vals, gas_seasonal["demand_total_MWh_gas"] / 1e6,  # Convert to TWh
                linewidth=(1.8 if line_styles[i] == '-' else 2.5), color=get_color(scenario_name), linestyle=line_styles[i], alpha=(0.6 if line_styles[i] == '-' else 0.9),
                label=scenario_name, zorder=3
            )
    
    unique_seasons_gas = sorted(gas_seasonal["season_name"].unique(), key=_season_index) if len(gas_seasonal) > 0 else []
    x_tick_indices_gas = np.arange(len(unique_seasons_gas))[::3] if len(unique_seasons_gas) > 0 else []
    # Remove 'p' prefix from labels
    x_tick_labels_gas = []
    if len(unique_seasons_gas) > 0:
        for i in x_tick_indices_gas:
            season = unique_seasons_gas[i]
            if str(season).lower().startswith('p'):
                week_num = str(season)[1:]
                x_tick_labels_gas.append(week_num)
            else:
                x_tick_labels_gas.append(str(season))
    
    ax4.xaxis.set_major_locator(FixedLocator(x_tick_indices_gas) if len(x_tick_indices_gas) > 0 else plt.NullLocator())
    ax4.set_xticklabels(x_tick_labels_gas, rotation=45, ha='right', fontweight='medium', fontsize=16)
    ax4.set_xlabel("Week of the Year", fontsize=17, fontweight='bold')
    ax4.set_ylabel("Load (TWh)", fontsize=17, fontweight='bold')
    ax4.set_title("(f) Seasonal Gas Load Shape (2030)", fontsize=17, fontweight='bold', pad=15)
    ax4.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax4.set_facecolor('#fafafa')
    
    # Universal legend below bottom row (all four scenarios)
    ax_legend = fig.add_subplot(gs[3, :])
    ax_legend.axis('off')
    handles, labels = ax1.get_legend_handles_labels()
    legend = ax_legend.legend(handles, labels, loc='center', frameon=True, framealpha=0.95,
                              facecolor='white', edgecolor='gray', fontsize=16, shadow=True,
                              ncol=len(scenario_names), mode='expand')
    legend.get_frame().set_linewidth(1.2)
    
    # Save figure to output directory (v5: real annual prices)
    fig.savefig(OUTPUT_DIR / "demand_load_shapes.png", dpi=300, bbox_inches='tight')
    print(f"Saved figure: {OUTPUT_DIR / 'demand_load_shapes.png'}")
    plt.show()


def plot_subtransmission_flows_and_prices(scenario_data):
    """
    Figure 2: 2 panels showing subtransmission demand (2030)
    Panel 1: Conservative + BAU scenario - subtransmission demand
    Panel 2: Conservative + High scenario - subtransmission demand
    """
    require_matplotlib()
    if not scenario_data:
        print("No scenario data to plot!")
        return
    
    print("Creating subtransmission flows and prices figure...")
    
    scenario_names = sorted(list(scenario_data.keys()))
    line_styles = [get_line_style(name) for name in scenario_names]
    
    # Find Conservative scenarios
    conservative_bau = None
    conservative_high = None
    print(f"  Looking for Conservative scenarios among: {scenario_names}")
    for name in scenario_names:
        name_upper = name.upper()
        if "LOW IDC" in name_upper or "CONSERVATIVE" in name_upper:
            if "BAU HP" in name_upper or "BAU" in name_upper:
                conservative_bau = name
                print(f"  Found Conservative + BAU: {name}")
            elif "HIGH HP" in name_upper or "HIGH" in name_upper:
                conservative_high = name
                print(f"  Found Conservative + High: {name}")
    
    if conservative_bau is None:
        print(f"  Warning: Could not find Conservative + BAU scenario")
    if conservative_high is None:
        print(f"  Warning: Could not find Conservative + High scenario")
    
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.05, wspace=0.05, left=0.06, right=0.97, top=0.90, bottom=0.1)
    
    # Panel 1: Conservative + BAU - subtransmission flows
    ax1 = fig.add_subplot(gs[0, 0])
    if conservative_bau and conservative_bau in scenario_data:
        print(f"  Processing panel 1 for {conservative_bau}")
        flows = scenario_data[conservative_bau].get('subtransmission_flows', pd.DataFrame())
        print(f"  Found {len(flows)} flow records for {conservative_bau}")
        if len(flows) > 0:
            print(f"  Available periods in flows: {sorted(flows['periods'].unique())}")
            # Get annual flows to DC throughout periods
            flows_annual_dc = flows.groupby("periods", as_index=False).agg({
                "flow_to_dc_MWh": "sum"
            })
            flows_annual_dc = flows_annual_dc.sort_values("periods")
            
            # Filter for 2030 seasonal flows, or use latest available period
            flows_2040 = flows[flows["periods"] == 2030].copy()
            target_period = 2030
            if len(flows_2040) == 0:
                available_periods = sorted(flows["periods"].unique(), reverse=True)
                if len(available_periods) > 0:
                    target_period = available_periods[0]
                    print(f"  Warning: Period 2030 not found, using {target_period} instead")
                    flows_2040 = flows[flows["periods"] == target_period].copy()
            
            if len(flows_2040) > 0:
                # Flows are already aggregated by season (summed over t_day)
                flows_2040["season_idx"] = flows_2040["season_name"].apply(_season_index)
                flows_2040 = flows_2040.sort_values("season_idx")
                
                # Get seasonal demand for this period (properly calculated for subtransmission comparison)
                subtrans_demand = scenario_data[conservative_bau].get('subtransmission_demand_seasonal', pd.DataFrame())
                if len(subtrans_demand) > 0:
                    demand_2040 = subtrans_demand[subtrans_demand["periods"] == target_period].copy()
                    if len(demand_2040) == 0:
                        # Try to get for latest available period
                        available_periods = sorted(subtrans_demand["periods"].unique(), reverse=True)
                        if len(available_periods) > 0:
                            target_period = available_periods[0]
                            demand_2040 = subtrans_demand[subtrans_demand["periods"] == target_period].copy()
                    
                    if len(demand_2040) > 0:
                        demand_2040["season_idx"] = demand_2040["season_name"].apply(_season_index)
                        demand_2040 = demand_2040.sort_values("season_idx")
                        # Merge demand with flows to align seasons
                        flows_2040 = flows_2040.merge(
                            demand_2040[["season_name", "demand_dc_MWh", "demand_distribution_MWh", "demand_total_MWh"]],
                            on="season_name",
                            how="left"
                        ).fillna(0.0)
                    else:
                        flows_2040["demand_dc_MWh"] = 0.0
                        flows_2040["demand_distribution_MWh"] = 0.0
                        flows_2040["demand_total_MWh"] = 0.0
                else:
                    flows_2040["demand_dc_MWh"] = 0.0
                    flows_2040["demand_distribution_MWh"] = 0.0
                    flows_2040["demand_total_MWh"] = 0.0
                
                x_vals = np.arange(len(flows_2040))
                
                # Plot DC demand
                l4, = ax1.plot(
                    x_vals, flows_2040["demand_dc_MWh"] / 1e6,
                    linewidth=2.5, color='#0066cc', linestyle='-', alpha=0.9,
                    label=f"IDC Demand ({target_period})", zorder=3
                )
                
                # Plot distribution demand
                l5, = ax1.plot(
                    x_vals, flows_2040["demand_distribution_MWh"] / 1e6,
                    linewidth=2.5, color='#cc6600', linestyle='-', alpha=0.9,
                    label=f"Distribution Demand ({target_period})", zorder=3
                )
                
                # Plot total demand
                l6, = ax1.plot(
                    x_vals, flows_2040["demand_total_MWh"] / 1e6,
                    linewidth=2.5, color='#7f7f7f', linestyle='-', alpha=0.9,
                    label=f"Total Demand ({target_period})", zorder=4
                )
                
                unique_seasons = sorted(flows_2040["season_name"].unique(), key=_season_index)
                x_tick_indices = np.arange(len(unique_seasons))[::3]  # Every 3rd week
                # Remove 'p' prefix from labels
                x_tick_labels = []
                for i in x_tick_indices:
                    season = unique_seasons[i]
                    if str(season).lower().startswith('p'):
                        week_num = str(season)[1:]
                        x_tick_labels.append(week_num)
                    else:
                        x_tick_labels.append(str(season))
                
                ax1.xaxis.set_major_locator(FixedLocator(x_tick_indices))
                ax1.set_xticklabels(x_tick_labels, rotation=45, ha='right', fontweight='medium', fontsize=16)
                ax1.set_xlabel(f"Week of the Year ({target_period})", fontsize=17, fontweight='bold')
                ax1.set_ylabel("Demand (TWh)", fontsize=17, fontweight='bold')
                ax1.set_title(f"(a) Subtransmission Demand: {conservative_bau}", fontsize=17, fontweight='bold', pad=15)
                ax1.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
                ax1.set_facecolor('#fafafa')
                
                lines1 = [l4, l5, l6]
                labels1 = [l.get_label() for l in lines1]
                legend1 = ax1.legend(lines1, labels1, loc="best", frameon=True, framealpha=0.95,
                                     facecolor='white', edgecolor='gray', fontsize=9, shadow=True)
                legend1.get_frame().set_linewidth(1.2)
            else:
                print(f"  Warning: No 2030 flow data found for {conservative_bau}")
                ax1.text(0.5, 0.5, f"No data available\nfor {conservative_bau}", 
                        ha='center', va='center', transform=ax1.transAxes, fontsize=16)
                ax1.set_title(f"(a) Subtransmission Demand: {conservative_bau}", fontsize=17, fontweight='bold', pad=15)
        else:
            print(f"  Warning: No flow data found for {conservative_bau}")
            ax1.text(0.5, 0.5, f"No flow data available\nfor {conservative_bau}", 
                    ha='center', va='center', transform=ax1.transAxes, fontsize=16)
            ax1.set_title(f"(a) Subtransmission Demand: {conservative_bau}", fontsize=17, fontweight='bold', pad=15)
    else:
        ax1.text(0.5, 0.5, "Conservative + BAU scenario\nnot found", 
                ha='center', va='center', transform=ax1.transAxes, fontsize=12)
        ax1.set_title("(a) Subtransmission Demand: Conservative + BAU", fontsize=17, fontweight='bold', pad=15)
    ax1.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax1.set_facecolor('#fafafa')
    
    # Panel 2: Conservative + High - subtransmission flows
    ax2 = fig.add_subplot(gs[0, 1])
    if conservative_high and conservative_high in scenario_data:
        print(f"  Processing panel 2 for {conservative_high}")
        flows = scenario_data[conservative_high].get('subtransmission_flows', pd.DataFrame())
        print(f"  Found {len(flows)} flow records for {conservative_high}")
        if len(flows) > 0:
            print(f"  Available periods in flows: {sorted(flows['periods'].unique())}")
            # Get annual flows to DC throughout periods
            flows_annual_dc = flows.groupby("periods", as_index=False).agg({
                "flow_to_dc_MWh": "sum"
            })
            flows_annual_dc = flows_annual_dc.sort_values("periods")
            
            # Filter for 2030 seasonal flows, or use latest available period
            flows_2040 = flows[flows["periods"] == 2030].copy()
            target_period = 2030
            if len(flows_2040) == 0:
                available_periods = sorted(flows["periods"].unique(), reverse=True)
                if len(available_periods) > 0:
                    target_period = available_periods[0]
                    print(f"  Warning: Period 2030 not found, using {target_period} instead")
                    flows_2040 = flows[flows["periods"] == target_period].copy()
            
            if len(flows_2040) > 0:
                # Flows are already aggregated by season (summed over t_day)
                flows_2040["season_idx"] = flows_2040["season_name"].apply(_season_index)
                flows_2040 = flows_2040.sort_values("season_idx")
                
                # Get seasonal demand for this period (properly calculated for subtransmission comparison)
                subtrans_demand = scenario_data[conservative_high].get('subtransmission_demand_seasonal', pd.DataFrame())
                if len(subtrans_demand) > 0:
                    demand_2040 = subtrans_demand[subtrans_demand["periods"] == target_period].copy()
                    if len(demand_2040) == 0:
                        # Try to get for latest available period
                        available_periods = sorted(subtrans_demand["periods"].unique(), reverse=True)
                        if len(available_periods) > 0:
                            target_period = available_periods[0]
                            demand_2040 = subtrans_demand[subtrans_demand["periods"] == target_period].copy()
                    
                    if len(demand_2040) > 0:
                        demand_2040["season_idx"] = demand_2040["season_name"].apply(_season_index)
                        demand_2040 = demand_2040.sort_values("season_idx")
                        # Merge demand with flows to align seasons
                        flows_2040 = flows_2040.merge(
                            demand_2040[["season_name", "demand_dc_MWh", "demand_distribution_MWh", "demand_total_MWh"]],
                            on="season_name",
                            how="left"
                        ).fillna(0.0)
                    else:
                        flows_2040["demand_dc_MWh"] = 0.0
                        flows_2040["demand_distribution_MWh"] = 0.0
                        flows_2040["demand_total_MWh"] = 0.0
                else:
                    flows_2040["demand_dc_MWh"] = 0.0
                    flows_2040["demand_distribution_MWh"] = 0.0
                    flows_2040["demand_total_MWh"] = 0.0
                
                x_vals = np.arange(len(flows_2040))
                
                # Plot DC demand
                l4, = ax2.plot(
                    x_vals, flows_2040["demand_dc_MWh"] / 1e6,
                    linewidth=2.5, color='#0066cc', linestyle='-', alpha=0.9,
                    label=f"IDC Demand ({target_period})", zorder=3
                )
                
                # Plot distribution demand
                l5, = ax2.plot(
                    x_vals, flows_2040["demand_distribution_MWh"] / 1e6,
                    linewidth=2.5, color='#cc6600', linestyle='-', alpha=0.9,
                    label=f"Distribution Demand ({target_period})", zorder=3
                )
                
                # Plot total demand
                l6, = ax2.plot(
                    x_vals, flows_2040["demand_total_MWh"] / 1e6,
                    linewidth=2.5, color='#7f7f7f', linestyle='-', alpha=0.9,
                    label=f"Total Demand ({target_period})", zorder=4
                )
                
                unique_seasons = sorted(flows_2040["season_name"].unique(), key=_season_index)
                x_tick_indices = np.arange(len(unique_seasons))[::2]
                x_tick_labels = [unique_seasons[i] for i in x_tick_indices]
                
                ax2.xaxis.set_major_locator(FixedLocator(x_tick_indices))
                ax2.set_xticklabels(x_tick_labels, rotation=45, ha='right', fontweight='medium')
                ax2.set_xlabel(f"Week of the Year ({target_period})", fontsize=17, fontweight='bold')
                ax2.set_ylabel("Demand (TWh)", fontsize=17, fontweight='bold')
                ax2.set_title(f"(b) Subtransmission Demand: {conservative_high}", fontsize=17, fontweight='bold', pad=15)
                ax2.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
                ax2.set_facecolor('#fafafa')
                
                lines2 = [l4, l5, l6]
                labels2 = [l.get_label() for l in lines2]
                legend2 = ax2.legend(lines2, labels2, loc="best", frameon=True, framealpha=0.95,
                                     facecolor='white', edgecolor='gray', fontsize=9, shadow=True)
                legend2.get_frame().set_linewidth(1.2)
            else:
                print(f"  Warning: No 2030 flow data found for {conservative_high}")
                ax2.text(0.5, 0.5, f"No data available\nfor {conservative_high}", 
                        ha='center', va='center', transform=ax2.transAxes, fontsize=16)
                ax2.set_title(f"(b) Subtransmission Demand: {conservative_high}", fontsize=17, fontweight='bold', pad=15)
        else:
            print(f"  Warning: No flow data found for {conservative_high}")
            ax2.text(0.5, 0.5, f"No flow data available\nfor {conservative_high}", 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=16)
            ax2.set_title(f"(b) Subtransmission Demand: {conservative_high}", fontsize=17, fontweight='bold', pad=15)
    else:
        ax2.text(0.5, 0.5, "Conservative + High scenario\nnot found", 
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title("(b) Subtransmission Demand: Conservative + High", fontsize=17, fontweight='bold', pad=15)
    ax2.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
    ax2.set_facecolor('#fafafa')
    
    # Save figure to output directory (v5: real annual prices)
    fig.savefig(OUTPUT_DIR / "subtransmission_flows_and_prices.png", dpi=300, bbox_inches='tight')
    print(f"Saved figure: {OUTPUT_DIR / 'subtransmission_flows_and_prices.png'}")
    plt.show()


def plot_subtransmission_capacity_factor_comparison(scenario_data, period=2030):
    """
    Plot seasonal subtransmission utilization comparison between High HP and BAU HP scenarios.
    Shows normalized seasonal utilization (capacity factor) for a specific period.
    Values are normalized to each scenario's own highest value.
    Creates a 2-subplot figure: Conservative/Low IDC scenarios and High IDC scenarios.
    """
    require_matplotlib()
    if not scenario_data:
        print("No scenario data to plot!")
        return
    
    # Initialize scenario colors
    _initialize_scenario_colors(scenario_data)
    
    print(f"Creating seasonal subtransmission utilization comparison plot (Period {period})...")
    
    scenario_names = sorted(list(scenario_data.keys()))
    
    # Find Conservative/Low IDC scenarios
    conservative_high_hp = None
    conservative_bau_hp = None
    
    # Find High IDC scenarios
    high_dc_high_hp = None
    high_dc_bau_hp = None
    
    print(f"  Looking for scenarios among: {scenario_names}")
    for name in scenario_names:
        name_upper = name.upper()
        # Conservative/Low IDC scenarios
        if "LOW IDC" in name_upper or "CONSERVATIVE" in name_upper:
            if "HIGH HP" in name_upper or ("HIGH" in name_upper and "HP" in name_upper):
                conservative_high_hp = name
                print(f"  Found Conservative + High HP: {name}")
            elif "BAU HP" in name_upper or ("BAU" in name_upper and "HP" in name_upper):
                conservative_bau_hp = name
                print(f"  Found Conservative + BAU HP: {name}")
        # High IDC scenarios
        elif "HIGH IDC" in name_upper or "BASE GROWTH" in name_upper:
            if "HIGH HP" in name_upper or ("HIGH" in name_upper and "HP" in name_upper):
                high_dc_high_hp = name
                print(f"  Found High IDC + High HP: {name}")
            elif "BAU HP" in name_upper or ("BAU" in name_upper and "HP" in name_upper):
                high_dc_bau_hp = name
                print(f"  Found High IDC + BAU HP: {name}")
    
    # Debug output
    print(f"\n  Scenario detection summary:")
    print(f"    Conservative + High HP: {conservative_high_hp}")
    print(f"    Conservative + BAU HP: {conservative_bau_hp}")
    print(f"    High IDC + High HP: {high_dc_high_hp}")
    print(f"    High IDC + BAU HP: {high_dc_bau_hp}")
    
    if high_dc_high_hp is None:
        print(f"  ⚠ Warning: Could not find High IDC + High HP scenario")
    if high_dc_bau_hp is None:
        print(f"  ⚠ Warning: Could not find High IDC + BAU HP scenario")
        print(f"     Searching for alternative patterns...")
        # Try alternative detection for High IDC BAU HP
        for name in scenario_names:
            name_upper = name.upper()
            if ("HIGH IDC" in name_upper or "BASE GROWTH" in name_upper) and high_dc_bau_hp is None:
                # Check if it's not the High HP one and might be BAU
                if "HIGH HP" not in name_upper and ("BAU" in name_upper or "HP" in name_upper):
                    high_dc_bau_hp = name
                    print(f"     Found alternative High IDC + BAU HP: {name}")
                    break
    
    # Helper function to load and plot data for a subplot
    def load_and_plot_scenarios(ax, high_hp_scenario, bau_hp_scenario, subplot_title):
        """Load data and plot for a subplot"""
        if high_hp_scenario is None:
            print(f"  ⚠ Warning: High HP scenario is None for {subplot_title}")
        if bau_hp_scenario is None:
            print(f"  ⚠ Warning: BAU HP scenario is None for {subplot_title}")
        
        cf_data_high = None
        cf_data_bau = None
        
        if high_hp_scenario and high_hp_scenario in scenario_data:
            db_path = scenario_data[high_hp_scenario].get('db_path')
            if db_path:
                try:
                    con = sqlite3.connect(db_path)
                    cf_data_high = calculate_subtransmission_seasonal_capacity_factor(con, REGION, period=period)
                    con.close()
                except Exception as e:
                    print(f"  ⚠ Could not load seasonal capacity factor for {high_hp_scenario}: {e}")
        
        if bau_hp_scenario and bau_hp_scenario in scenario_data:
            db_path = scenario_data[bau_hp_scenario].get('db_path')
            if db_path:
                try:
                    con = sqlite3.connect(db_path)
                    cf_data_bau = calculate_subtransmission_seasonal_capacity_factor(con, REGION, period=period)
                    con.close()
                except Exception as e:
                    print(f"  ⚠ Could not load seasonal capacity factor for {bau_hp_scenario}: {e}")
        
        if (cf_data_high is None or len(cf_data_high) == 0) and (cf_data_bau is None or len(cf_data_bau) == 0):
            ax.text(0.5, 0.5, "No data available", ha='center', va='center', 
                   transform=ax.transAxes, fontsize=16)
            ax.set_title(subplot_title, fontsize=17, fontweight='bold', pad=15)
            return
        
        # Find maximum value for each scenario separately (normalize each to its own max)
        max_value_high = 0.0
        if cf_data_high is not None and len(cf_data_high) > 0:
            max_value_high = cf_data_high["seasonal_capacity_factor"].max()
        
        max_value_bau = 0.0
        if cf_data_bau is not None and len(cf_data_bau) > 0:
            max_value_bau = cf_data_bau["seasonal_capacity_factor"].max()
        
        # Get unique seasons and sort them
        all_seasons = set()
        if cf_data_high is not None and len(cf_data_high) > 0:
            all_seasons.update(cf_data_high["season_name"].unique())
        if cf_data_bau is not None and len(cf_data_bau) > 0:
            all_seasons.update(cf_data_bau["season_name"].unique())
        
        unique_seasons = sorted(all_seasons, key=_season_index)
        x_vals = np.arange(len(unique_seasons))
        x_tick_indices = x_vals[::3]  # Every 3rd week
        # Remove 'p' prefix and convert to numbers
        x_tick_labels = []
        for i in x_tick_indices:
            season = unique_seasons[i]
            # Remove 'p' prefix if present
            if str(season).lower().startswith('p'):
                week_num = str(season)[1:]
                x_tick_labels.append(week_num)
            else:
                x_tick_labels.append(str(season))
        
        # Plot High HP scenario (normalized to its own max)
        if cf_data_high is not None and len(cf_data_high) > 0 and max_value_high > 0:
            cf_data_high["season_idx"] = cf_data_high["season_name"].apply(_season_index)
            cf_data_high = cf_data_high.sort_values("season_idx")
            
            # Get color for High HP scenario (consistent with other figures)
            high_hp_color = get_color(high_hp_scenario) if high_hp_scenario else "#d95f02"
            
            # Normalize to this scenario's own max value
            normalized_values = []
            for season in unique_seasons:
                row = cf_data_high[cf_data_high["season_name"] == season]
                if len(row) > 0:
                    normalized = (row["seasonal_capacity_factor"].iloc[0] / max_value_high) * 100.0
                    normalized_values.append(normalized)
                else:
                    normalized_values.append(np.nan)
            
            ax.plot(
                x_vals, normalized_values,
                linewidth=2.5, color=high_hp_color, linestyle=get_line_style(high_hp_scenario) if high_hp_scenario else '-', alpha=0.9,
                label=f'High HP', zorder=3
            )
            print(f"  ✓ Plotted {high_hp_scenario}: {len(cf_data_high)} seasons (max CF: {max_value_high:.4f})")
        
        # Plot BAU HP scenario (normalized to its own max)
        if cf_data_bau is not None and len(cf_data_bau) > 0 and max_value_bau > 0:
            cf_data_bau["season_idx"] = cf_data_bau["season_name"].apply(_season_index)
            cf_data_bau = cf_data_bau.sort_values("season_idx")
            
            # Get color for BAU HP scenario (consistent with other figures)
            bau_hp_color = get_color(bau_hp_scenario) if bau_hp_scenario else "#1b9e77"
            
            # Normalize to this scenario's own max value
            normalized_values = []
            for season in unique_seasons:
                row = cf_data_bau[cf_data_bau["season_name"] == season]
                if len(row) > 0:
                    normalized = (row["seasonal_capacity_factor"].iloc[0] / max_value_bau) * 100.0
                    normalized_values.append(normalized)
                else:
                    normalized_values.append(np.nan)
            
            ax.plot(
                x_vals, normalized_values,
                linewidth=2.5, color=bau_hp_color, linestyle=get_line_style(bau_hp_scenario) if bau_hp_scenario else '-', alpha=0.9,
                label=f'BAU HP', zorder=3
            )
            print(f"  ✓ Plotted {bau_hp_scenario}: {len(cf_data_bau)} seasons (max CF: {max_value_bau:.4f})")
        
        ax.xaxis.set_major_locator(FixedLocator(x_tick_indices))
        ax.set_xticklabels(x_tick_labels, rotation=45, ha='right', fontweight='medium', fontsize=16)
        ax.set_xlabel(f"Week of the Year (Period {period})", fontsize=17, fontweight='bold')
        ax.set_ylabel("Normalized Utilization (%)", fontsize=17, fontweight='bold')
        ax.set_title(subplot_title, fontsize=17, fontweight='bold', pad=15)
        ax.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
        ax.set_facecolor('#fafafa')
        
        legend = ax.legend(loc="best", frameon=True, framealpha=0.95,
                          facecolor='white', edgecolor='gray', fontsize=16, shadow=True)
        legend.get_frame().set_linewidth(1.2)
    
    # Helper function to calculate seasonal bills
    def calculate_seasonal_bills(scenario_name, demand_type='res'):
        """Calculate seasonal bills for a scenario"""
        seasonal = scenario_data[scenario_name].get('seasonal', pd.DataFrame())
        if len(seasonal) == 0:
            return None
        
        seasonal_2040 = seasonal[seasonal["periods"] == period].copy()
        if len(seasonal_2040) == 0:
            return None
        
        seasonal_2040["season_idx"] = seasonal_2040["season_name"].apply(_season_index)
        seasonal_2040 = seasonal_2040.sort_values("season_idx")
        
        if demand_type == 'res':
            demand = scenario_data[scenario_name].get('res_demand', pd.DataFrame())
            price_col = "p_res_season"
        else:
            demand = scenario_data[scenario_name].get('com_demand', pd.DataFrame())
            price_col = "p_com_season"
        
        demand_2040 = demand[demand["periods"] == period] if "periods" in demand.columns else demand
        
        bills_dict = {}
        for _, row in seasonal_2040.iterrows():
            season = row["season_name"]
            price = row[price_col]
            demand_row = demand_2040[demand_2040["season_name"] == season] if len(demand_2040) > 0 else pd.DataFrame()
            if len(demand_row) > 0:
                demand_MWh = demand_row["demand_total_MWh"].sum()
                # Calculate seasonal bill: average seasonal price × seasonal demand
                bill = price * demand_MWh / 1e6  # Convert to millions of dollars
                bills_dict[season] = bill
        
        return bills_dict
    
    # Helper function to plot bill differences
    def plot_bill_differences(ax, high_hp_scenario, bau_hp_scenario, dc_type, panel_label):
        """Plot bill differences (BAU HP - High HP) for both residential and commercial"""
        if high_hp_scenario is None or bau_hp_scenario is None:
            ax.text(0.5, 0.5, "Insufficient data", ha='center', va='center', 
                   transform=ax.transAxes, fontsize=16)
            ax.set_ylim(-2.5, 10)
            ax.set_title(f"{panel_label} {dc_type} IDC Bill Differences ({period})", fontsize=17, fontweight='bold', pad=15)
            ax.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
            ax.set_facecolor('#fafafa')
            return
        
        # Calculate bills for both scenarios
        bills_bau_res = calculate_seasonal_bills(bau_hp_scenario, 'res')
        bills_high_res = calculate_seasonal_bills(high_hp_scenario, 'res')
        bills_bau_com = calculate_seasonal_bills(bau_hp_scenario, 'com')
        bills_high_com = calculate_seasonal_bills(high_hp_scenario, 'com')
        
        if not (bills_bau_res and bills_high_res and bills_bau_com and bills_high_com):
            ax.text(0.5, 0.5, "Insufficient data", ha='center', va='center', 
                   transform=ax.transAxes, fontsize=16)
            ax.set_ylim(-2.5, 10)
            ax.set_title(f"{panel_label} {dc_type} IDC Bill Differences ({period})", fontsize=17, fontweight='bold', pad=15)
            ax.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
            ax.set_facecolor('#fafafa')
            return
        
        # Get unique seasons
        all_seasons = set(bills_bau_res.keys()) | set(bills_high_res.keys()) | set(bills_bau_com.keys()) | set(bills_high_com.keys())
        unique_seasons = sorted(all_seasons, key=_season_index)
        x_vals = np.arange(len(unique_seasons))
        x_tick_indices = x_vals[::3]  # Every 3rd week
        # Remove 'p' prefix and convert to numbers
        x_tick_labels = []
        for i in x_tick_indices:
            season = unique_seasons[i]
            # Remove 'p' prefix if present
            if str(season).lower().startswith('p'):
                week_num = str(season)[1:]
                x_tick_labels.append(week_num)
            else:
                x_tick_labels.append(str(season))
        
        # Calculate differences
        diff_res = []
        diff_com = []
        for season in unique_seasons:
            diff_res.append(bills_bau_res.get(season, np.nan) - bills_high_res.get(season, np.nan))
            diff_com.append(bills_bau_com.get(season, np.nan) - bills_high_com.get(season, np.nan))
        
        # Apply smoothing to reduce noise (window_size=5 for 5-week moving average)
        diff_res = smooth_data(diff_res, window_size=5)
        diff_com = smooth_data(diff_com, window_size=5)
        
        # Total positive and negative (sum of positive/negative differences) for reporting
        diff_res_arr = np.array(diff_res)
        diff_com_arr = np.array(diff_com)
        pos_res = np.nansum(diff_res_arr[diff_res_arr > 0])
        neg_res = np.nansum(diff_res_arr[diff_res_arr < 0])
        pos_com = np.nansum(diff_com_arr[diff_com_arr > 0])
        neg_com = np.nansum(diff_com_arr[diff_com_arr < 0])
        
        # Get colors similar to scenario colors for bill differences
        # Use colors from scenario palettes - lighter variants for differentiation
        bau_color = get_color(bau_hp_scenario) if bau_hp_scenario else "#228B22"
        high_color = get_color(high_hp_scenario) if high_hp_scenario else "#B22222"
        
        # Get color variants from cat_colors (which creates lighter/darker versions)
        bau_colors = get_cat_colors(bau_hp_scenario) if bau_hp_scenario else ["#228B22", "#228B22", "#228B22"]
        high_colors = get_cat_colors(high_hp_scenario) if high_hp_scenario else ["#B22222", "#B22222", "#B22222"]
        
        # Use lighter variant for residential (from BAU) and commercial (from High HP)
        # to differentiate but stay close to scenario colors
        res_color = bau_colors[2] if len(bau_colors) > 2 else bau_color  # lighter variant
        com_color = high_colors[2] if len(high_colors) > 2 else high_color  # lighter variant
        
        # Plot residential difference
        ax.plot(
            x_vals, diff_res,
            linewidth=2.5, color=res_color, linestyle='-', alpha=0.9,
            label='Residential: (BAU HP - High HP)', zorder=3
        )
        
        # Plot commercial difference
        ax.plot(
            x_vals, diff_com,
            linewidth=2.5, color=com_color, linestyle='-', alpha=0.9,
            label='Commercial: (BAU HP - High HP)', zorder=3
        )
        
        # Add zero line
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5, zorder=1)
        
        ax.xaxis.set_major_locator(FixedLocator(x_tick_indices))
        ax.set_xticklabels(x_tick_labels, rotation=45, ha='right', fontweight='medium', fontsize=16)
        ax.set_xlabel("Week of the Year", fontsize=17, fontweight='bold')
        ax.set_ylabel("Bill Difference (M$)", fontsize=17, fontweight='bold')
        ax.set_ylim(-2.5, 10)
        ax.set_title(f"{panel_label} {dc_type} IDC Bill Differences: BAU HP - High HP ({period})", fontsize=17, fontweight='bold', pad=15)
        ax.grid(True, which='major', alpha=0.4, linewidth=0.8, linestyle='-')
        ax.set_facecolor('#fafafa')
        legend = ax.legend(loc="best", frameon=True, framealpha=0.95,
                          facecolor='white', edgecolor='gray', fontsize=16, shadow=True)
        legend.get_frame().set_linewidth(1.2)
        
        # Report total positive and total negative (M$) — centered box, left-aligned text, width to fit
        table_data = [
            ["Sector", "Sum (+) (M$)", "Sum (−) (M$)"],
            ["Residential", f"{pos_res:.2f}", f"{neg_res:.2f}"],
            ["Commercial", f"{pos_com:.2f}", f"{neg_com:.2f}"],
        ]
        table = ax.table(
            cellText=table_data,
            loc="center",
            bbox=[0.12, 0.32, 0.76, 0.36],
            cellLoc="left",
            colWidths=[0.25, 0.25, 0.25],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(16)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("0.5")
            cell.set_linewidth(1.2)
            cell.set_text_props(ha="left")
            if i == 0:
                cell.set_facecolor("#e8e8e8")
                cell.set_text_props(fontweight="bold", fontsize=15, ha="left")
            else:
                cell.set_facecolor("white")
                cell.set_text_props(fontsize=15, ha="left")
        table.scale(1.2, 2.8)
    
    # Create 2x2 subplot figure
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.05, wspace=0.05, left=0.06, right=0.97, top=0.90, bottom=0.1)
    
    # Panel 1: Low IDC subtransmission utilization
    ax1 = fig.add_subplot(gs[0, 0])
    load_and_plot_scenarios(
        ax1, 
        conservative_high_hp, 
        conservative_bau_hp,
        "(a) Low IDC Scenarios"
    )
    
    # Panel 2: High IDC subtransmission utilization
    ax2 = fig.add_subplot(gs[0, 1])
    load_and_plot_scenarios(
        ax2,
        high_dc_high_hp,
        high_dc_bau_hp,
        "(b) High IDC Scenarios"
    )
    
    # Panel 3: Low IDC bill differences
    ax3 = fig.add_subplot(gs[1, 0])
    plot_bill_differences(
        ax3,
        conservative_high_hp,
        conservative_bau_hp,
        "Low",
        "(c)"
    )
    
    # Panel 4: High IDC bill differences
    ax4 = fig.add_subplot(gs[1, 1])
    plot_bill_differences(
        ax4,
        high_dc_high_hp,
        high_dc_bau_hp,
        "High",
        "(d)"
    )
    
    # Save figure to output directory (v5: real annual prices)
    fig.savefig(OUTPUT_DIR / "subtransmission_capacity_factor_and_bill_differences.png", dpi=300, bbox_inches='tight')
    print(f"Saved figure: {OUTPUT_DIR / 'subtransmission_capacity_factor_and_bill_differences.png'}")
    plt.show()


# =========================
# Main execution
# =========================

def main():
    print("=" * 60)
    print("Multi-Scenario Electricity Rate Comparison")
    print("=" * 60)
    print()
    
    # Load all scenarios
    scenario_data = load_all_scenarios()
    
    if not scenario_data:
        print("No scenarios loaded successfully!")
        return
    
    # Initialize specific colors for all scenarios
    _initialize_scenario_colors(scenario_data)
    
    print()
    print(f"Successfully loaded {len(scenario_data)} scenarios")
    print()
    
    # Create comparison plots
    print("Generating annual comparison plots...")
    plot_scenario_comparison(scenario_data)
    
    print()
    print("Generating residential and commercial utility bills comparison...")
    print()
    print("=" * 80)
    print("ELECTRICITY BILL CALCULATION DEBUG OUTPUT")
    print("=" * 80)
    plot_residential_and_commercial_utility_bills_comparison(scenario_data)
    print("=" * 80)
    print()
    
    print()
    print("Generating demand load shapes figure...")
    plot_demand_load_shapes(scenario_data)
    
    print()
    print("Generating subtransmission capacity factor comparison...")
    plot_subtransmission_capacity_factor_comparison(scenario_data)
    
    print()
    print("Done!")


if __name__ == "__main__":
    main()

