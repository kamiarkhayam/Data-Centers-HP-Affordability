"""
hp_npv_postprocessing_v2.py

NPV-based HP benefit-cost postprocessing script.

CHANGELOG (from hp_bca_postprocessing_v3.py):
============================================
- NPV primary: NPV metrics are now the main outputs (NPV_prog, NPV_social, NPV_part)
- System-cost welfare: Program/social benefits based on total system production cost 
  savings (from Output_Costs), not private bill savings
- Cohort lifetime + replacements: Option B implementation - benefits accrue only while
  each cohort is within its L=15 year service life; replacements modeled within horizon
- Piecewise period expansion: No linear interpolation; period values held constant
  across all years within each TEMOA period
- MCGF + leakage: Added marginal cost of government funds (default 15%) and 
  leakage (bau_credit_share=0.5 by default - 50% of BAU installs receive credit)
- Bills as incidence only: Bill impacts reported separately, not in welfare NPVs by default

Accounting (for paper):
- Welfare NPVs use PV_Sys + SCC (PV_Clim) + external health only; bills are incidence only
  unless --include-bills-in-welfare=1 (default 0).
- Social cost = PV_C_total (induced capex only, including induced replacements).
  BAU replacements affect only leakage incentives (PV_C_inc_leak), not PV_C_total.
- Program cost = incentives on induced + leakage on BAU + admin + MCGF; MCGF is in
  program NPV only, not in social NPV.
- Participant benefits (health/safety/resale) use surviving induced stock (age < L),
  not cumulative adoption.
- System-cost/climate/health benefits beyond model end year: tail_mode=hold_last
  (extend last period value); document this approximation in the paper.

Territory basis and scaling:
- territory-basis controls whether PJM DOM zone (PJMD) model outputs are used directly
  (--territory-basis=pjmd) or scaled to the Dominion LSE retail footprint 
  (--territory-basis=dom_lse).
- For dom_lse, a scalar s = E_DOM_LSE / E_DOM_ZONE is applied to PJMD-derived totals,
  with default 2025 values E_DOM_LSE_GWh=99674 (Dominion IRP DOM LSE sales) and
  E_DOM_ZONE_GWh=131194 (PJM DOM zone annual net energy), so s ≈ 0.76 by default.
- Scaled quantities (when dom_lse) include PV_Sys, PV_Clim, PV_HealthExt, all bill
  savings PV_B* (low/high/avg/res/com), and total CO2 avoided (tons).
- Quantities that remain unscaled (already on a customer/retail basis) include
  PV_C_total, PV_C_prog, PV_C_part, capex streams, and private adders
  (PV_PrivHealth, PV_PrivSafety, PV_Resale_res, PV_Resale_com).

Key assumptions:
- Heat pump service life L = 15 years
- Leakage share λ = 0.5 (50% of BAU HP installs receive the credit)
- Option B: cohort-consistent lifetime with replacements

Example:
  python hp_npv_postprocessing_v2.py ^
      --res-cost 5000 ^
      --com-cost 14000 ^
      --discount-rate 0.05 ^
      --base-year 2025 ^
      --adoption-end-year 2040 ^
      --hp-lifetime-years 15 ^
      --bau-credit-share 0.5 ^
      --mcgf-rate 0.15 ^
      --admin-rate 0.05 ^
      --f-values 0.1 0.2 0.3 0.4 0.5 0.6 ^
      --output-csv hp_npv_results.csv ^
      --verbose
"""

from __future__ import annotations

import argparse
import io
import sqlite3
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Avoid UnicodeEncodeError on Windows when base module prints checkmarks/symbols
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd

# Import base module for scenario loading
import sqlite_to_electricity_rate_computation_plotting_multi_scenario as base

# ============================================================================
# CONSTANTS
# ============================================================================

# Default energy totals for territory scaling (GWh, 2025)
E_DOM_LSE_DEFAULT_GWH = 99_674.0   # Dominion IRP DOM LSE total sales
E_DOM_ZONE_DEFAULT_GWH = 131_194.0  # PJM DOM zone annual net energy

# Temoa discount parameters
TEMOA_DISCOUNT_RATE = 0.05
TEMOA_BASE_YEAR = 2025

# Period structure from Temoa
PERIOD_STRUCTURE = {
    2025: (2025, 2027),  # 2 years: 2025-2026
    2027: (2027, 2030),  # 3 years: 2027-2029
    2030: (2030, 2035),  # 5 years: 2030-2034
    2035: (2035, 2040),  # 5 years: 2035-2039
    2040: (2040, 2045),  # 5 years: 2040-2044
    2045: (2045, 2050),  # 5 years: 2045-2049
    2050: (2050, 2055),  # 5 years: 2050-2054
}

# Heat pump service life (years)
DEFAULT_HP_LIFETIME_YEARS = 15

# Leakage: fraction of BAU adopters who receive credit
DEFAULT_BAU_CREDIT_SHARE = 0.5

# Program overhead rates
DEFAULT_ADMIN_RATE = 0.05
DEFAULT_MCGF_RATE = 0.15  # Marginal cost of government funds

# SCC and external health
SCC_CO2_2020 = 185.0
INFLATION_2020_TO_2025 = 1.25
SCC_CO2 = SCC_CO2_2020 * INFLATION_2020_TO_2025  # 231.25 $/tCO2 in 2025 dollars
HEALTH_EXT_USD_PER_TCO2 = 148.0

# Private participant adders (residential only)
HEALTH_PRIV_RES_USD_PER_HH_YR = 768.58
SAFETY_PRIV_RES_USD_PER_HH_YR = 45.05

# Resale value premium
RES_RESALE_PREMIUM_FRAC = 0.057
COM_RESALE_PREMIUM_FRAC = 0.057
RES_UNIT_PRICE = 425_000.0
COM_UNIT_PRICE = 1_465_000.0
RES_SALE_PROB = 0.040
COM_SALE_PROB = 0.0384

# Default population counts
DEFAULT_N_RES = 2_000_000
DEFAULT_N_COM = 500_000


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_period_for_year(year: int) -> int:
    """Return the TEMOA period that contains a given year."""
    for period, (start, end) in sorted(PERIOD_STRUCTURE.items()):
        if start <= year < end:
            return period
    # Beyond known periods: return last known period
    return max(PERIOD_STRUCTURE.keys())


def expand_period_to_years(period: int, value: float) -> Dict[int, float]:
    """Expand a period value to all years in that period (piecewise constant)."""
    if period in PERIOD_STRUCTURE:
        start, end = PERIOD_STRUCTURE[period]
    else:
        # Assume 5-year period
        start = period
        end = period + 5
    return {y: value for y in range(start, end)}


def expand_periods_to_annual_series(
    periods: Iterable[int],
    values: Iterable[float],
    start_year: int,
    end_year: int,
    tail_mode: str = "hold_last",
) -> pd.Series:
    """
    Expand period-level values to annual series using piecewise-constant expansion.
    
    NO linear interpolation - each period's value is held constant for all years
    within that period.
    
    Args:
        periods: TEMOA period years (e.g., 2025, 2027, 2030, 2035, 2040)
        values: Values at each period
        start_year: Start of annual series
        end_year: End of annual series (inclusive)
        tail_mode: How to handle years beyond last period
            - "hold_last": Hold last period value constant
            - "zero": Set to zero beyond last period
    
    Returns:
        pd.Series indexed by year
    """
    periods = list(periods)
    values = list(values)
    
    if len(periods) != len(values):
        raise ValueError("periods and values must have same length")
    
    if len(periods) == 0:
        return pd.Series(0.0, index=range(start_year, end_year + 1))
    
    # Build mapping from period -> value
    period_vals = dict(zip(periods, values))
    sorted_periods = sorted(period_vals.keys())
    
    # Expand each period to its constituent years
    annual = {}
    for period in sorted_periods:
        val = period_vals[period]
        expanded = expand_period_to_years(period, val)
        annual.update(expanded)
    
    # Build full annual series
    result = {}
    last_known_value = values[-1] if values else 0.0
    
    for y in range(start_year, end_year + 1):
        if y in annual:
            result[y] = annual[y]
        elif y < min(annual.keys()) if annual else start_year:
            # Before first period: use first value
            result[y] = values[0] if values else 0.0
        else:
            # After last period
            if tail_mode == "hold_last":
                result[y] = last_known_value
            else:  # zero
                result[y] = 0.0
    
    return pd.Series(result, name="value").sort_index()


def discount_factors(years: Iterable[int], r: float, base_year: int) -> pd.Series:
    """Compute discount factors: DF_y = 1 / (1 + r)^(y - base_year)"""
    years_arr = np.array(sorted(set(int(y) for y in years)), dtype=int)
    exp = (years_arr - int(base_year)).astype(float)
    df = 1.0 / np.power(1.0 + float(r), exp)
    return pd.Series(df, index=pd.Index(years_arr, name="year"), name="DF")


def present_value(series_by_year: pd.Series, df_by_year: pd.Series) -> float:
    """Compute PV = Σ (value_y × DF_y)"""
    common = series_by_year.index.intersection(df_by_year.index)
    if len(common) == 0:
        return 0.0
    return float((series_by_year.loc[common].astype(float) * df_by_year.loc[common].astype(float)).sum())


# ============================================================================
# SCENARIO MAPPING
# ============================================================================

def _normalize_name(s: str) -> str:
    s2 = str(s).strip().lower()
    s2 = s2.replace("–", "-").replace("—", "-")
    s2 = " ".join(s2.split())
    return s2


def _contains_all(haystack: str, needles: Iterable[str]) -> bool:
    h = _normalize_name(haystack)
    return all(_normalize_name(n) in h for n in needles)


def _contains_any(haystack: str, needles: Iterable[str]) -> bool:
    h = _normalize_name(haystack)
    return any(_normalize_name(n) in h for n in needles)


@dataclass(frozen=True)
class ScenarioMapping:
    low_dc_bau: str
    low_dc_high: str
    high_dc_bau: str
    high_dc_high: str


def infer_required_scenarios(scenario_names: Iterable[str]) -> ScenarioMapping:
    """Robustly match the four required scenarios."""
    names = list(scenario_names)

    def find_one(label: str, required: List[str], any_of: Optional[List[str]] = None,
                 forbid: Optional[List[str]] = None) -> str:
        matches = []
        for n in names:
            if not _contains_all(n, required):
                continue
            if any_of and not _contains_any(n, any_of):
                continue
            if forbid and _contains_any(n, forbid):
                continue
            matches.append(n)
        if len(matches) == 0:
            raise RuntimeError(f"Could not find scenario for {label}. Available: {names}")
        if len(matches) > 1:
            raise RuntimeError(f"Ambiguous match for {label}: {matches}")
        return matches[0]

    return ScenarioMapping(
        low_dc_bau=find_one("LOW_DC_BAU", ["bau"], ["low dc", "conservative"], ["high dc", "base growth"]),
        low_dc_high=find_one("LOW_DC_HIGH", ["high hp"], ["low dc", "conservative"], ["high dc", "base growth"]),
        high_dc_bau=find_one("HIGH_DC_BAU", ["bau"], ["high dc", "base growth"], ["low dc", "conservative"]),
        high_dc_high=find_one("HIGH_DC_HIGH", ["high hp"], ["high dc", "base growth"], ["low dc", "conservative"]),
    )


# ============================================================================
# ADOPTION AND COHORT TRACKING (Option B with replacements)
# ============================================================================

def logistic(t: np.ndarray, t_mid: float, k: float, A_min: float, A_max: float) -> np.ndarray:
    """Logistic adoption curve."""
    return A_min + (A_max - A_min) / (1.0 + np.exp(-k * (t - t_mid)))


def compute_adoption_shares_by_year(
    years: Iterable[int],
    adoption_end_year: int,
) -> pd.DataFrame:
    """
    Compute HP adoption shares by year.
    
    Adoption shares grow until adoption_end_year, then freeze.
    
    BAU: linear from 40% (2025) to 50% (2040)
    High HP: logistic from 40% to 90%
    """
    years_arr = np.array(sorted(set(int(y) for y in years)), dtype=float)
    
    # Clamp years for adoption calculation (freeze after adoption_end_year)
    years_for_adoption = np.minimum(years_arr, float(adoption_end_year))
    
    # BAU linear
    A_bau = 0.40 + (0.50 - 0.40) * (years_for_adoption - 2025.0) / (2040.0 - 2025.0)
    A_bau = np.clip(A_bau, 0.40, 0.50)
    
    # High HP logistic
    A_high = logistic(years_for_adoption, t_mid=2032.0, k=0.5, A_min=0.40, A_max=0.90)
    A_high = np.clip(A_high, 0.40, 0.90)
    
    return pd.DataFrame({
        "year": years_arr.astype(int),
        "A_res_BAU": A_bau,
        "A_res_High": A_high,
        "A_com_BAU": A_bau,
        "A_com_High": A_high,
    }).set_index("year").sort_index()


def compute_cohort_installs_with_replacements(
    adoption_shares: pd.DataFrame,
    N_res: int,
    N_com: int,
    hp_lifetime: int,
    include_replacements: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute annual install flows with cohort tracking and replacements.
    
    For each scenario (BAU, High) and sector (res, com):
    - Track installed stock by cohort (install year)
    - New installs = max(0, desired_stock - existing_stock) + replacement_installs
    - Replacements: cohorts reaching end-of-life (age >= L) are replaced
    
    Returns:
        (bau_installs_df, high_installs_df) with columns:
            year, Install_res, Install_com, Stock_res, Stock_com
    """
    years = adoption_shares.index.tolist()
    
    def compute_for_scenario(scenario: str, N_res: int, N_com: int) -> pd.DataFrame:
        """Compute installs for one scenario."""
        A_res_col = f"A_res_{scenario}"
        A_com_col = f"A_com_{scenario}"
        
        # Cohort tracking: {install_year: {res: count, com: count}}
        cohorts: Dict[int, Dict[str, float]] = {}
        
        results = []
        
        for year in years:
            # Desired stock based on adoption share
            A_res = adoption_shares.loc[year, A_res_col]
            A_com = adoption_shares.loc[year, A_com_col]
            desired_stock_res = float(N_res) * A_res
            desired_stock_com = float(N_com) * A_com
            
            # Current surviving stock (cohorts with age < L)
            surviving_res = 0.0
            surviving_com = 0.0
            expired_res = 0.0
            expired_com = 0.0
            
            for install_year, counts in list(cohorts.items()):
                age = year - install_year
                if age < hp_lifetime:
                    surviving_res += counts.get("res", 0.0)
                    surviving_com += counts.get("com", 0.0)
                else:
                    # Cohort expired
                    expired_res += counts.get("res", 0.0)
                    expired_com += counts.get("com", 0.0)
            
            # New installs to reach desired stock
            new_installs_res = max(0.0, desired_stock_res - surviving_res)
            new_installs_com = max(0.0, desired_stock_com - surviving_com)
            
            # Replacement installs (if enabled)
            replacement_res = 0.0
            replacement_com = 0.0
            if include_replacements:
                # Replace expired cohorts
                replacement_res = expired_res
                replacement_com = expired_com
            
            # Total installs this year
            total_install_res = new_installs_res + replacement_res
            total_install_com = new_installs_com + replacement_com
            
            # Add this year's cohort
            if total_install_res > 0 or total_install_com > 0:
                cohorts[year] = {"res": total_install_res, "com": total_install_com}
            
            # Remove expired cohorts from tracking
            cohorts = {y: c for y, c in cohorts.items() if (year - y) < hp_lifetime}
            
            # Current total stock (surviving + new)
            stock_res = surviving_res + total_install_res
            stock_com = surviving_com + total_install_com
            
            results.append({
                "year": year,
                "Install_res": total_install_res,
                "Install_com": total_install_com,
                "Stock_res": stock_res,
                "Stock_com": stock_com,
                "NewInstall_res": new_installs_res,
                "NewInstall_com": new_installs_com,
                "Replacement_res": replacement_res,
                "Replacement_com": replacement_com,
            })
        
        return pd.DataFrame(results).set_index("year")
    
    bau_df = compute_for_scenario("BAU", N_res, N_com)
    high_df = compute_for_scenario("High", N_res, N_com)
    
    return bau_df, high_df


def compute_induced_installs(
    bau_installs: pd.DataFrame,
    high_installs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute induced (incremental) installs and surviving induced stock: High - BAU.
    
    - Install_induced_* = annual installs that are incremental (includes replacements
      of induced cohorts only; BAU installs/replacements are not in this stream).
    - Stock_induced_* = surviving induced stock (age < L): difference between High
      and BAU surviving stocks. Use this for participant benefits (health/safety/resale),
      NOT cumulative adoption, to avoid overcounting.
    """
    years = sorted(set(bau_installs.index.tolist()) | set(high_installs.index.tolist()))
    
    results = []
    for year in years:
        bau_res = bau_installs.loc[year, "Install_res"] if year in bau_installs.index else 0.0
        bau_com = bau_installs.loc[year, "Install_com"] if year in bau_installs.index else 0.0
        high_res = high_installs.loc[year, "Install_res"] if year in high_installs.index else 0.0
        high_com = high_installs.loc[year, "Install_com"] if year in high_installs.index else 0.0
        
        induced_res = high_res - bau_res
        induced_com = high_com - bau_com
        
        # Warn if negative (shouldn't happen with proper adoption curves)
        if induced_res < -1e-6 or induced_com < -1e-6:
            warnings.warn(f"Negative induced installs at year {year}: "
                         f"res={induced_res:.0f}, com={induced_com:.0f}. "
                         f"Clamping to zero.")
        
        induced_res = max(0.0, induced_res)
        induced_com = max(0.0, induced_com)
        
        # Induced stock
        bau_stock_res = bau_installs.loc[year, "Stock_res"] if year in bau_installs.index else 0.0
        bau_stock_com = bau_installs.loc[year, "Stock_com"] if year in bau_installs.index else 0.0
        high_stock_res = high_installs.loc[year, "Stock_res"] if year in high_installs.index else 0.0
        high_stock_com = high_installs.loc[year, "Stock_com"] if year in high_installs.index else 0.0
        
        induced_stock_res = max(0.0, high_stock_res - bau_stock_res)
        induced_stock_com = max(0.0, high_stock_com - bau_stock_com)
        
        results.append({
            "year": year,
            "Install_induced_res": induced_res,
            "Install_induced_com": induced_com,
            "Stock_induced_res": induced_stock_res,
            "Stock_induced_com": induced_stock_com,
        })
    
    return pd.DataFrame(results).set_index("year")


# ============================================================================
# COST CALCULATIONS
# ============================================================================

def compute_capex_streams(
    induced_installs: pd.DataFrame,
    bau_installs: pd.DataFrame,
    res_cost: float,
    com_cost: float,
    bau_credit_share: float,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Compute annual capex streams.
    
    Replacement costs are included only for induced installs (induced replacements
    are part of Install_induced_*). BAU installs (including BAU replacements) are
    used only for leakage (capex_bau_credited), not for PV_C_total.
    
    Returns:
        capex_induced: Annual capex for induced installs only, incl. replacements (M$)
        capex_bau_credited: bau_credit_share × (BAU install stream × unit cost) for leakage (M$)
        capex_total: Same as capex_induced; PV(Capex_total) = PV_C_total for social cost.
    """
    years = induced_installs.index.tolist()
    
    capex_induced = {}
    capex_bau_credited = {}
    
    for year in years:
        # Induced capex
        ind_res = induced_installs.loc[year, "Install_induced_res"]
        ind_com = induced_installs.loc[year, "Install_induced_com"]
        capex_induced[year] = (ind_res * res_cost + ind_com * com_cost) / 1e6
        
        # BAU installs that receive credit (leakage)
        bau_res = bau_installs.loc[year, "Install_res"] if year in bau_installs.index else 0.0
        bau_com = bau_installs.loc[year, "Install_com"] if year in bau_installs.index else 0.0
        capex_bau_credited[year] = bau_credit_share * (bau_res * res_cost + bau_com * com_cost) / 1e6
    
    capex_induced_series = pd.Series(capex_induced, name="Capex_induced_M")
    capex_bau_credited_series = pd.Series(capex_bau_credited, name="Capex_bau_credited_M")
    capex_total_series = capex_induced_series  # Total induced capex only
    
    return capex_induced_series, capex_bau_credited_series, capex_total_series


# ============================================================================
# SYSTEM COST ACCOUNTING (from Output_Costs)
# ============================================================================

def load_output_costs_all_scenarios(
    scenario_data: Dict[str, dict],
    region: str = "PJMD",
    sector: str = "electricity",
) -> pd.DataFrame:
    """
    Load Output_Costs table from all scenario databases.
    
    Returns DataFrame with columns:
        regions, scenario, sector, output_name, tech, vintage, output_cost
    
    Note: output_cost can be negative (credits/subsidies) - do not clip.
    """
    all_costs = []
    
    for scenario_name, data_dict in scenario_data.items():
        db_path = data_dict.get("db_path")
        if not db_path:
            continue
        
        try:
            con = sqlite3.connect(db_path)
            
            # Check what columns exist
            cursor = con.execute("PRAGMA table_info(Output_Costs)")
            columns = [row[1] for row in cursor.fetchall()]
            
            # Build query based on available columns
            if "t_periods" in columns or "periods" in columns:
                period_col = "t_periods" if "t_periods" in columns else "periods"
                query = f"""
                    SELECT regions, sector, output_name, tech, vintage, {period_col} as periods, output_cost 
                    FROM Output_Costs 
                    WHERE regions = ?
                """
            else:
                query = """
                    SELECT regions, sector, output_name, tech, vintage, output_cost 
                    FROM Output_Costs 
                    WHERE regions = ?
                """
            
            costs_df = pd.read_sql_query(query, con, params=(region,))
            con.close()
            
            if len(costs_df) > 0:
                costs_df["scenario"] = scenario_name
                # Filter by sector if specified
                if sector and "sector" in costs_df.columns:
                    costs_df = costs_df[costs_df["sector"] == sector].copy()
                all_costs.append(costs_df)
                
        except Exception as e:
            warnings.warn(f"Could not load Output_Costs for {scenario_name}: {e}")
            continue
    
    if len(all_costs) == 0:
        return pd.DataFrame()
    
    return pd.concat(all_costs, ignore_index=True)


def discover_cost_outputs(output_costs: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Discover available cost output types.
    
    Returns:
        (discounted_outputs, undiscounted_outputs)
    """
    if len(output_costs) == 0:
        return [], []
    
    all_outputs = output_costs["output_name"].unique()
    discounted = sorted([o for o in all_outputs if str(o).startswith("V_Discounted")])
    undiscounted = sorted([o for o in all_outputs if str(o).startswith("V_Undiscounted")])
    
    return discounted, undiscounted


def compute_pv_system_cost_by_scenario(
    output_costs: pd.DataFrame,
    region: str = "PJMD",
    sector: str = "electricity",
    discount_rate: float = TEMOA_DISCOUNT_RATE,
    base_year: int = TEMOA_BASE_YEAR,
) -> Dict[str, float]:
    """
    Compute PV of total system production cost per scenario.
    
    Logic:
    1. If V_Discounted* outputs exist: sum them directly (already discounted by Temoa)
    2. Else if V_Undiscounted* outputs exist: apply discounting
    
    Returns dict: scenario_name -> PV system cost (USD)
    
    Note: Does NOT clip negative values - these represent credits/subsidies.
    """
    if len(output_costs) == 0:
        return {}
    
    discounted, undiscounted = discover_cost_outputs(output_costs)
    
    results = {}
    
    for scenario, group in output_costs.groupby("scenario"):
        if len(discounted) > 0:
            # Use discounted outputs (already PV)
            mask = group["output_name"].isin(discounted)
            pv = group.loc[mask, "output_cost"].sum()
        elif len(undiscounted) > 0:
            # Use undiscounted outputs - need to apply discounting
            mask = group["output_name"].isin(undiscounted)
            subset = group.loc[mask].copy()
            
            # Determine timing column
            if "periods" in subset.columns and subset["periods"].notna().any():
                timing_col = "periods"
            elif "vintage" in subset.columns and subset["vintage"].notna().any():
                timing_col = "vintage"
                warnings.warn(f"Using vintage as timing proxy for {scenario} (approximation)")
            else:
                # No timing info - cannot discount properly
                warnings.warn(f"No timing info for {scenario} - using sum without discounting")
                pv = subset["output_cost"].sum()
                results[scenario] = float(pv)
                continue
            
            # Apply discounting
            pv = 0.0
            for _, row in subset.iterrows():
                year = int(row[timing_col])
                cost = float(row["output_cost"])
                df = 1.0 / ((1.0 + discount_rate) ** (year - base_year))
                pv += cost * df
        else:
            # No cost outputs
            pv = 0.0
        
        results[scenario] = float(pv)
    
    return results


def compute_avoided_system_cost(
    pv_syscost_by_scen: Dict[str, float],
    mapping: ScenarioMapping,
    verbose: bool = False,
) -> Tuple[float, float, float]:
    """
    Compute avoided system cost PV (BAU - High HP), averaged over DC scenarios.
    
    Returns:
        (PV_Sys_low_M, PV_Sys_high_M, PV_Sys_M) in million USD
    """
    pv_low_bau = pv_syscost_by_scen.get(mapping.low_dc_bau, np.nan)
    pv_low_high = pv_syscost_by_scen.get(mapping.low_dc_high, np.nan)
    pv_high_bau = pv_syscost_by_scen.get(mapping.high_dc_bau, np.nan)
    pv_high_high = pv_syscost_by_scen.get(mapping.high_dc_high, np.nan)
    
    if np.isnan(pv_low_bau) or np.isnan(pv_low_high):
        PV_Sys_low_M = np.nan
    else:
        PV_Sys_low_M = (pv_low_bau - pv_low_high) / 1e6
    
    if np.isnan(pv_high_bau) or np.isnan(pv_high_high):
        PV_Sys_high_M = np.nan
    else:
        PV_Sys_high_M = (pv_high_bau - pv_high_high) / 1e6
    
    if np.isnan(PV_Sys_low_M) and np.isnan(PV_Sys_high_M):
        PV_Sys_M = np.nan
    elif np.isnan(PV_Sys_low_M):
        PV_Sys_M = PV_Sys_high_M
    elif np.isnan(PV_Sys_high_M):
        PV_Sys_M = PV_Sys_low_M
    else:
        PV_Sys_M = 0.5 * (PV_Sys_low_M + PV_Sys_high_M)
    
    if verbose:
        print("System Cost PV Computation:")
        print(f"  Low DC BAU:  {pv_low_bau/1e9 if not np.isnan(pv_low_bau) else 'N/A':,.3f} B$")
        print(f"  Low DC High: {pv_low_high/1e9 if not np.isnan(pv_low_high) else 'N/A':,.3f} B$")
        print(f"  ΔPV_sys_lowDC:  {PV_Sys_low_M:,.3f} M$" if not np.isnan(PV_Sys_low_M) else "  ΔPV_sys_lowDC:  N/A")
        print(f"  High DC BAU:  {pv_high_bau/1e9 if not np.isnan(pv_high_bau) else 'N/A':,.3f} B$")
        print(f"  High DC High: {pv_high_high/1e9 if not np.isnan(pv_high_high) else 'N/A':,.3f} B$")
        print(f"  ΔPV_sys_highDC: {PV_Sys_high_M:,.3f} M$" if not np.isnan(PV_Sys_high_M) else "  ΔPV_sys_highDC: N/A")
        print(f"  PV_Sys (avg):   {PV_Sys_M:,.3f} M$" if not np.isnan(PV_Sys_M) else "  PV_Sys (avg):   N/A")
        print()
    
    return PV_Sys_low_M, PV_Sys_high_M, PV_Sys_M


# ============================================================================
# EMISSIONS AND CLIMATE/HEALTH BENEFITS
# ============================================================================

def load_output_emissions_all_scenarios(
    scenario_data: Dict[str, dict],
    region: str = "PJMD",
) -> pd.DataFrame:
    """Load Output_Emissions from all scenario databases."""
    all_emissions = []
    
    for scenario_name, data_dict in scenario_data.items():
        db_path = data_dict.get("db_path")
        if not db_path:
            continue
        
        try:
            con = sqlite3.connect(db_path)
            emissions_df = pd.read_sql_query(
                """SELECT regions, sector, t_periods, emissions_comm, tech, vintage, emissions 
                   FROM Output_Emissions WHERE regions = ?""",
                con, params=(region,)
            )
            con.close()
            
            if len(emissions_df) > 0:
                emissions_df["scenario"] = scenario_name
                all_emissions.append(emissions_df)
        except Exception:
            continue
    
    if len(all_emissions) == 0:
        return pd.DataFrame()
    
    return pd.concat(all_emissions, ignore_index=True)


def compute_co2_by_period_scenario(
    output_emissions: pd.DataFrame,
    region: str = "PJMD",
) -> Dict[str, pd.Series]:
    """Compute CO2 emissions by period and scenario."""
    if len(output_emissions) == 0:
        return {}
    
    mask = (output_emissions["regions"] == region) & (output_emissions["emissions_comm"] == "CO2")
    df = output_emissions.loc[mask].copy()
    
    if len(df) == 0:
        return {}
    
    results = {}
    for scenario, group in df.groupby("scenario"):
        s = group.groupby("t_periods")["emissions"].sum().sort_index()
        results[scenario] = s
    
    return results


def compute_pv_climate_benefit(
    co2_by_period: Dict[str, pd.Series],
    mapping: ScenarioMapping,
    base_year: int,
    discount_rate: float,
    bca_end_year: int,
    scc: float = SCC_CO2,
    tail_mode: str = "hold_last",
) -> Tuple[float, float, float]:
    """
    Compute PV of climate benefit (avoided CO2 × SCC).
    
    Uses piecewise-constant expansion for emissions. For years beyond the last
    model period, tail_mode applies: hold_last (default) extends the last
    period's benefit level—document this approximation in the paper; zero sets
    benefits to zero.
    """
    def compute_for_dc(scen_bau: str, scen_high: str) -> float:
        co2_bau = co2_by_period.get(scen_bau, pd.Series(dtype=float))
        co2_high = co2_by_period.get(scen_high, pd.Series(dtype=float))
        
        if len(co2_bau) == 0 and len(co2_high) == 0:
            return 0.0
        
        # Get all periods
        periods = sorted(set(co2_bau.index.tolist()) | set(co2_high.index.tolist()))
        if len(periods) == 0:
            return 0.0
        
        # Compute delta emissions by period
        delta_by_period = {}
        for p in periods:
            e_bau = float(co2_bau.get(p, 0.0))
            e_high = float(co2_high.get(p, 0.0))
            delta_by_period[p] = e_bau - e_high  # tons CO2 avoided
        
        # Expand to annual series
        annual_delta = expand_periods_to_annual_series(
            delta_by_period.keys(),
            delta_by_period.values(),
            start_year=base_year,
            end_year=bca_end_year,
            tail_mode=tail_mode,
        )
        
        # Compute PV
        df_by_year = discount_factors(annual_delta.index, discount_rate, base_year)
        annual_benefit = annual_delta * scc / 1e6  # Convert to M$
        
        return present_value(annual_benefit, df_by_year)
    
    PV_low = compute_for_dc(mapping.low_dc_bau, mapping.low_dc_high)
    PV_high = compute_for_dc(mapping.high_dc_bau, mapping.high_dc_high)
    PV_avg = 0.5 * (PV_low + PV_high)
    
    return PV_low, PV_high, PV_avg


def compute_pv_external_health(
    co2_by_period: Dict[str, pd.Series],
    mapping: ScenarioMapping,
    base_year: int,
    discount_rate: float,
    bca_end_year: int,
    health_per_tco2: float = HEALTH_EXT_USD_PER_TCO2,
    tail_mode: str = "hold_last",
) -> Tuple[float, float, float]:
    """Compute PV of external health benefits (per tCO2)."""
    # Same logic as climate, different rate
    return compute_pv_climate_benefit(
        co2_by_period, mapping, base_year, discount_rate, bca_end_year,
        scc=health_per_tco2, tail_mode=tail_mode,
    )


def compute_total_co2_avoided(
    co2_by_period: Dict[str, pd.Series],
    mapping: ScenarioMapping,
) -> float:
    """Compute total undiscounted CO2 avoided (tons)."""
    def compute_for_dc(scen_bau: str, scen_high: str) -> float:
        co2_bau = co2_by_period.get(scen_bau, pd.Series(dtype=float))
        co2_high = co2_by_period.get(scen_high, pd.Series(dtype=float))
        
        total_bau = co2_bau.sum() if len(co2_bau) > 0 else 0.0
        total_high = co2_high.sum() if len(co2_high) > 0 else 0.0
        
        return total_bau - total_high
    
    delta_low = compute_for_dc(mapping.low_dc_bau, mapping.low_dc_high)
    delta_high = compute_for_dc(mapping.high_dc_bau, mapping.high_dc_high)
    
    return 0.5 * (delta_low + delta_high)


# ============================================================================
# PRIVATE PARTICIPANT ADDERS (with surviving stock)
# ============================================================================

def compute_private_adders_with_surviving_stock(
    induced_installs: pd.DataFrame,
    df_by_year: pd.Series,
    health_per_hh_yr: float = HEALTH_PRIV_RES_USD_PER_HH_YR,
    safety_per_hh_yr: float = SAFETY_PRIV_RES_USD_PER_HH_YR,
    res_resale_premium: float = RES_RESALE_PREMIUM_FRAC,
    com_resale_premium: float = COM_RESALE_PREMIUM_FRAC,
    res_unit_price: float = RES_UNIT_PRICE,
    com_unit_price: float = COM_UNIT_PRICE,
    res_sale_prob: float = RES_SALE_PROB,
    com_sale_prob: float = COM_SALE_PROB,
) -> Tuple[float, float, float, float]:
    """
    Compute PV of private participant adders using SURVIVING induced stock only.
    
    Correct: benefits ∝ surviving induced stock (cohorts with age < L).
    Wrong (would overcount): benefits ∝ cumulative incremental adoption.
    
    induced_installs.Stock_induced_* is the surviving induced stock (High - BAU
    surviving stocks from cohort tracking). Health/safety apply to res;
    resale applies to both res and com.
    
    Returns:
        (PV_PrivHealth_res, PV_PrivSafety_res, PV_Resale_res, PV_Resale_com) in M$
    """
    years = induced_installs.index.tolist()
    
    health_annual = {}
    safety_annual = {}
    resale_res_annual = {}
    resale_com_annual = {}
    
    for year in years:
        # Surviving induced stock only (age < L); NOT cumulative adoption
        stock_res = induced_installs.loc[year, "Stock_induced_res"]
        stock_com = induced_installs.loc[year, "Stock_induced_com"]
        
        # Health and safety (residential only)
        health_annual[year] = stock_res * health_per_hh_yr / 1e6
        safety_annual[year] = stock_res * safety_per_hh_yr / 1e6
        
        # Resale (both sectors)
        resale_res_annual[year] = stock_res * res_sale_prob * res_resale_premium * res_unit_price / 1e6
        resale_com_annual[year] = stock_com * com_sale_prob * com_resale_premium * com_unit_price / 1e6
    
    PV_Health = present_value(pd.Series(health_annual), df_by_year)
    PV_Safety = present_value(pd.Series(safety_annual), df_by_year)
    PV_Resale_res = present_value(pd.Series(resale_res_annual), df_by_year)
    PV_Resale_com = present_value(pd.Series(resale_com_annual), df_by_year)
    
    return PV_Health, PV_Safety, PV_Resale_res, PV_Resale_com


# ============================================================================
# BILL IMPACTS (for incidence reporting, NOT welfare)
# ============================================================================

def compute_annual_bill_tables(
    scenario_data: Dict[str, dict],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """
    Compute annual bills by scenario (for incidence reporting).
    
    Returns:
        (res_bills, com_bills) dicts: scenario -> DataFrame(periods, total_bill_M)
    """
    res_bills = {}
    com_bills = {}
    
    for scenario_name, data in scenario_data.items():
        annual_prices = data.get("annual", pd.DataFrame())
        res_demand = data.get("res_demand", pd.DataFrame())
        com_demand = data.get("com_demand", pd.DataFrame())
        gas_prices = data.get("gas_prices", pd.DataFrame())
        res_gas_demand = data.get("res_gas_demand", pd.DataFrame())
        com_gas_demand = data.get("com_gas_demand", pd.DataFrame())
        
        if annual_prices is None or len(annual_prices) == 0:
            res_bills[scenario_name] = pd.DataFrame(columns=["periods", "total_bill_M"])
            com_bills[scenario_name] = pd.DataFrame(columns=["periods", "total_bill_M"])
            continue
        
        res_rows = []
        com_rows = []
        
        for period in annual_prices["periods"].unique():
            period = int(period)
            period_prices = annual_prices[annual_prices["periods"] == period]
            
            # Residential
            res_elec_price = float(period_prices["pbar_res_$perMWh"].iloc[0]) if "pbar_res_$perMWh" in period_prices.columns else 0.0
            res_elec_demand = 0.0
            if "periods" in res_demand.columns:
                rd = res_demand[res_demand["periods"] == period]
                if "demand_total_MWh" in rd.columns:
                    res_elec_demand = float(rd["demand_total_MWh"].sum())
            
            res_gas_price = 0.0
            res_gas_dem = 0.0
            if gas_prices is not None and len(gas_prices) > 0:
                gp = gas_prices[gas_prices["periods"] == period] if "periods" in gas_prices.columns else pd.DataFrame()
                if len(gp) > 0 and "pbar_enduse_$perUnit" in gp.columns:
                    res_gas_price = float(gp["pbar_enduse_$perUnit"].iloc[0])
            if res_gas_demand is not None and len(res_gas_demand) > 0 and "periods" in res_gas_demand.columns:
                rgd = res_gas_demand[res_gas_demand["periods"] == period]
                if len(rgd) > 0 and "demand_total_MWh_gas" in rgd.columns:
                    res_gas_dem = float(rgd["demand_total_MWh_gas"].sum())
            
            res_bill = (res_elec_price * res_elec_demand + res_gas_price * res_gas_dem) / 1e6
            res_rows.append({"periods": period, "total_bill_M": res_bill})
            
            # Commercial
            com_elec_price = float(period_prices["pbar_com_$perMWh"].iloc[0]) if "pbar_com_$perMWh" in period_prices.columns else 0.0
            com_elec_demand = 0.0
            if "periods" in com_demand.columns:
                cd = com_demand[com_demand["periods"] == period]
                if "demand_total_MWh" in cd.columns:
                    com_elec_demand = float(cd["demand_total_MWh"].sum())
            
            com_gas_dem = 0.0
            if com_gas_demand is not None and len(com_gas_demand) > 0 and "periods" in com_gas_demand.columns:
                cgd = com_gas_demand[com_gas_demand["periods"] == period]
                if len(cgd) > 0 and "demand_total_MWh_gas" in cgd.columns:
                    com_gas_dem = float(cgd["demand_total_MWh_gas"].sum())
            
            com_bill = (com_elec_price * com_elec_demand + res_gas_price * com_gas_dem) / 1e6
            com_rows.append({"periods": period, "total_bill_M": com_bill})
        
        res_bills[scenario_name] = pd.DataFrame(res_rows).sort_values("periods") if res_rows else pd.DataFrame(columns=["periods", "total_bill_M"])
        com_bills[scenario_name] = pd.DataFrame(com_rows).sort_values("periods") if com_rows else pd.DataFrame(columns=["periods", "total_bill_M"])
    
    return res_bills, com_bills


def compute_pv_bill_savings(
    res_bills: Dict[str, pd.DataFrame],
    com_bills: Dict[str, pd.DataFrame],
    mapping: ScenarioMapping,
    base_year: int,
    discount_rate: float,
    bca_end_year: int,
    tail_mode: str = "hold_last",
) -> Tuple[float, float, float, float, float]:
    """
    Compute PV of bill savings (BAU - High HP).
    
    Returns:
        (PV_B_low, PV_B_high, PV_B_avg, PV_B_res, PV_B_com) in M$
    """
    def compute_for_dc(scen_bau: str, scen_high: str) -> Tuple[float, float, float]:
        """Returns (total, res, com) PV bill savings."""
        res_bau = res_bills.get(scen_bau, pd.DataFrame(columns=["periods", "total_bill_M"]))
        res_high = res_bills.get(scen_high, pd.DataFrame(columns=["periods", "total_bill_M"]))
        com_bau = com_bills.get(scen_bau, pd.DataFrame(columns=["periods", "total_bill_M"]))
        com_high = com_bills.get(scen_high, pd.DataFrame(columns=["periods", "total_bill_M"]))
        
        # Compute bill savings by period (union of periods from both scenarios)
        periods_bau = res_bau["periods"].tolist() if len(res_bau) > 0 else []
        periods_high = res_high["periods"].tolist() if len(res_high) > 0 else []
        periods = sorted(set(periods_bau + periods_high))
        
        if len(periods) == 0:
            return 0.0, 0.0, 0.0
        
        res_savings = {}
        com_savings = {}
        
        for p in periods:
            rb = float(res_bau[res_bau["periods"] == p]["total_bill_M"].iloc[0]) if len(res_bau[res_bau["periods"] == p]) > 0 else 0.0
            rh = float(res_high[res_high["periods"] == p]["total_bill_M"].iloc[0]) if len(res_high[res_high["periods"] == p]) > 0 else 0.0
            res_savings[p] = rb - rh
            
            cb = float(com_bau[com_bau["periods"] == p]["total_bill_M"].iloc[0]) if len(com_bau[com_bau["periods"] == p]) > 0 else 0.0
            ch = float(com_high[com_high["periods"] == p]["total_bill_M"].iloc[0]) if len(com_high[com_high["periods"] == p]) > 0 else 0.0
            com_savings[p] = cb - ch
        
        # Expand to annual
        res_annual = expand_periods_to_annual_series(
            res_savings.keys(), res_savings.values(),
            base_year, bca_end_year, tail_mode
        )
        com_annual = expand_periods_to_annual_series(
            com_savings.keys(), com_savings.values(),
            base_year, bca_end_year, tail_mode
        )
        
        df_by_year = discount_factors(range(base_year, bca_end_year + 1), discount_rate, base_year)
        
        pv_res = present_value(res_annual, df_by_year)
        pv_com = present_value(com_annual, df_by_year)
        
        return pv_res + pv_com, pv_res, pv_com
    
    total_low, res_low, com_low = compute_for_dc(mapping.low_dc_bau, mapping.low_dc_high)
    total_high, res_high, com_high = compute_for_dc(mapping.high_dc_bau, mapping.high_dc_high)
    
    PV_B_low = total_low
    PV_B_high = total_high
    PV_B_avg = 0.5 * (PV_B_low + PV_B_high)
    PV_B_res = 0.5 * (res_low + res_high)
    PV_B_com = 0.5 * (com_low + com_high)
    
    return PV_B_low, PV_B_high, PV_B_avg, PV_B_res, PV_B_com


# ============================================================================
# NPV TABLE COMPUTATION
# ============================================================================

def compute_npv_table(
    f_values: List[float],
    PV_C_total: float,
    capex_induced_series: pd.Series,
    capex_bau_credited_series: pd.Series,
    df_by_year: pd.Series,
    PV_Sys: float,
    PV_Clim: float,
    PV_HealthExt: float,
    PV_PrivHealth: float,
    PV_PrivSafety: float,
    PV_Resale_res: float,
    PV_Resale_com: float,
    PV_B: Optional[float],
    include_bills_in_welfare: bool,
    admin_rate: float,
    mcgf_rate: float,
) -> pd.DataFrame:
    """
    Compute main NPV results table.
    
    Cost accounting:
    - Social cost: PV_C_total only (full capex for induced installs; no MCGF).
    - Program cost: incentives on induced + leakage on BAU + admin + MCGF.
      MCGF is included in PV_C_prog only; do not add MCGF to social NPV.
    
    Welfare benefits (program/social): PV_Sys + PV_Clim (SCC) + PV_HealthExt only.
    Bills are incidence only; they are NOT added to welfare unless
    include_bills_in_welfare=True (default False) to avoid double counting.
    
    NPV Definitions:
    - NPV_prog   = PV_ProgBenefits - PV_C_prog   (program perspective, includes MCGF)
    - NPV_social = PV_SocialBenefits - PV_C_total (social; transfers net out, no MCGF)
    - NPV_part   = PV_PartBenefits - PV_C_part
    """
    rows = []
    
    # PV of induced capex (only induced installs incl. replacements) and BAU-credited (leakage)
    PV_capex_induced = present_value(capex_induced_series, df_by_year)
    PV_capex_bau = present_value(capex_bau_credited_series, df_by_year)
    
    for f in f_values:
        f = float(f)
        
        # === COST CALCULATIONS ===
        # Induced installs only: participant pays (1-f), program pays f
        PV_C_inc_induced = f * PV_capex_induced  # Incentives on induced installs (incl. replacements)
        PV_C_part = (1.0 - f) * PV_capex_induced  # Participant cost (induced only)
        
        # Leakage: program also pays f on BAU installs that claim credit (BAU replacements included there)
        PV_C_inc_leak = f * PV_capex_bau
        
        # Total incentive outlays
        PV_C_inc_total = PV_C_inc_induced + PV_C_inc_leak
        
        # Program overhead (MCGF in program cost only, not in social)
        PV_C_admin = admin_rate * PV_C_inc_total
        PV_C_mcgf = mcgf_rate * PV_C_inc_total
        
        # Total program cost (used for NPV_prog only)
        PV_C_prog = PV_C_inc_total + PV_C_admin + PV_C_mcgf
        
        # === BENEFIT CALCULATIONS (welfare = system cost + SCC + external health; bills incidence only) ===
        PV_ProgBenefits = 0.0
        if not np.isnan(PV_Sys):
            PV_ProgBenefits += PV_Sys
        if not np.isnan(PV_Clim):
            PV_ProgBenefits += PV_Clim
        if not np.isnan(PV_HealthExt):
            PV_ProgBenefits += PV_HealthExt
        if include_bills_in_welfare and PV_B is not None and not np.isnan(PV_B):
            PV_ProgBenefits += PV_B
        
        # Social benefits same as program benefits; social cost is PV_C_total (no MCGF)
        PV_SocialBenefits = PV_ProgBenefits
        
        # Participant benefits (private adders use surviving induced stock; bills optional)
        PV_Part_add = PV_PrivHealth + PV_PrivSafety + PV_Resale_res + PV_Resale_com
        PV_PartBenefits = PV_Part_add
        if PV_B is not None and not np.isnan(PV_B):
            PV_PartBenefits += PV_B
        
        # === NPV CALCULATIONS ===
        NPV_prog = PV_ProgBenefits - PV_C_prog
        NPV_social = PV_SocialBenefits - PV_C_total  # Social: full induced capex, no MCGF
        NPV_part = PV_PartBenefits - PV_C_part
        
        # === BCR/CE (supplementary) ===
        def safe_div(a, b):
            return a / b if b and abs(b) > 1e-9 else np.nan
        
        BCR_prog = safe_div(PV_ProgBenefits, PV_C_prog)
        BCR_social = safe_div(PV_SocialBenefits, PV_C_total)
        BCR_part = safe_div(PV_PartBenefits, PV_C_part)
        
        row = {
            "f": f,
            # Costs
            "PV_C_total": PV_C_total,
            "PV_C_inc_induced": PV_C_inc_induced,
            "PV_C_inc_leak": PV_C_inc_leak,
            "PV_C_inc_total": PV_C_inc_total,
            "PV_C_admin": PV_C_admin,
            "PV_C_mcgf": PV_C_mcgf,
            "PV_C_prog": PV_C_prog,
            "PV_C_part": PV_C_part,
            # Benefits
            "PV_Sys": PV_Sys if not np.isnan(PV_Sys) else np.nan,
            "PV_Clim": PV_Clim if not np.isnan(PV_Clim) else np.nan,
            "PV_HealthExt": PV_HealthExt if not np.isnan(PV_HealthExt) else np.nan,
            "PV_PrivHealth": PV_PrivHealth,
            "PV_PrivSafety": PV_PrivSafety,
            "PV_Resale_res": PV_Resale_res,
            "PV_Resale_com": PV_Resale_com,
            "PV_Part_add": PV_Part_add,
            "PV_ProgBenefits": PV_ProgBenefits,
            "PV_SocialBenefits": PV_SocialBenefits,
            "PV_PartBenefits": PV_PartBenefits,
            # NPVs (PRIMARY)
            "NPV_prog": NPV_prog,
            "NPV_social": NPV_social,
            "NPV_part": NPV_part,
            # BCR/CE (supplementary)
            "BCR_prog": BCR_prog,
            "BCR_social": BCR_social,
            "BCR_part": BCR_part,
        }
        
        rows.append(row)
    
    return pd.DataFrame(rows)


# ============================================================================
# CLI AND MAIN
# ============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="NPV-based HP benefit-cost postprocessing with cohort lifetime, "
                    "replacements, leakage, and system-cost welfare accounting.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Data sources
    p.add_argument("--db-root", type=str, default=None,
                   help="Folder containing solved-case SQLite DBs")
    p.add_argument("--region", type=str, default="PJMD",
                   help="Region for system cost and emissions queries")
    p.add_argument("--sector", type=str, default="electricity",
                   help="Sector for system cost queries")
    
    # HP costs
    p.add_argument("--res-cost", type=float, default=5000.0,
                   help="Incremental HP capex per residential unit (USD)")
    p.add_argument("--com-cost", type=float, default=14000.0,
                   help="Incremental HP capex per commercial unit (USD)")
    
    # Population
    p.add_argument("--n-res", type=int, default=DEFAULT_N_RES,
                   help="Total residential customer population")
    p.add_argument("--n-com", type=int, default=DEFAULT_N_COM,
                   help="Total commercial customer population")
    
    # Discounting
    p.add_argument("--discount-rate", type=float, default=TEMOA_DISCOUNT_RATE,
                   help="Discount rate for PV calculations")
    p.add_argument("--base-year", type=int, default=TEMOA_BASE_YEAR,
                   help="Base year for discounting")
    
    # Horizon and cohort lifetime (Option B)
    p.add_argument("--adoption-end-year", type=int, default=2040,
                   help="Last year of new HP adoption")
    p.add_argument("--hp-lifetime-years", type=int, default=DEFAULT_HP_LIFETIME_YEARS,
                   help="Heat pump service life (years)")
    p.add_argument("--bca-end-year", type=int, default=None,
                   help="End year for BCA horizon (default: adoption-end-year + hp-lifetime-years)")
    p.add_argument("--include-replacements", type=int, default=1, choices=[0, 1],
                   help="Model cohort replacements (Option B requires 1)")
    
    # Leakage and overhead
    p.add_argument("--bau-credit-share", type=float, default=DEFAULT_BAU_CREDIT_SHARE,
                   help="Fraction of BAU installs receiving credit (leakage)")
    p.add_argument("--admin-rate", type=float, default=DEFAULT_ADMIN_RATE,
                   help="Admin overhead as fraction of incentive outlays")
    p.add_argument("--mcgf-rate", type=float, default=DEFAULT_MCGF_RATE,
                   help="Marginal cost of government funds rate")
    
    # Incentive fractions
    p.add_argument("--f-values", type=float, nargs="+",
                   default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                   help="Incentive fractions to evaluate")
    
    # Benefit parameters
    p.add_argument("--scc", type=float, default=SCC_CO2,
                   help="Social cost of carbon ($/tCO2)")
    p.add_argument("--health-ext-per-tco2", type=float, default=HEALTH_EXT_USD_PER_TCO2,
                   help="External health benefit per tCO2 avoided ($/tCO2)")
    p.add_argument("--health-priv-per-hh-yr", type=float, default=HEALTH_PRIV_RES_USD_PER_HH_YR,
                   help="Private health benefit per HP household per year ($/hh/yr)")
    p.add_argument("--safety-priv-per-hh-yr", type=float, default=SAFETY_PRIV_RES_USD_PER_HH_YR,
                   help="Private safety benefit per HP household per year ($/hh/yr)")
    
    # Tail extension (for paper: document that hold_last is an approximation)
    p.add_argument("--tail-mode", type=str, default="hold_last", choices=["hold_last", "zero"],
                   help="Extend benefits beyond model end year: hold_last (default, standard), or zero")

    # Territory basis and scaling
    p.add_argument(
        "--territory-basis",
        type=str,
        choices=["pjmd", "dom_lse"],
        default="pjmd",
        help=(
            "Territory basis for PJMD model outputs: 'pjmd' uses PJM DOM zone totals "
            "directly; 'dom_lse' scales PJMD totals to the Dominion LSE footprint."
        ),
    )
    p.add_argument(
        "--E-dom-lse-gwh",
        type=float,
        default=E_DOM_LSE_DEFAULT_GWH,
        help="Dominion IRP DOM LSE total sales (GWh, 2025) used for territory scaling.",
    )
    p.add_argument(
        "--E-dom-zone-gwh",
        type=float,
        default=E_DOM_ZONE_DEFAULT_GWH,
        help="PJM DOM zone annual net energy (GWh, 2025) used for territory scaling.",
    )
    p.add_argument(
        "--territory-scale",
        type=float,
        default=None,
        help=(
            "Optional scalar s to apply directly to PJMD-derived totals. "
            "If omitted and --territory-basis=dom_lse, s is computed as "
            "E_dom_lse_gwh / E_dom_zone_gwh. For --territory-basis=pjmd, s is forced to 1.0."
        ),
    )
    
    # Welfare definition
    p.add_argument("--include-bills-in-welfare", type=int, default=0, choices=[0, 1],
                   help="Include bill savings in program/social welfare (0=no, 1=yes)")
    
    # Output
    p.add_argument("--output-csv", type=str, default=None,
                   help="Path to write NPV results CSV")
    p.add_argument("--output-bills-csv", type=str, default=None,
                   help="Path to write bill incidence CSV")
    p.add_argument("--verbose", action="store_true",
                   help="Print detailed intermediate outputs")
    
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    
    # Validate Option B requirements
    if args.include_replacements != 1:
        raise ValueError("Option B (cohort-consistent lifetime) requires --include-replacements=1")
    
    # Set BCA end year
    bca_end_year = args.bca_end_year
    if bca_end_year is None:
        bca_end_year = args.adoption_end_year + args.hp_lifetime_years
    
    if bca_end_year < args.adoption_end_year:
        raise ValueError(f"bca-end-year ({bca_end_year}) must be >= adoption-end-year ({args.adoption_end_year})")
    
    # Validate leakage
    if not 0.0 <= args.bau_credit_share <= 1.0:
        raise ValueError(f"bau-credit-share must be in [0,1], got {args.bau_credit_share}")

    # Territory scaling: compute scalar s
    if args.territory_scale is not None:
        s = float(args.territory_scale)
    else:
        if args.territory_basis == "dom_lse":
            if args.E_dom_lse_gwh <= 0.0 or args.E_dom_zone_gwh <= 0.0:
                raise ValueError(
                    f"E-dom-lse-gwh and E-dom-zone-gwh must both be > 0, got "
                    f"{args.E_dom_lse_gwh} and {args.E_dom_zone_gwh}"
                )
            s = float(args.E_dom_lse_gwh) / float(args.E_dom_zone_gwh)
        else:
            # PJMD basis: no scaling
            s = 1.0

    if s <= 0.0:
        raise ValueError(f"territory-scale (s) must be > 0, got {s}")
    if s > 2.0:
        warnings.warn(
            f"Territory scale s={s:.4f} is outside the expected range (0, 2]; "
            f"please double-check GWh inputs or override --territory-scale explicitly.",
            RuntimeWarning,
        )
    
    print("=" * 80)
    print("HP NPV Postprocessing")
    print("NPV-based welfare analysis with cohort lifetime and leakage")
    print("=" * 80)
    print()
    print("Parameters:")
    print(f"  Discount rate:     {args.discount_rate*100:.1f}%")
    print(f"  Base year:         {args.base_year}")
    print(f"  Adoption end:      {args.adoption_end_year}")
    print(f"  HP lifetime:       {args.hp_lifetime_years} years")
    print(f"  BCA horizon:       {args.base_year} - {bca_end_year}")
    print(f"  BAU credit share:  {args.bau_credit_share*100:.0f}% (leakage)")
    print(f"  Admin rate:        {args.admin_rate*100:.1f}%")
    print(f"  MCGF rate:         {args.mcgf_rate*100:.1f}%")
    print(f"  Tail mode:         {args.tail_mode}")
    print(f"  Bills in welfare:  {'Yes' if args.include_bills_in_welfare else 'No (incidence only)'}")
    print(f"  Territory basis:   {args.territory_basis} (s = {s:.4f})")
    print()
    
    # Load scenarios
    if args.db_root:
        base.SOLVED_CASES_DIR = Path(args.db_root)
    
    print("Loading scenarios...")
    scenario_data = base.load_all_scenarios()
    if not scenario_data:
        raise RuntimeError("No scenarios loaded.")
    
    mapping = infer_required_scenarios(scenario_data.keys())
    
    if args.verbose:
        print("\nScenario mapping:")
        print(f"  LOW_DC_BAU:   {mapping.low_dc_bau}")
        print(f"  LOW_DC_HIGH:  {mapping.low_dc_high}")
        print(f"  HIGH_DC_BAU:  {mapping.high_dc_bau}")
        print(f"  HIGH_DC_HIGH: {mapping.high_dc_high}")
        print()
    
    # Build annual timeline
    years_full = list(range(args.base_year, bca_end_year + 1))
    df_by_year = discount_factors(years_full, args.discount_rate, args.base_year)
    
    # === ADOPTION AND COHORT TRACKING ===
    print("Computing adoption and cohort tracking...")
    adoption_shares = compute_adoption_shares_by_year(years_full, args.adoption_end_year)
    
    bau_installs, high_installs = compute_cohort_installs_with_replacements(
        adoption_shares,
        N_res=args.n_res,
        N_com=args.n_com,
        hp_lifetime=args.hp_lifetime_years,
        include_replacements=bool(args.include_replacements),
    )
    
    induced_installs = compute_induced_installs(bau_installs, high_installs)
    
    if args.verbose:
        print("\nAdoption summary:")
        print(f"  Total BAU installs (res):     {bau_installs['Install_res'].sum():,.0f}")
        print(f"  Total BAU installs (com):     {bau_installs['Install_com'].sum():,.0f}")
        print(f"  Total High installs (res):    {high_installs['Install_res'].sum():,.0f}")
        print(f"  Total High installs (com):    {high_installs['Install_com'].sum():,.0f}")
        print(f"  Total induced installs (res): {induced_installs['Install_induced_res'].sum():,.0f}")
        print(f"  Total induced installs (com): {induced_installs['Install_induced_com'].sum():,.0f}")
        print(f"  Final induced stock (res):    {induced_installs.iloc[-1]['Stock_induced_res']:,.0f}")
        print(f"  Final induced stock (com):    {induced_installs.iloc[-1]['Stock_induced_com']:,.0f}")
        print()
    
    # === COST STREAMS ===
    print("Computing cost streams...")
    capex_induced, capex_bau_credited, capex_total = compute_capex_streams(
        induced_installs, bau_installs,
        res_cost=args.res_cost,
        com_cost=args.com_cost,
        bau_credit_share=args.bau_credit_share,
    )
    
    PV_C_total = present_value(capex_total, df_by_year)
    PV_C_bau_credited = present_value(capex_bau_credited, df_by_year)
    
    if args.verbose:
        print(f"  PV total induced capex: {PV_C_total:,.3f} M$")
        print(f"  PV BAU credited capex:  {PV_C_bau_credited:,.3f} M$")
        print()
    
    # === SYSTEM COSTS ===
    print("Loading system costs...")
    output_costs = load_output_costs_all_scenarios(scenario_data, region=args.region, sector=args.sector)
    
    PV_Sys = np.nan
    if len(output_costs) > 0:
        discounted, undiscounted = discover_cost_outputs(output_costs)
        if args.verbose:
            print(f"  Found {len(discounted)} discounted outputs, {len(undiscounted)} undiscounted outputs")
        
        pv_syscost = compute_pv_system_cost_by_scenario(
            output_costs, region=args.region, sector=args.sector,
            discount_rate=args.discount_rate, base_year=args.base_year,
        )
        
        if len(pv_syscost) > 0:
            _, _, PV_Sys = compute_avoided_system_cost(pv_syscost, mapping, verbose=args.verbose)
    else:
        warnings.warn("Output_Costs not available - PV_Sys will be NaN")
    
    # === EMISSIONS AND CLIMATE/HEALTH BENEFITS ===
    print("Loading emissions...")
    output_emissions = load_output_emissions_all_scenarios(scenario_data, region=args.region)
    
    PV_Clim = np.nan
    PV_HealthExt = np.nan
    total_co2_avoided = 0.0
    
    if len(output_emissions) > 0:
        co2_by_period = compute_co2_by_period_scenario(output_emissions, region=args.region)
        
        if len(co2_by_period) > 0:
            _, _, PV_Clim = compute_pv_climate_benefit(
                co2_by_period, mapping, args.base_year, args.discount_rate,
                bca_end_year, scc=args.scc, tail_mode=args.tail_mode,
            )
            
            _, _, PV_HealthExt = compute_pv_external_health(
                co2_by_period, mapping, args.base_year, args.discount_rate,
                bca_end_year, health_per_tco2=args.health_ext_per_tco2, tail_mode=args.tail_mode,
            )
            
            total_co2_avoided = compute_total_co2_avoided(co2_by_period, mapping)
    else:
        warnings.warn("Output_Emissions not available - climate/health benefits will be NaN")
    
    # === PRIVATE PARTICIPANT ADDERS ===
    print("Computing private participant adders...")
    PV_PrivHealth, PV_PrivSafety, PV_Resale_res, PV_Resale_com = compute_private_adders_with_surviving_stock(
        induced_installs, df_by_year,
        health_per_hh_yr=args.health_priv_per_hh_yr,
        safety_per_hh_yr=args.safety_priv_per_hh_yr,
    )
    
    if args.verbose:
        print(f"  PV private health:    {PV_PrivHealth:,.3f} M$")
        print(f"  PV private safety:    {PV_PrivSafety:,.3f} M$")
        print(f"  PV resale (res):      {PV_Resale_res:,.3f} M$")
        print(f"  PV resale (com):      {PV_Resale_com:,.3f} M$")
        print()
    
    # === BILL IMPACTS (incidence) ===
    print("Computing bill impacts...")
    res_bills, com_bills = compute_annual_bill_tables(scenario_data)
    PV_B_low, PV_B_high, PV_B, PV_B_res, PV_B_com = compute_pv_bill_savings(
        res_bills, com_bills, mapping,
        args.base_year, args.discount_rate, bca_end_year, args.tail_mode,
    )

    # === TERRITORY SCALING OF PJMD-DERIVED BENEFITS (if requested) ===
    PV_Sys_raw = PV_Sys
    PV_Clim_raw = PV_Clim
    PV_HealthExt_raw = PV_HealthExt
    PV_B_low_raw = PV_B_low
    PV_B_high_raw = PV_B_high
    PV_B_raw = PV_B
    PV_B_res_raw = PV_B_res
    PV_B_com_raw = PV_B_com
    total_co2_avoided_raw = total_co2_avoided

    if args.territory_basis == "dom_lse":
        # Scale PJMD-derived totals down to Dominion LSE footprint
        PV_Sys *= s
        PV_Clim *= s
        PV_HealthExt *= s
        PV_B_low *= s
        PV_B_high *= s
        PV_B *= s
        PV_B_res *= s
        PV_B_com *= s
        total_co2_avoided *= s

    if args.verbose:
        print("\nTerritory scaling and PJMD-derived benefits:")
        print(f"  Territory basis:              {args.territory_basis}")
        print(f"  Energy scalar s:              {s:.6f}")
        print(f"  PV_Sys (raw PJMD):            {PV_Sys_raw:,.3f} M$")
        if args.territory_basis == "dom_lse":
            print(f"  PV_Sys (scaled DOM LSE):     {PV_Sys:,.3f} M$")
        print(f"  PV_Clim (raw PJMD):          {PV_Clim_raw:,.3f} M$")
        if args.territory_basis == "dom_lse":
            print(f"  PV_Clim (scaled DOM LSE):   {PV_Clim:,.3f} M$")
        print(f"  PV_HealthExt (raw PJMD):     {PV_HealthExt_raw:,.3f} M$")
        if args.territory_basis == "dom_lse":
            print(f"  PV_HealthExt (scaled DOM LSE): {PV_HealthExt:,.3f} M$")
        print(f"  PV bill savings (avg, raw PJMD): {PV_B_raw:,.3f} M$")
        if args.territory_basis == "dom_lse":
            print(f"  PV bill savings (avg, scaled DOM LSE): {PV_B:,.3f} M$")
        print(f"  Total CO2 avoided (raw PJMD): {total_co2_avoided_raw:,.0f} tons")
        if args.territory_basis == "dom_lse":
            print(f"  Total CO2 avoided (scaled DOM LSE): {total_co2_avoided:,.0f} tons")
        print()
    
    # === COMPUTE NPV TABLE ===
    print("Computing NPV table...")
    results = compute_npv_table(
        f_values=args.f_values,
        PV_C_total=PV_C_total,
        capex_induced_series=capex_induced,
        capex_bau_credited_series=capex_bau_credited,
        df_by_year=df_by_year,
        PV_Sys=PV_Sys,
        PV_Clim=PV_Clim,
        PV_HealthExt=PV_HealthExt,
        PV_PrivHealth=PV_PrivHealth,
        PV_PrivSafety=PV_PrivSafety,
        PV_Resale_res=PV_Resale_res,
        PV_Resale_com=PV_Resale_com,
        PV_B=PV_B,
        include_bills_in_welfare=bool(args.include_bills_in_welfare),
        admin_rate=args.admin_rate,
        mcgf_rate=args.mcgf_rate,
    )
    
    # === PRINT RESULTS ===
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    
    print("\n" + "=" * 80)
    print("NPV RESULTS (Primary Outputs)")
    print("All values in M$ (million USD)")
    print("=" * 80)
    
    # Primary NPV table
    npv_cols = ["f", "NPV_prog", "NPV_social", "NPV_part", "PV_C_prog", "PV_ProgBenefits"]
    print("\nKey NPV Metrics:")
    print(results[npv_cols].to_string(index=False))
    
    # Cost breakdown
    print("\n\nCost Breakdown:")
    cost_cols = ["f", "PV_C_total", "PV_C_inc_induced", "PV_C_inc_leak", "PV_C_inc_total", 
                 "PV_C_admin", "PV_C_mcgf", "PV_C_prog", "PV_C_part"]
    print(results[cost_cols].to_string(index=False))
    
    # Benefit breakdown
    print("\n\nBenefit Components:")
    ben_cols = ["f", "PV_Sys", "PV_Clim", "PV_HealthExt", "PV_PrivHealth", "PV_PrivSafety", 
                "PV_Resale_res", "PV_Resale_com", "PV_Part_add"]
    print(results[ben_cols].to_string(index=False))
    
    # Supplementary BCR
    print("\n\nSupplementary BCR Metrics:")
    bcr_cols = ["f", "BCR_prog", "BCR_social", "BCR_part"]
    print(results[bcr_cols].to_string(index=False))
    
    # Bill incidence (separate from welfare)
    print("\n\nBill Impacts (Incidence, NOT in welfare NPVs):")
    print(f"  PV bill savings (avg):   {PV_B:,.2f} M$")
    print(f"  PV bill savings (res):   {PV_B_res:,.2f} M$")
    print(f"  PV bill savings (com):   {PV_B_com:,.2f} M$")
    print(f"  PV bill savings (lowDC): {PV_B_low:,.2f} M$")
    print(f"  PV bill savings (hiDC):  {PV_B_high:,.2f} M$")
    
    # Summary statistics
    print("\n\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total induced HP installs:     {induced_installs['Install_induced_res'].sum() + induced_installs['Install_induced_com'].sum():,.0f}")
    print(f"Total CO2 avoided:             {total_co2_avoided:,.0f} tons")
    print(f"PV total induced capex:        {PV_C_total:,.2f} M$")
    print(f"PV avoided system cost:        {PV_Sys:,.2f} M$" if not np.isnan(PV_Sys) else "PV avoided system cost:        N/A")
    print(f"PV climate benefit (SCC):      {PV_Clim:,.2f} M$" if not np.isnan(PV_Clim) else "PV climate benefit (SCC):      N/A")
    print(f"PV external health:            {PV_HealthExt:,.2f} M$" if not np.isnan(PV_HealthExt) else "PV external health:            N/A")
    
    # Write CSV outputs
    if args.output_csv:
        results.to_csv(args.output_csv, index=False)
        print(f"\nWrote NPV results to: {args.output_csv}")
    
    if args.output_bills_csv:
        bills_df = pd.DataFrame({
            "PV_B_avg": [PV_B],
            "PV_B_res": [PV_B_res],
            "PV_B_com": [PV_B_com],
            "PV_B_lowDC": [PV_B_low],
            "PV_B_highDC": [PV_B_high],
        })
        bills_df.to_csv(args.output_bills_csv, index=False)
        print(f"Wrote bill incidence to: {args.output_bills_csv}")
    
    print("\nDone!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
