# Workflow: Script order, inputs, and outputs

This document describes **each script in the order a user should run them**, what inputs each needs, where those inputs live, and what each script writes. It also summarizes the **chain of files** from raw data to final results.

---

## Overview: the full chain

```
data/base/
  • current_policies_20_week.sqlite
  • current_policies_52_week_retire_lowGas_no_output.sqlite  ← REQUIRED; copy here if missing (see data/base/README.md)
data/tables_52_week/ (4 scenarios: CSVs)
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│  1. tables_to_sqlite_scenario_builder.py                          │
│     → Builds 4 scenario SQLite DBs for TEMOA                      │
└───────────────────────────────────────────────────────────────────┘
        │
        ▼
outputs/ (4 × 52_week_*_with_Constraints_2025.sqlite)
        │
        │  [ You run TEMOA (temoa/ — modified mip-dev branch) to solve these DBs ]
        │
        ▼
outputs/solved_cases/ (solved *.sqlite — you place them here)
        │
        ├──────────────────────────────────────────────────────────►
        │  2a. sqlite_to_electricity_rate_computation_plotting_...   │
        │      → Rates, plots, scenario_ratio_weekly.csv             │
        │      → outputs/plotting/                                   │
        │
        └──────────────────────────────────────────────────────────►
              2b. hp_npv_postprocessing.py
                  → NPV results CSV (e.g. hp_npv_results.csv)
```

---

## 1. `52_weeks_sqlite_tables_builder.py` (run only if you edit 26-season tables)

**When to run:** Only if you change the **26-season** demand tables and need to regenerate the 52-season tables. If you already have `data/tables_52_week/` with the four scenarios, skip this.

**What it does:** Converts every `*__dds.csv`, `*__segfrac.csv`, and `*__annual_demand.csv` from **26 seasons** to **52 seasons** (splits each season into two) and writes the result under `data/tables_52_week/`, preserving the folder structure.

**Inputs:**

| What              | Where |
|-------------------|--------|
| 26-season tables  | `data/tables/` (folders: `Conservative__BAU_LINEAR`, `Conservative__HIGH_LOGNORM`, `Base_Growth__BAU_LINEAR`, `Base_Growth__HIGH_LOGNORM`, each with subdirs `res/`, `com/`, `ind/`, `ev/`, `dc/`, `gas/` and files `*__dds.csv`, `*__segfrac.csv`, `*__annual_demand.csv`) |

**Outputs:**

| What              | Where |
|-------------------|--------|
| 52-season tables  | `data/tables_52_week/` (same structure; each file has 52 seasons instead of 26) |

**Command:**  
`python src/52_weeks_sqlite_tables_builder.py`

---

## 2. `tables_to_sqlite_scenario_builder.py` (first main step — build scenario DBs)

**When to run:** After you have `data/tables_52_week/` with the four scenarios. This is the **first script most users run** to produce TEMOA inputs.

**What it does:** For each of the four scenarios (BAU HP / High HP log-norm 90% × Conservative / Base Growth), it:

1. Copies the base 20-week SQLite to a new file.
2. Pulls 52-week structure and time-slice data from the 52-week template.
3. Fills in demand and demand distribution from the scenario’s CSVs in `data/tables_52_week/`.
4. Wires electricity/gas distribution, subtransmission, DC demands, and trims after 2040.
5. Writes one **52-week scenario SQLite** per scenario (no solution yet — these are TEMOA **input** DBs).

**Inputs:**

| What | Where |
|------|--------|
| Base 20-week TEMOA DB | `data/base/current_policies_20_week.sqlite` |
| 52-week template (structure, time slices) | `data/base/current_policies_52_week_retire_lowGas_no_output.sqlite` — **required**; copy from your main project into `data/base/` if missing (see `data/base/README.md`). |
| 52-season demand CSVs (per scenario) | `data/tables_52_week/<Scenario>/` with `res/`, `com/`, `ind/`, `ev/`, `dc/`, `gas/` and for each sector: `*__annual_demand.csv`, `*__dds.csv`, `*__segfrac.csv` |

Scenarios: `Conservative__BAU_LINEAR`, `Conservative__HIGH_LOGNORM`, `Base_Growth__BAU_LINEAR`, `Base_Growth__HIGH_LOGNORM`.

**Outputs:**

| What | Where |
|------|--------|
| 4 scenario SQLite DBs (TEMOA inputs) | `outputs/52_week_Conservative__BAU_LINEAR_with_Constraints_2025.sqlite`, `outputs/52_week_Conservative__HIGH_LOGNORM_with_Constraints_2025.sqlite`, `outputs/52_week_Base_Growth__BAU_LINEAR_with_Constraints_2025.sqlite`, `outputs/52_week_Base_Growth__HIGH_LOGNORM_with_Constraints_2025.sqlite` |

**Command:**  
`python src/tables_to_sqlite_scenario_builder.py`

---

## 3. TEMOA (solve scenario DBs)

The `temoa/` folder in this repo contains a **modified branch of the TEMOA mip-dev branch** (from [TEMOA GitHub](https://github.com/TemoaProject/temoa)) customized for this project. You run TEMOA on the four SQLite files produced in step 2. TEMOA writes solution tables (e.g. duals, flows, Output_Costs, Output_Emissions) into those same files or you copy the solved DBs into a folder. For the rest of the workflow, **solved** copies of the four scenario DBs must be available in a single directory (by default: `outputs/solved_cases/`). See `temoa/README.md` for setup and run instructions.

---

## 4. `sqlite_to_electricity_rate_computation_plotting_multi_scenario.py` (rates and plots)

**When to run:** After TEMOA has solved the scenario DBs and you have placed the solved DBs in one folder (e.g. `outputs/solved_cases/`).

**What it does:** Loads all `*.sqlite` files from the solved-cases directory, computes electricity and gas rates (from duals and structure), builds demand and bill comparisons, and produces several figures and one CSV.

**Inputs:**

| What | Where |
|------|--------|
| Solved scenario SQLite DBs | `outputs/solved_cases/` by default (config: `SOLVED_CASES_DIR`). Script uses `SOLVED_CASES_DIR.glob("*.sqlite")`. You can override the directory by setting `base.SOLVED_CASES_DIR` before calling (e.g. from BCA script) or by changing `config.py`. |

**Outputs:**

| What | Where |
|------|--------|
| Plots (shadow price & gen mix, bills comparison, demand load shapes, subtransmission flows/prices, etc.) | `outputs/plotting/` |
| `scenario_ratio_weekly.csv` | `outputs/plotting/scenario_ratio_weekly.csv` |

**Command:**  
`python src/sqlite_to_electricity_rate_computation_plotting_multi_scenario.py`  
(If your solved DBs are elsewhere, point the script at that folder via the config or the base module’s `SOLVED_CASES_DIR`.)

---

## 5. `hp_npv_postprocessing.py` (NPV results)

**When to run:** After TEMOA has solved the scenario DBs. Reads the same solved SQLite files to compute NPV metrics (system-cost welfare, program/social/participant, MCGF, leakage, etc.).

**What it does:** Loads scenario data (using the same base module as the electricity script), reads `Output_Costs` and `Output_Emissions`, applies discounting and cohort logic, and writes NPV results to a CSV.

**Inputs:**

| What | Where |
|------|--------|
| Solved scenario SQLite DBs | By default the same as the electricity script (config: `SOLVED_CASES_DIR`). Override with `--db-root <path>`. |
| Other (e.g. costs, discount rate) | Command-line arguments (e.g. `--res-cost`, `--com-cost`, `--discount-rate`, `--output-csv`). |

**Outputs:**

| What | Where |
|------|--------|
| NPV results CSV | Path given by `--output-csv` (e.g. `hp_npv_results.csv` in current directory or a path you choose). |

**Command (example):**  
`python src/hp_npv_postprocessing.py --db-root outputs/solved_cases --output-csv hp_npv_results.csv`  
(Plus other args as needed; run with `--help` for full list.)

---

## Summary table: inputs and outputs by script

| # | Script | Inputs location | Outputs location |
|---|--------|-----------------|------------------|
| 1 | `52_weeks_sqlite_tables_builder.py` | `data/tables/` (26-season CSVs) | `data/tables_52_week/` (52-season CSVs) |
| 2 | `tables_to_sqlite_scenario_builder.py` | `data/base/` (both .sqlite files; 52-week template required — see `data/base/README.md`), `data/tables_52_week/<Scenario>/` | `outputs/*.sqlite` (4 files) |
| 3 | TEMOA | `outputs/*.sqlite` (from step 2) | Same DBs solved; place in `outputs/solved_cases/` |
| 4 | `sqlite_to_electricity_rate_computation_plotting_multi_scenario.py` | `outputs/solved_cases/*.sqlite` | `outputs/plotting/*.png`, `outputs/plotting/scenario_ratio_weekly.csv` |
| 5 | `hp_npv_postprocessing.py` | `outputs/solved_cases/*.sqlite` (or `--db-root`) | CSV path from `--output-csv` |

---

## Recommended run order for a typical user

1. **Put both base SQLites in `data/base/`:**  
   `current_policies_20_week.sqlite` and `current_policies_52_week_retire_lowGas_no_output.sqlite`. Copy the 52-week template from your main project if missing (see `data/base/README.md`).

2. **Ensure demand data is present:**  
   `data/tables_52_week/` (four scenarios with res/com/ind/ev/dc/gas CSVs).

3. **Build scenario DBs:**  
   `python src/tables_to_sqlite_scenario_builder.py`  
   → Produces 4 SQLite files in `outputs/`.

4. **Solve with TEMOA**: Use `temoa/` (modified mip-dev branch for this project) or your own installation. Place solved DBs in `outputs/solved_cases/`. See `temoa/README.md`.

5. **Rates and plots:**  
   `python src/sqlite_to_electricity_rate_computation_plotting_multi_scenario.py`  
   → Writes to `outputs/plotting/`.

6. **NPV:**  
   `python src/hp_npv_postprocessing.py --db-root outputs/solved_cases --output-csv hp_npv_results.csv`  
   (plus any other flags you need).

Run `52_weeks_sqlite_tables_builder.py` only when you have edited `data/tables/` and need to refresh `data/tables_52_week/`.

**Why the 2025 scripts were removed:**  
`create_2025_start_database.py` and `process_2025_to_start_2025.py` were only for a 2025-start variant and for trimming solved cases. The main workflow uses the base 20-week DB and the four 52-week scenario DBs only; those scripts were removed to keep the repo focused.
