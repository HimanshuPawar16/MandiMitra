"""
MandiMitra Dataset Validation Suite
===================================
Runs structural, relational, domain, and statistical realism checks across
all clean CSV tables and summarizes injected defects in the noisy dataset.
"""

import os
import sys
import numpy as np
import pandas as pd


def check(name: str, condition: bool, detail: str = "") -> dict:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -> {detail}" if detail else ""))
    return {"check": name, "status": status, "detail": detail}


def run_validation(data_dir: str = "data") -> int:
    raw = os.path.join(data_dir, "raw")
    noisy = os.path.join(data_dir, "noisy")

    markets = pd.read_csv(os.path.join(raw, "markets.csv"))
    commodities = pd.read_csv(os.path.join(raw, "commodities.csv"))
    coverage = pd.read_csv(os.path.join(raw, "market_commodity_coverage.csv"))
    obs = pd.read_csv(os.path.join(raw, "daily_market_observations.csv"))
    origins = pd.read_csv(os.path.join(raw, "origins.csv"))
    routes = pd.read_csv(os.path.join(raw, "market_routes.csv"))
    calendar = pd.read_csv(os.path.join(raw, "market_operating_calendar.csv"))
    weather = pd.read_csv(os.path.join(raw, "daily_weather_data.csv"))
    msp = pd.read_csv(os.path.join(raw, "msp_reference.csv"))
    events = pd.read_csv(os.path.join(raw, "synthetic_event_ground_truth.csv"))
    obs_noisy = pd.read_csv(os.path.join(noisy, "daily_market_observations_noisy.csv"))

    results = []
    print("=== MANDIMITRA DATASET VALIDATION ===")

    # Primary key uniqueness
    pk_tables = [
        ("markets.market_id", markets, "market_id"),
        ("commodities.commodity_id", commodities, "commodity_id"),
        ("coverage.coverage_id", coverage, "coverage_id"),
        ("obs.observation_id", obs, "observation_id"),
        ("origins.origin_id", origins, "origin_id"),
        ("routes.route_id", routes, "route_id"),
        ("calendar.calendar_id", calendar, "calendar_id"),
        ("msp.msp_id", msp, "msp_id"),
        ("events.event_id", events, "event_id"),
    ]
    for label, df, col in pk_tables:
        results.append(check(f"PK unique: {label}", df[col].is_unique and df[col].notna().all(), f"rows={len(df):,}"))

    # Foreign key integrity
    mkt_set = set(markets["market_id"])
    com_set = set(commodities["commodity_id"])
    org_set = set(origins["origin_id"])
    results.append(check("FK obs.market_id -> markets", set(obs["market_id"]).issubset(mkt_set)))
    results.append(check("FK obs.commodity_id -> commodities", set(obs["commodity_id"]).issubset(com_set)))
    results.append(check("FK routes.origin_id -> origins", set(routes["origin_id"]).issubset(org_set)))
    results.append(check("FK routes.destination_market_id -> markets", set(routes["destination_market_id"]).issubset(mkt_set)))
    results.append(check("FK msp.commodity_id -> MSP-applicable commodities",
                         set(msp["commodity_id"]).issubset(set(commodities.loc[commodities["is_msp_applicable"], "commodity_id"]))))

    # Composite uniqueness in clean daily observations
    dup_keys = obs.duplicated(subset=["observation_date", "market_id", "commodity_id", "variety"]).sum()
    results.append(check("No duplicate (date, market, commodity, variety) in clean obs", dup_keys == 0, f"duplicates={dup_keys}"))

    # Missing values in clean observations
    null_cnt = int(obs.isna().sum().sum())
    results.append(check("Zero missing values in clean observations", null_cnt == 0, f"nulls={null_cnt}"))

    # Date format validation
    parsed_dates = pd.to_datetime(obs["observation_date"], format="%Y-%m-%d", errors="coerce")
    results.append(check("Valid ISO-8601 observation_date", parsed_dates.notna().all(),
                         f"range={obs['observation_date'].min()} to {obs['observation_date'].max()}"))

    # Price inequality: min <= modal <= max and all > 0
    price_ok = (
        (obs["min_price_rs_per_quintal"] > 0).all()
        and (obs["min_price_rs_per_quintal"] <= obs["modal_price_rs_per_quintal"]).all()
        and (obs["modal_price_rs_per_quintal"] <= obs["max_price_rs_per_quintal"]).all()
    )
    results.append(check("Price consistency (0 < min <= modal <= max)", bool(price_ok)))

    # Arrival & unit conversion consistency
    expected_qtl = np.where(obs["arrivals_unit"] == "Metric Tonne", obs["arrivals_quantity"] * 10.0, obs["arrivals_quantity"])
    unit_ok = np.allclose(obs["arrivals_quintals"].values, np.round(expected_qtl, 2), atol=0.05)
    results.append(check("Arrival unit conversion consistency (MT*10 == Quintals)", bool(unit_ok)))
    results.append(check("Non-negative arrivals & traded quantities",
                         bool((obs["arrivals_quintals"] >= 0).all() and (obs["traded_quantity"] >= 0).all())))

    # Traded quantity vs arrivals bound (<= 1.15x arrivals allowing minor yard carryover)
    traded_ok = (obs["traded_quantity"] <= obs["arrivals_quintals"] * 1.15 + 0.1).all()
    results.append(check("Traded quantity consistent with arrivals (<= 1.15x)", bool(traded_ok)))

    # Market-commodity coverage adherence
    cov_keys = set(zip(coverage["market_id"], coverage["commodity_id"], coverage["variety"]))
    obs_keys = set(zip(obs["market_id"], obs["commodity_id"], obs["variety"]))
    results.append(check("All observations exist in market_commodity_coverage", obs_keys.issubset(cov_keys),
                         f"active_series={len(obs_keys)}"))

    # Operating calendar adherence (no clean observations on closed days)
    op_days = set(zip(calendar.loc[calendar["is_operational"], "market_id"], calendar.loc[calendar["is_operational"], "date"]))
    obs_days = set(zip(obs["market_id"], obs["observation_date"]))
    results.append(check("All observations fall on operational calendar days", obs_days.issubset(op_days)))

    # Geographical coordinates within Maharashtra bounding box
    geo_ok = (
        markets["latitude"].between(15.6, 22.1).all()
        and markets["longitude"].between(72.6, 80.9).all()
        and origins["latitude"].between(15.6, 22.1).all()
        and origins["longitude"].between(72.6, 80.9).all()
    )
    results.append(check("Coordinates within Maharashtra bounds", bool(geo_ok)))

    # Realism check 1: Spatial correlation (Onion: Lasalgaon vs Pimpalgaon > Lasalgaon vs Nagpur)
    onion = obs[(obs["commodity_id"] == "COM_01") & (obs["variety"] == "Summer (Unhal)")]
    piv = onion.pivot(index="observation_date", columns="market_id", values="modal_price_rs_per_quintal")
    corr_near = piv["MKT_MH_01"].corr(piv["MKT_MH_02"])
    corr_far = piv["MKT_MH_01"].corr(piv["MKT_MH_15"])
    results.append(check("Spatial correlation realism (Lasalgaon-Pimpalgaon > Lasalgaon-Nagpur)",
                         bool(corr_near > corr_far),
                         f"near_r={corr_near:.3f}, far_r={corr_far:.3f}"))

    # Realism check 2: Synthetic flag integrity
    results.append(check("All synthetic observations explicitly tagged is_synthetic=True",
                         bool(obs["is_synthetic"].all() and weather["is_synthetic"].all())))

    # Noisy dataset sanity check (verifies controlled defects exist without corrupting majority)
    noisy_defects = int((obs_noisy["data_quality_flag"] != "VALID").sum())
    defect_pct = 100.0 * noisy_defects / len(obs_noisy)
    results.append(check("Noisy dataset defect rate realistic (1%–10%)", 1.0 <= defect_pct <= 10.0,
                         f"defective_rows={noisy_defects:,} ({defect_pct:.2f}%)"))

    failed = [r for r in results if r["status"] == "FAIL"]
    print(f"\nValidation Summary: {len(results) - len(failed)}/{len(results)} checks passed.")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(run_validation("data"))
