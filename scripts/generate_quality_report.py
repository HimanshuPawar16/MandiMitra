"""
MandiMitra Data Quality Report Generator
========================================
Produces `reports/data_quality_report.csv` summarizing table sizes, coverage,
missing/duplicate/invalid counts, commodity-wise and market-wise distributions,
and price/arrival ranges.
"""

import os
import pandas as pd


def generate_report(data_dir: str = "data", report_path: str = "reports/data_quality_report.csv") -> None:
    raw = os.path.join(data_dir, "raw")
    noisy = os.path.join(data_dir, "noisy")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    files = [
        ("markets.csv", os.path.join(raw, "markets.csv")),
        ("commodities.csv", os.path.join(raw, "commodities.csv")),
        ("market_commodity_coverage.csv", os.path.join(raw, "market_commodity_coverage.csv")),
        ("daily_market_observations.csv", os.path.join(raw, "daily_market_observations.csv")),
        ("origins.csv", os.path.join(raw, "origins.csv")),
        ("market_routes.csv", os.path.join(raw, "market_routes.csv")),
        ("market_operating_calendar.csv", os.path.join(raw, "market_operating_calendar.csv")),
        ("daily_weather_data.csv", os.path.join(raw, "daily_weather_data.csv")),
        ("msp_reference.csv", os.path.join(raw, "msp_reference.csv")),
        ("synthetic_event_ground_truth.csv", os.path.join(raw, "synthetic_event_ground_truth.csv")),
        ("daily_market_observations_noisy.csv", os.path.join(noisy, "daily_market_observations_noisy.csv")),
    ]

    rows = []
    for fname, fpath in files:
        df = pd.read_csv(fpath)
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = int(df.isna().sum().sum())
        missing_pct = round(100.0 * missing_cells / total_cells, 4) if total_cells else 0.0
        dup_rows = int(df.duplicated(subset=["observation_date", "market_id", "commodity_id", "variety"]).sum()) if "observation_date" in df.columns else int(df.duplicated().sum())

        invalid_cnt = 0
        if "modal_price_rs_per_quintal" in df.columns:
            inv_mask = (
                (df["modal_price_rs_per_quintal"] <= 0)
                | (df["min_price_rs_per_quintal"] > df["modal_price_rs_per_quintal"])
                | (df["modal_price_rs_per_quintal"] > df["max_price_rs_per_quintal"])
                | (df["arrivals_quintals"] < 0)
            )
            invalid_cnt = int(inv_mask.fillna(False).sum())

        date_col = next((c for c in ["observation_date", "date", "event_date", "effective_from"] if c in df.columns), None)
        date_cov = f"{df[date_col].min()} to {df[date_col].max()}" if date_col else "N/A"

        rows.append({
            "section": "TABLE_SUMMARY",
            "entity": fname,
            "record_count": len(df),
            "unique_markets": int(df["market_id"].nunique()) if "market_id" in df.columns else (int(df["destination_market_id"].nunique()) if "destination_market_id" in df.columns else 0),
            "unique_commodities": int(df["commodity_id"].nunique()) if "commodity_id" in df.columns else 0,
            "date_coverage": date_cov,
            "missing_cell_pct": missing_pct,
            "duplicate_rows": dup_rows,
            "invalid_value_rows": invalid_cnt,
            "min_modal_price_rs": round(float(df["modal_price_rs_per_quintal"].min()), 2) if "modal_price_rs_per_quintal" in df.columns else None,
            "max_modal_price_rs": round(float(df["modal_price_rs_per_quintal"].max()), 2) if "modal_price_rs_per_quintal" in df.columns else None,
            "min_arrival_qtl": round(float(df["arrivals_quintals"].min()), 2) if "arrivals_quintals" in df.columns else None,
            "max_arrival_qtl": round(float(df["arrivals_quintals"].max()), 2) if "arrivals_quintals" in df.columns else None,
        })

    obs = pd.read_csv(os.path.join(raw, "daily_market_observations.csv"))
    coms = pd.read_csv(os.path.join(raw, "commodities.csv")).set_index("commodity_id")["commodity_name"].to_dict()
    mkts = pd.read_csv(os.path.join(raw, "markets.csv")).set_index("market_id")["market_name"].to_dict()

    for com_id, grp in obs.groupby("commodity_id"):
        rows.append({
            "section": "COMMODITY_SUMMARY",
            "entity": f"{com_id} ({coms.get(com_id, '')})",
            "record_count": len(grp),
            "unique_markets": int(grp["market_id"].nunique()),
            "unique_commodities": 1,
            "date_coverage": f"{grp['observation_date'].min()} to {grp['observation_date'].max()}",
            "missing_cell_pct": 0.0,
            "duplicate_rows": 0,
            "invalid_value_rows": 0,
            "min_modal_price_rs": round(float(grp["modal_price_rs_per_quintal"].min()), 2),
            "max_modal_price_rs": round(float(grp["modal_price_rs_per_quintal"].max()), 2),
            "min_arrival_qtl": round(float(grp["arrivals_quintals"].min()), 2),
            "max_arrival_qtl": round(float(grp["arrivals_quintals"].max()), 2),
        })

    for mkt_id, grp in obs.groupby("market_id"):
        rows.append({
            "section": "MARKET_SUMMARY",
            "entity": f"{mkt_id} ({mkts.get(mkt_id, '')})",
            "record_count": len(grp),
            "unique_markets": 1,
            "unique_commodities": int(grp["commodity_id"].nunique()),
            "date_coverage": f"{grp['observation_date'].min()} to {grp['observation_date'].max()}",
            "missing_cell_pct": 0.0,
            "duplicate_rows": 0,
            "invalid_value_rows": 0,
            "min_modal_price_rs": round(float(grp["modal_price_rs_per_quintal"].min()), 2),
            "max_modal_price_rs": round(float(grp["modal_price_rs_per_quintal"].max()), 2),
            "min_arrival_qtl": round(float(grp["arrivals_quintals"].min()), 2),
            "max_arrival_qtl": round(float(grp["arrivals_quintals"].max()), 2),
        })

    report_df = pd.DataFrame(rows)
    report_df.to_csv(report_path, index=False)
    print(f"Quality report saved to {report_path} ({len(report_df)} summary rows).")
    print("\n--- TABLE SUMMARY ---")
    print(report_df[report_df["section"] == "TABLE_SUMMARY"][
        ["entity", "record_count", "missing_cell_pct", "duplicate_rows", "invalid_value_rows"]
    ].to_string(index=False))


if __name__ == "__main__":
    generate_report()
