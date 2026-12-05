from typing import Dict, Any
import numpy as np
import pandas as pd

from config import settings
from src.data_loader import load_observations, load_ground_truth_events
from src.utils.formatting import format_inr, format_pct


def detect_anomalies(obs_df: pd.DataFrame, z_threshold: float = None) -> pd.DataFrame:
    """
    Detect unusual price spikes/crashes, arrival surges/drops, and abnormal price spreads
    using strictly lagged 30-observation rolling Z-scores and IQR bounds.
    """
    z_thresh = z_threshold if z_threshold is not None else settings.ANOMALY_Z_THRESHOLD

    df = obs_df.sort_values(["market_id", "commodity_id", "variety", "observation_date"]).copy()
    df["price_spread"] = df["max_price_rs_per_quintal"] - df["min_price_rs_per_quintal"]
    df["log_arrivals"] = np.log1p(df["arrivals_quintals"].clip(lower=0))

    grp = df.groupby(["market_id", "commodity_id", "variety"])

    # Lagged 30-observation rolling stats (strictly past-only)
    df["p_mean"] = grp["modal_price_rs_per_quintal"].transform(lambda s: s.shift(1).rolling(30, min_periods=15).mean())
    df["p_std"] = grp["modal_price_rs_per_quintal"].transform(lambda s: s.shift(1).rolling(30, min_periods=15).std())
    df["p_q1"] = grp["modal_price_rs_per_quintal"].transform(lambda s: s.shift(1).rolling(30, min_periods=15).quantile(0.25))
    df["p_q3"] = grp["modal_price_rs_per_quintal"].transform(lambda s: s.shift(1).rolling(30, min_periods=15).quantile(0.75))

    df["a_mean"] = grp["arrivals_quintals"].transform(lambda s: s.shift(1).rolling(30, min_periods=15).mean())
    df["la_mean"] = grp["log_arrivals"].transform(lambda s: s.shift(1).rolling(30, min_periods=15).mean())
    df["la_std"] = grp["log_arrivals"].transform(lambda s: s.shift(1).rolling(30, min_periods=15).std())

    df["sp_mean"] = grp["price_spread"].transform(lambda s: s.shift(1).rolling(30, min_periods=15).mean())
    df["sp_std"] = grp["price_spread"].transform(lambda s: s.shift(1).rolling(30, min_periods=15).std())

    df["p_z"] = (df["modal_price_rs_per_quintal"] - df["p_mean"]) / df["p_std"].replace(0, np.nan)
    df["p_iqr"] = df["p_q3"] - df["p_q1"]
    df["a_z"] = (df["log_arrivals"] - df["la_mean"]) / df["la_std"].replace(0, np.nan)
    df["sp_z"] = (df["price_spread"] - df["sp_mean"]) / df["sp_std"].replace(0, np.nan)

    alerts = []

    def _severity(z_abs: float) -> str:
        if z_abs >= 5.0:
            return "Extreme"
        if z_abs >= 3.8:
            return "High"
        return "Medium"

    # 1. Price Spikes (Z-score AND IQR confirmation + >= 22% jump)
    spike_mask = (
        (df["p_z"] >= z_thresh)
        & (df["modal_price_rs_per_quintal"] > df["p_q3"] + 1.5 * df["p_iqr"])
        & (df["modal_price_rs_per_quintal"] >= df["p_mean"] * 1.22)
    )
    for r in df[spike_mask].itertuples():
        pct = (r.modal_price_rs_per_quintal - r.p_mean) / r.p_mean * 100.0
        alerts.append({
            "observation_date": r.observation_date,
            "market_id": r.market_id,
            "market_name": r.market_name,
            "commodity_id": r.commodity_id,
            "commodity_name": r.commodity_name,
            "variety": r.variety,
            "alert_type": "PRICE_SPIKE",
            "severity": _severity(abs(r.p_z)),
            "observed_value": round(r.modal_price_rs_per_quintal, 2),
            "historical_reference": round(r.p_mean, 2),
            "pct_diff": round(pct, 1),
            "z_score": round(r.p_z, 2),
            "unit": "₹/quintal",
            "explanation": (
                f"Modal price ({format_inr(r.modal_price_rs_per_quintal)}/q) is {format_pct(pct)} above "
                f"its 30-day average ({format_inr(r.p_mean)}/q). Verify whether nearby mandis show a similar rally."
            ),
        })

    # 2. Price Crashes (Z-score AND IQR confirmation + >= 20% drop)
    crash_mask = (
        (df["p_z"] <= -z_thresh)
        & (df["modal_price_rs_per_quintal"] < df["p_q1"] - 1.5 * df["p_iqr"])
        & (df["modal_price_rs_per_quintal"] <= df["p_mean"] * 0.80)
    )
    for r in df[crash_mask].itertuples():
        pct = (r.modal_price_rs_per_quintal - r.p_mean) / r.p_mean * 100.0
        alerts.append({
            "observation_date": r.observation_date,
            "market_id": r.market_id,
            "market_name": r.market_name,
            "commodity_id": r.commodity_id,
            "commodity_name": r.commodity_name,
            "variety": r.variety,
            "alert_type": "PRICE_CRASH",
            "severity": _severity(abs(r.p_z)),
            "observed_value": round(r.modal_price_rs_per_quintal, 2),
            "historical_reference": round(r.p_mean, 2),
            "pct_diff": round(pct, 1),
            "z_score": round(r.p_z, 2),
            "unit": "₹/quintal",
            "explanation": (
                f"Modal price ({format_inr(r.modal_price_rs_per_quintal)}/q) fell {format_pct(pct)} below "
                f"its 30-day average ({format_inr(r.p_mean)}/q). Check for supply gluts or distress selling."
            ),
        })

    # 3. Arrival Surges (log Z-score >= 3.2 and >= 2.2x 30-day average)
    surge_mask = (df["a_z"] >= max(3.2, z_thresh)) & (df["arrivals_quintals"] >= df["a_mean"] * 2.2)
    for r in df[surge_mask].itertuples():
        pct = (r.arrivals_quintals - r.a_mean) / r.a_mean * 100.0
        alerts.append({
            "observation_date": r.observation_date,
            "market_id": r.market_id,
            "market_name": r.market_name,
            "commodity_id": r.commodity_id,
            "commodity_name": r.commodity_name,
            "variety": r.variety,
            "alert_type": "ARRIVAL_SURGE",
            "severity": _severity(abs(r.a_z)),
            "observed_value": round(r.arrivals_quintals, 2),
            "historical_reference": round(r.a_mean, 2),
            "pct_diff": round(pct, 1),
            "z_score": round(r.a_z, 2),
            "unit": "quintals",
            "explanation": (
                f"Arrivals ({r.arrivals_quintals:,.0f} qtl) surged {format_pct(pct)} above the 30-day average "
                f"({r.a_mean:,.0f} qtl), creating heavy yard congestion and potential downward price pressure."
            ),
        })

    # 4. Arrival Drops (log Z-score <= -3.2 and <= 0.35x 30-day average)
    drop_mask = (df["a_z"] <= -max(3.2, z_thresh)) & (df["arrivals_quintals"] <= df["a_mean"] * 0.35)
    for r in df[drop_mask].itertuples():
        pct = (r.arrivals_quintals - r.a_mean) / r.a_mean * 100.0
        alerts.append({
            "observation_date": r.observation_date,
            "market_id": r.market_id,
            "market_name": r.market_name,
            "commodity_id": r.commodity_id,
            "commodity_name": r.commodity_name,
            "variety": r.variety,
            "alert_type": "ARRIVAL_DROP",
            "severity": _severity(abs(r.a_z)),
            "observed_value": round(r.arrivals_quintals, 2),
            "historical_reference": round(r.a_mean, 2),
            "pct_diff": round(pct, 1),
            "z_score": round(r.a_z, 2),
            "unit": "quintals",
            "explanation": (
                f"Arrivals ({r.arrivals_quintals:,.0f} qtl) dropped {format_pct(pct)} below the 30-day average "
                f"({r.a_mean:,.0f} qtl), indicating possible rain, transport, or harvest disruption."
            ),
        })

    # 5. Abnormal Price Spreads (Z-score >= 4.0 and >= 2.2x typical spread)
    spread_mask = (df["sp_z"] >= 4.0) & (df["price_spread"] >= df["sp_mean"] * 2.2)
    for r in df[spread_mask].itertuples():
        pct = (r.price_spread - r.sp_mean) / r.sp_mean * 100.0
        alerts.append({
            "observation_date": r.observation_date,
            "market_id": r.market_id,
            "market_name": r.market_name,
            "commodity_id": r.commodity_id,
            "commodity_name": r.commodity_name,
            "variety": r.variety,
            "alert_type": "ABNORMAL_SPREAD",
            "severity": _severity(abs(r.sp_z)),
            "observed_value": round(r.price_spread, 2),
            "historical_reference": round(r.sp_mean, 2),
            "pct_diff": round(pct, 1),
            "z_score": round(r.sp_z, 2),
            "unit": "₹/quintal spread",
            "explanation": (
                f"Min–max auction spread ({format_inr(r.price_spread)}/q) is {format_pct(pct)} wider than normal "
                f"({format_inr(r.sp_mean)}/q), signaling wide quality variation or unusual lot bidding."
            ),
        })

    if not alerts:
        return pd.DataFrame()

    return (
        pd.DataFrame(alerts)
        .sort_values(["observation_date", "z_score"], ascending=[False, False])
        .reset_index(drop=True)
    )


def evaluate_against_ground_truth(alerts_df: pd.DataFrame, gt_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Evaluate statistical detector recall on planted synthetic events
    (offline verification only—ground truth is never used as a model feature).
    """
    key_cols = ["date_str", "market_id", "commodity_id", "variety", "event_type"]

    gt = gt_df.copy()
    gt["date_str"] = pd.to_datetime(gt["event_date"]).dt.strftime("%Y-%m-%d")
    gt_keys = set(zip(gt["date_str"], gt["market_id"], gt["commodity_id"], gt["variety"], gt["event_type"]))

    al = alerts_df.copy()
    al["date_str"] = pd.to_datetime(al["observation_date"]).dt.strftime("%Y-%m-%d")
    al_keys = set(zip(al["date_str"], al["market_id"], al["commodity_id"], al["variety"], al["alert_type"]))

    matched = gt_keys.intersection(al_keys)
    recall = len(matched) / len(gt_keys) * 100.0 if gt_keys else 0.0

    by_type = {}
    for etype, grp in gt.groupby("event_type"):
        sub_gt = set(zip(grp["date_str"], grp["market_id"], grp["commodity_id"], grp["variety"], grp["event_type"]))
        hits = len(sub_gt.intersection(al_keys))
        by_type[etype] = {
            "planted": len(sub_gt),
            "detected": hits,
            "recall_pct": round(hits / len(sub_gt) * 100.0, 1) if sub_gt else 0.0,
        }

    return {
        "total_planted_events": len(gt_keys),
        "planted_events_detected": len(matched),
        "planted_event_recall_pct": round(recall, 1),
        "total_alerts_flagged_5yr": len(al),
        "by_event_type": by_type,
    }


if __name__ == "__main__":
    obs = load_observations(enriched=True)
    gt = load_ground_truth_events()
    alerts = detect_anomalies(obs)
    report = evaluate_against_ground_truth(alerts, gt)

    print("=== STATISTICAL ANOMALY DETECTION BENCHMARK ===")
    print(f"Total alerts flagged (5 years, 276k rows): {report['total_alerts_flagged_5yr']:,}")
    print(f"Planted ground-truth events detected:      {report['planted_events_detected']}/{report['total_planted_events']} ({report['planted_event_recall_pct']}%)")
    print("\nBreakdown by Event Type:")
    for etype, stats in report["by_event_type"].items():
        print(f"  {etype:16s} -> {stats['detected']:2d}/{stats['planted']:2d} ({stats['recall_pct']}%)")
    print("\nLatest 5 Detected Alerts:")
    print(alerts[["observation_date", "market_name", "commodity_name", "alert_type", "severity", "pct_diff"]].head(5).to_string(index=False))