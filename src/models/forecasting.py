import json
from typing import Dict, Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from functools import lru_cache

from config import settings
from src.data_loader import load_observations
from src.feature_engineering import (
    FEATURE_COLUMNS,
    aggregate_daily_market_commodity,
    build_forecasting_features,
)
from src.utils.formatting import format_inr, format_pct

MODEL_ARTIFACT_PATH = settings.MODELS_DIR / "rf_price_forecaster.joblib"
METRICS_ARTIFACT_PATH = settings.MODELS_DIR / "forecast_metrics.json"


def train_and_evaluate_forecaster(obs_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Chronologically train Random Forest Regressor (2021-2024) and evaluate against
    a 7-day Moving Average baseline on 2025 test observations.
    """
    daily_df = aggregate_daily_market_commodity(obs_df)

    market_ids = sorted(daily_df["market_id"].unique())
    commodity_ids = sorted(daily_df["commodity_id"].unique())
    market_map = {m: i for i, m in enumerate(market_ids)}
    commodity_map = {c: i for i, c in enumerate(commodity_ids)}

    feat_df = build_forecasting_features(daily_df, market_map, commodity_map)
    model_df = feat_df.dropna(subset=FEATURE_COLUMNS + ["target_next_price"]).copy()

    train_df = model_df[model_df["observation_date"] <= settings.FORECAST_TRAIN_END]
    test_df = model_df[model_df["observation_date"] >= settings.FORECAST_TEST_START]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["target_next_price"]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["target_next_price"]

    # 1. Baseline: 7-day Moving Average
    ma_preds = test_df["rolling_avg_7d"].values
    ma_mae = float(mean_absolute_error(y_test, ma_preds))
    ma_rmse = float(np.sqrt(mean_squared_error(y_test, ma_preds)))
    ma_r2 = float(r2_score(y_test, ma_preds))

    # 2. Main Model: Random Forest Regressor
    rf = RandomForestRegressor(
        n_estimators=60,
        max_depth=12,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    rf_mae = float(mean_absolute_error(y_test, rf_preds))
    rf_rmse = float(np.sqrt(mean_squared_error(y_test, rf_preds)))
    rf_r2 = float(r2_score(y_test, rf_preds))

    # Commodity-level MAE for realistic per-crop error bands
    test_eval = test_df[["commodity_name", "target_next_price"]].copy()
    test_eval["rf_pred"] = rf_preds
    per_commodity_mae = {
        com: round(float(mean_absolute_error(g["target_next_price"], g["rf_pred"])), 2)
        for com, g in test_eval.groupby("commodity_name")
    }

    # Feature importance summary (for explainability, not causation)
    importances = sorted(
        [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(FEATURE_COLUMNS, rf.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    metrics = {
        "train_period": f"{train_df['observation_date'].min().date()} to {train_df['observation_date'].max().date()}",
        "test_period": f"{test_df['observation_date'].min().date()} to {test_df['observation_date'].max().date()}",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "random_forest": {
            "mae": round(rf_mae, 2),
            "rmse": round(rf_rmse, 2),
            "r2": round(rf_r2, 4),
        },
        "moving_average_baseline": {
            "mae": round(ma_mae, 2),
            "rmse": round(ma_rmse, 2),
            "r2": round(ma_r2, 4),
        },
        "mae_improvement_rs": round(ma_mae - rf_mae, 2),
        "per_commodity_mae": per_commodity_mae,
        "top_features": importances[:8],
    }

    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": rf,
            "market_map": market_map,
            "commodity_map": commodity_map,
            "feature_columns": FEATURE_COLUMNS,
            "metrics": metrics,
        },
        MODEL_ARTIFACT_PATH,
        compress=3,
    )
    with open(METRICS_ARTIFACT_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics

@lru_cache(maxsize=1)
def load_forecaster_artifact() -> Dict[str, Any]:
    if not MODEL_ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found at {MODEL_ARTIFACT_PATH}. Run `python -m src.models.forecasting` first."
        )
    return joblib.load(MODEL_ARTIFACT_PATH)


def forecast_next_7_days(
    obs_df: pd.DataFrame,
    commodity_name: str,
    market_name: str,
    horizon_days: int = 7,
) -> Dict[str, Any]:
    """
    Generate an iterative 7-day modal price forecast for a selected (commodity, market)
    using the saved Random Forest model, plus a Moving Average baseline and explanation.
    """
    artifact = load_forecaster_artifact()
    rf = artifact["model"]
    market_map = artifact["market_map"]
    commodity_map = artifact["commodity_map"]
    metrics = artifact["metrics"]

    daily_df = aggregate_daily_market_commodity(obs_df)
    sub = daily_df[
        (daily_df["commodity_name"] == commodity_name) & (daily_df["market_name"] == market_name)
    ].sort_values("observation_date").copy()

    if len(sub) < 35:
        return {}

    mkt_id = sub["market_id"].iloc[-1]
    com_id = sub["commodity_id"].iloc[-1]
    mkt_code = market_map[mkt_id]
    com_code = commodity_map[com_id]

    price_hist = sub["modal_price"].tolist()
    arr_hist = sub["arrivals_quintals"].tolist()
    last_date = sub["observation_date"].iloc[-1]
    current_price = float(price_hist[-1])
    com_mae = metrics["per_commodity_mae"].get(commodity_name, metrics["random_forest"]["mae"])

    # Build next 7 non-Sunday trading dates
    future_dates = []
    cur_dt = last_date
    while len(future_dates) < horizon_days:
        cur_dt += pd.Timedelta(days=1)
        if cur_dt.weekday() != 6:  # Skip Sunday weekly off
            future_dates.append(cur_dt)

    forecast_rows = []
    avg_recent_arr = float(np.mean(arr_hist[-7:]))

    for step, fdate in enumerate(future_dates, start=1):
        lag_1 = price_hist[-1]
        lag_3 = price_hist[-3]
        lag_7 = price_hist[-7]
        ma_7 = float(np.mean(price_hist[-7:]))
        ma_30 = float(np.mean(price_hist[-30:]))
        std_7 = float(np.std(price_hist[-7:], ddof=1))
        std_30 = float(np.std(price_hist[-30:], ddof=1))

        chg_1 = (price_hist[-1] - price_hist[-2]) / price_hist[-2] if price_hist[-2] > 0 else 0.0
        chg_7 = (price_hist[-1] - price_hist[-8]) / price_hist[-8] if len(price_hist) >= 8 and price_hist[-8] > 0 else 0.0
        chg_30 = (price_hist[-1] - price_hist[-31]) / price_hist[-31] if len(price_hist) >= 31 and price_hist[-31] > 0 else 0.0

        arr_7 = float(np.mean(arr_hist[-7:]))
        arr_30 = float(np.mean(arr_hist[-30:]))
        arr_ratio = float(np.clip(avg_recent_arr / arr_30, 0.2, 4.0)) if arr_30 > 0 else 1.0

        m = fdate.month
        wd = fdate.weekday()
        row_x = pd.DataFrame([[
            mkt_code, com_code, lag_1, lag_3, lag_7, ma_7, ma_30, std_7, std_30,
            chg_1, chg_7, chg_30, avg_recent_arr, arr_7, arr_30, arr_ratio,
            m, wd, np.sin(2 * np.pi * m / 12.0), np.cos(2 * np.pi * m / 12.0),
        ]], columns=FEATURE_COLUMNS)

        pred_price = float(rf.predict(row_x)[0])
        # Estimated range widens mildly with forecast horizon (clearly labeled as non-guaranteed)
        band = com_mae * (1.0 + 0.12 * (step - 1))

        forecast_rows.append({
            "forecast_date": fdate,
            "day_step": step,
            "predicted_price": round(pred_price, 2),
            "estimated_low": round(max(100.0, pred_price - band), 2),
            "estimated_high": round(pred_price + band, 2),
            "ma_baseline": round(ma_7, 2),
        })

        # Roll history forward for next step
        price_hist.append(pred_price)
        arr_hist.append(avg_recent_arr)

    forecast_df = pd.DataFrame(forecast_rows)
    final_pred = float(forecast_df.iloc[-1]["predicted_price"])
    expected_chg_pct = ((final_pred - current_price) / current_price * 100.0) if current_price > 0 else 0.0

    if expected_chg_pct >= 2.5:
        trend_label = "Increasing"
    elif expected_chg_pct >= 0.8:
        trend_label = "Slightly Increasing"
    elif expected_chg_pct <= -2.5:
        trend_label = "Decreasing"
    elif expected_chg_pct <= -0.8:
        trend_label = "Slightly Decreasing"
    else:
        trend_label = "Stable"

    explanation = (
        f"The Random Forest model projects {commodity_name} in {market_name} to move from "
        f"{format_inr(current_price)}/q to {format_inr(final_pred)}/q over the next {horizon_days} trading days "
        f"({format_pct(expected_chg_pct)}, {trend_label}). Historical validation MAE for {commodity_name} is "
        f"{format_inr(com_mae)}/q. Always weigh recent arrivals and storage shelf life before delaying a sale."
    )

    return {
        "commodity_name": commodity_name,
        "market_name": market_name,
        "last_actual_date": last_date.strftime("%Y-%m-%d"),
        "current_price": round(current_price, 2),
        "predicted_day7_price": round(final_pred, 2),
        "expected_change_pct": round(expected_chg_pct, 2),
        "trend_label": trend_label,
        "commodity_mae": com_mae,
        "metrics": metrics,
        "history_df": sub.tail(90).reset_index(drop=True),
        "forecast_df": forecast_df,
        "explanation": explanation,
    }


if __name__ == "__main__":
    print("Loading enriched observations and training Random Forest price forecaster...")
    obs = load_observations(enriched=True)
    m = train_and_evaluate_forecaster(obs)

    print("\n=== CHRONOLOGICAL FORECAST EVALUATION (2025 TEST SET) ===")
    print(f"Train: {m['train_period']} ({m['train_rows']:,} rows)")
    print(f"Test:  {m['test_period']} ({m['test_rows']:,} rows)")
    print(f"Random Forest       -> MAE: ₹{m['random_forest']['mae']}/q | RMSE: ₹{m['random_forest']['rmse']}/q | R²: {m['random_forest']['r2']}")
    print(f"7-Day MA Baseline   -> MAE: ₹{m['moving_average_baseline']['mae']}/q | RMSE: ₹{m['moving_average_baseline']['rmse']}/q | R²: {m['moving_average_baseline']['r2']}")
    print(f"MAE Improvement     -> ₹{m['mae_improvement_rs']}/q better than baseline")
    print(f"Saved model to      -> {MODEL_ARTIFACT_PATH}")

    print("\n=== SAMPLE 7-DAY FORECAST (Onion - Lasalgaon APMC) ===")
    fc = forecast_next_7_days(obs, "Onion", "Lasalgaon APMC")
    print(fc["explanation"])
    print(fc["forecast_df"].to_string(index=False))