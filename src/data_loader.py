import pandas as pd
from config import settings


def load_markets() -> pd.DataFrame:
    return pd.read_csv(settings.MARKETS_FILE)


def load_commodities() -> pd.DataFrame:
    return pd.read_csv(settings.COMMODITIES_FILE)


def load_origins() -> pd.DataFrame:
    return pd.read_csv(settings.ORIGINS_FILE)


def load_coverage() -> pd.DataFrame:
    return pd.read_csv(settings.COVERAGE_FILE)


def load_calendar() -> pd.DataFrame:
    return pd.read_csv(settings.CALENDAR_FILE, parse_dates=["date"])


def load_msp_reference() -> pd.DataFrame:
    return pd.read_csv(settings.MSP_FILE, parse_dates=["effective_from", "effective_to"])


def load_ground_truth_events() -> pd.DataFrame:
    return pd.read_csv(settings.EVENTS_GROUND_TRUTH_FILE, parse_dates=["event_date"])


def load_routes() -> pd.DataFrame:
    routes = pd.read_csv(settings.ROUTES_FILE)
    origins = load_origins()[["origin_id", "origin_name", "district"]].rename(
        columns={"district": "origin_district"}
    )
    markets = load_markets()[["market_id", "market_name", "district", "market_type"]].rename(
        columns={"district": "destination_district"}
    )
    return (
        routes.merge(origins, on="origin_id", how="left")
        .merge(markets, left_on="destination_market_id", right_on="market_id", how="left")
    )


def load_observations(enriched: bool = True, use_noisy: bool = False) -> pd.DataFrame:
    path = settings.NOISY_OBSERVATIONS_FILE if use_noisy else settings.OBSERVATIONS_FILE
    df = pd.read_csv(path, parse_dates=["observation_date"])
    if not enriched:
        return df

    markets = load_markets()[["market_id", "market_name", "district", "region_cluster", "market_type"]]
    commodities = load_commodities()[["commodity_id", "commodity_name", "category", "perishability", "is_msp_applicable"]]
    df = df.merge(markets, on="market_id", how="left").merge(commodities, on="commodity_id", how="left")
    return df.sort_values(["observation_date", "market_id", "commodity_id", "variety"]).reset_index(drop=True)