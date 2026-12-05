from src.data_loader import load_observations, load_routes, load_msp_reference
from src.validation import validate_market_data
from src.preprocessing import clean_market_data
from src.recommendations.mandi_finder import recommend_mandis
from src.models.forecasting import forecast_next_7_days
from src.chatbot.assistant import answer_question


def test_clean_pipeline_removes_all_noisy_defects():
    noisy = load_observations(enriched=False, use_noisy=True).head(5000)
    cleaned = clean_market_data(noisy)
    report = validate_market_data(cleaned)
    assert report["is_valid"] is True
    assert report["total_issues"] == 0


def test_smart_mandi_finder_returns_ranked_results():
    obs = load_observations(enriched=True)
    routes = load_routes()
    res = recommend_mandis(obs, routes, "Niphad Collection Center", "Onion", 50.0)
    assert not res["ranked_table"].empty
    assert res["summary"]["total_net_realization"] > 0


def test_forecasting_returns_7_future_days():
    obs = load_observations(enriched=True)
    fc = forecast_next_7_days(obs, "Onion", "Lasalgaon APMC", horizon_days=7)
    assert len(fc["forecast_df"]) == 7
    assert fc["predicted_day7_price"] > 0


def test_assistant_answers_msp_and_prices():
    obs = load_observations(enriched=True)
    routes = load_routes()
    msp = load_msp_reference()
    ans = answer_question("What is the MSP for wheat?", obs, routes, msp, obs.iloc[0:0])
    assert "2,425" in ans["answer"]