import pandas as pd
from src.retail_forecasting.data import clean_sales
from src.retail_forecasting.features import build_features, leakage_probe


def test_clean_sales_handles_mixed_dates_and_identical_duplicates(tmp_path):
    source = tmp_path / "sales.csv"
    source.write_text(
        "Date,Revenue,COGS\n"
        "2020-01-01,1,0.5\n"
        "02/01/2020,2,1\n"
        "2020-01-02 00:00:00,2,1\n"
        "2020-01-03,3,2\n",
        encoding="utf-8",
    )
    cleaned = clean_sales(source)
    assert len(cleaned) == 3
    assert cleaned.date.is_monotonic_increasing
    assert not cleaned.date.duplicated().any()


def test_feature_builder_excludes_same_day_cogs_and_passes_leakage_probe():
    dates = pd.date_range("2018-01-01", periods=900, freq="D")
    sales = pd.DataFrame({
        "date": dates,
        "revenue": 1_000_000 + (pd.Series(range(len(dates))) * 100).to_numpy(),
        "cogs": 700_000 + (pd.Series(range(len(dates))) * 70).to_numpy(),
    })
    promotions = pd.DataFrame(columns=[
        "start_date", "end_date", "discount_value", "applicable_category"
    ])
    features, columns = build_features(sales, promotions)
    assert "cogs" not in columns
    assert features[columns].notna().all().all()
    assert leakage_probe(sales)["passed"]
