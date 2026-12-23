import json
import pandas as pd
from .config import RAW_DIR, PROCESSED_DIR, ARTIFACT_DIR, HORIZON, TEST_FOLD
from .data import clean_sales, load_promotions
from .features import build_features, leakage_probe
from .modeling import (baseline_validation_summary, validation_summary,
                       feature_ablation_cv, final_test_evaluation, regression_metrics)
from .explain import explain_tree_model
from .visualization import plot_sales_overview, plot_test_predictions, plot_shap_summary

def run():
    sales_path = RAW_DIR / "sales.csv"
    promo_path = RAW_DIR / "promotions.csv"
    if not sales_path.exists() or not promo_path.exists():
        raise FileNotFoundError(
            "Place sales.csv and promotions.csv in data/raw/. "
            "See data/README.md for the expected source files."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    sales = clean_sales(sales_path)
    sales.to_csv(PROCESSED_DIR / "sales_clean.csv", index=False)
    promotions = load_promotions(promo_path)
    plot_sales_overview(sales, ARTIFACT_DIR / "figures")

    leakage = leakage_probe(sales, HORIZON)
    if not leakage["passed"]:
        raise AssertionError(f"Leakage probe failed: {leakage}")

    features_df, feature_cols = build_features(sales, promotions, HORIZON)
    features_df.to_csv(PROCESSED_DIR / f"features_h{HORIZON}.csv", index=False)

    # All model/feature decisions happen on validation folds.
    baselines = baseline_validation_summary(features_df)
    baselines.to_csv(ARTIFACT_DIR / "validation_baselines.csv", index=False)
    cv = validation_summary(features_df, feature_cols)
    cv.to_csv(ARTIFACT_DIR / "validation_model_comparison.csv", index=False)
    ablation = feature_ablation_cv(features_df, feature_cols)
    ablation.to_csv(ARTIFACT_DIR / "feature_ablation_validation_only.csv", index=False)

    selected_model = str(cv.iloc[0]["model"])
    # TEST is touched only after the selected model has been fixed.
    test_metrics, predictions, model = final_test_evaluation(
        features_df, feature_cols, selected_model
    )
    predictions.to_csv(ARTIFACT_DIR / "test_predictions.csv", index=False)

    test_start, test_end = TEST_FOLD[2], TEST_FOLD[3]
    test_rows = features_df[features_df["date"].between(test_start, test_end)]
    # The seasonal-naive benchmark is fixed before inspecting the final test results.
    revenue_by_date = features_df.set_index("date")["revenue"]
    seasonal_naive = revenue_by_date.shift(364).reindex(test_rows["date"]).to_numpy()
    seasonal_naive_metrics = regression_metrics(test_rows["revenue"], seasonal_naive)
    test_wape_improvement_pct = 100 * (
        1 - test_metrics["WAPE"] / seasonal_naive_metrics["WAPE"]
    )

    X_test = test_rows[feature_cols]
    shap_result = explain_tree_model(model, X_test, ARTIFACT_DIR)
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    plot_shap_summary(shap_values, X_test, ARTIFACT_DIR / "figures")
    plot_test_predictions(predictions, ARTIFACT_DIR / "figures")

    summary = {
        "horizon_days": HORIZON,
        "n_clean_sales_rows": int(len(sales)),
        "sales_start": str(sales["date"].min().date()),
        "sales_end": str(sales["date"].max().date()),
        "n_feature_rows": int(len(features_df)),
        "n_features": int(len(feature_cols)),
        "leakage_probe": leakage,
        "validation_selected_model": selected_model,
        "validation_best_baseline": str(baselines.iloc[0]["baseline"]),
        "validation_best_baseline_wape": float(baselines.iloc[0]["CV_WAPE"]),
        "test_metrics": test_metrics,
        "test_seasonal_naive_metrics": seasonal_naive_metrics,
        "test_wape_improvement_vs_seasonal_naive_pct": test_wape_improvement_pct,
        "shap": shap_result,
        "important_caveat": (
            "This is a historical backtest on one held-out 2022 window. "
            "It is not evidence of live/production forecasting performance."
        ),
    }
    (ARTIFACT_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"Artifacts written to: {ARTIFACT_DIR}")

if __name__ == "__main__":
    run()
