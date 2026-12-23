import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from .config import SEED, FOLDS, TEST_FOLD

def get_models(seed: int = SEED) -> dict:
    import lightgbm as lgb
    import xgboost as xgb
    boosting = dict(
        n_estimators=250, learning_rate=0.04, subsample=0.85,
        colsample_bytree=0.85, reg_lambda=1.0, n_jobs=2,
        random_state=seed,
    )
    return {
        "DecisionTree": DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=15, random_state=seed),
        "RandomForest": RandomForestRegressor(
            n_estimators=150, max_depth=14, min_samples_leaf=3,
            n_jobs=2, random_state=seed),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=4,
            subsample=0.85, random_state=seed),
        "XGBoost": xgb.XGBRegressor(
            max_depth=5, tree_method="hist", **boosting),
        "LightGBM": lgb.LGBMRegressor(
            num_leaves=31, min_child_samples=20, subsample_freq=5,
            verbose=-1, **boosting),
    }

def regression_metrics(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return {
        "WAPE": float(np.abs(y - p).sum() / y.sum()),
        "bias": float((p.mean() - y.mean()) / y.mean()),
        "R2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "MAE": float(np.abs(y - p).mean()),
        "RMSE": float(np.sqrt(((y - p) ** 2).mean())),
    }

def split_by_date(df: pd.DataFrame, train_end: str,
                  valid_start: str, valid_end: str):
    train = df[df["date"] <= pd.Timestamp(train_end)]
    valid = df[df["date"].between(valid_start, valid_end)]
    return train, valid


def baseline_validation_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate simple leakage-safe forecasting baselines on validation folds."""
    indexed = df.set_index("date")["revenue"].sort_index()
    horizon = 28
    level_ratio = (
        indexed.shift(horizon).rolling(91).mean()
        / indexed.shift(364 + horizon).rolling(91).mean()
    )
    predictions = {
        "Naive: revenue d-28": indexed.shift(horizon),
        "Seasonal naive: revenue d-364": indexed.shift(364),
        "Trailing mean: 28 days, lagged 28": indexed.shift(horizon).rolling(28).mean(),
        "Seasonal naive with level adjustment": indexed.shift(364) * level_ratio,
    }
    rows = []
    for label, train_end, valid_start, valid_end in FOLDS:
        _, valid = split_by_date(df, train_end, valid_start, valid_end)
        for name, prediction in predictions.items():
            pred = prediction.reindex(pd.DatetimeIndex(valid["date"])).to_numpy()
            pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
            rows.append({"fold": label, "baseline": name,
                         **regression_metrics(valid["revenue"], pred)})
    scores = pd.DataFrame(rows)
    summary = (scores[scores["fold"].isin(["Fold 2", "Fold 3"])]
               .groupby("baseline", as_index=False)
               .agg(CV_WAPE=("WAPE", "mean"), CV_bias=("bias", "mean")))
    fold1 = (scores[scores["fold"] == "Fold 1"]
             [["baseline", "WAPE"]].rename(columns={"WAPE": "Fold1_WAPE"}))
    return summary.merge(fold1, on="baseline", how="left").sort_values("CV_WAPE")

def validation_summary(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Use validation folds only for model selection; TEST is not touched here."""
    rows = []
    for fold_name, train_end, valid_start, valid_end in FOLDS:
        train, valid = split_by_date(df, train_end, valid_start, valid_end)
        for model_name, model in get_models().items():
            model.fit(train[features], np.log1p(train["revenue"].to_numpy()))
            pred = np.expm1(model.predict(valid[features]))
            rows.append({
                "fold": fold_name, "model": model_name,
                **regression_metrics(valid["revenue"], pred),
            })
    scores = pd.DataFrame(rows)
    selection_folds = ["Fold 2", "Fold 3"]
    summary = (scores[scores["fold"].isin(selection_folds)]
               .groupby("model", as_index=False)
               .agg(CV_WAPE=("WAPE", "mean"),
                    CV_bias=("bias", "mean"),
                    CV_R2=("R2", "mean")))
    # Keep the unusual 2019 window visible as a diagnostic, but never use it
    # in the model-selection score.
    fold1 = (scores[scores["fold"] == "Fold 1"]
             [["model", "WAPE", "bias"]]
             .rename(columns={"WAPE": "Fold1_WAPE", "bias": "Fold1_bias"}))
    summary = summary.merge(fold1, on="model", how="left")
    return summary.sort_values("CV_WAPE").reset_index(drop=True)

def feature_ablation_cv(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Ablation is evaluated on validation folds only (never on the final test set)."""
    history = ("lag", "roll", "ratio", "trend", "cv_")
    calendar = ("dow", "dom", "month", "quarter", "doy", "days_in",
                "is_week", "is_eom", "is_som", "is_odd", "fourier")
    groups = {
        "A. two raw lags": ["lag_28", "lag_364"],
        "B. eight raw lags": [c for c in features if c.startswith("lag_")],
        "C. history summaries": [c for c in features if c.startswith(history)],
        "D. history + calendar": [c for c in features if c.startswith(history + calendar)],
        "E. all feature groups": features,
    }
    rows = []
    for label, columns in groups.items():
        fold_scores = []
        for _, train_end, valid_start, valid_end in FOLDS[1:]:
            train, valid = split_by_date(df, train_end, valid_start, valid_end)
            model = get_models()["LightGBM"]
            model.fit(train[columns], np.log1p(train["revenue"].to_numpy()))
            pred = np.expm1(model.predict(valid[columns]))
            fold_scores.append(regression_metrics(valid["revenue"], pred)["WAPE"])
        rows.append({"feature_set": label, "n_features": len(columns),
                     "CV_WAPE": float(np.mean(fold_scores))})
    return pd.DataFrame(rows).sort_values("CV_WAPE").reset_index(drop=True)

def final_test_evaluation(df: pd.DataFrame, features: list[str],
                          selected_model_name: str) -> tuple[dict, pd.DataFrame, object]:
    """Call only after model/feature choices have been frozen using validation."""
    _, train_end, valid_start, valid_end = TEST_FOLD
    train, test = split_by_date(df, train_end, valid_start, valid_end)
    model = get_models()[selected_model_name]
    model.fit(train[features], np.log1p(train["revenue"].to_numpy()))
    pred = np.expm1(model.predict(test[features]))
    result = regression_metrics(test["revenue"], pred)
    predictions = test[["date", "revenue"]].copy()
    predictions["prediction"] = pred
    return result, predictions, model
