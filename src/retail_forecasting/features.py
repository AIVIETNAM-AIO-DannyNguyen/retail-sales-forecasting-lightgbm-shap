import numpy as np
import pandas as pd
from .config import HORIZON, TET_DATES, RETAIL_SPECIAL_DAYS

HISTORY_PREFIXES = ("lag", "roll", "ratio", "trend", "cv_")

def add_lag_features(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Create target-history features using information available by d-horizon."""
    out = df.copy()
    y = out["revenue"]
    safe = y.shift(horizon)

    for lag in (28, 35, 42, 56, 91, 182, 364, 371):
        out[f"lag_{lag}"] = y.shift(lag)

    for window in (7, 28, 91, 364):
        out[f"roll_mean_{window}"] = safe.rolling(
            window, min_periods=max(2, window // 4)
        ).mean()
        out[f"roll_std_{window}"] = safe.rolling(
            window, min_periods=max(2, window // 4)
        ).std()

    out["roll_min_91"] = safe.rolling(91, min_periods=20).min()
    out["roll_max_91"] = safe.rolling(91, min_periods=20).max()

    # Smoothed comparable dates from the prior year; these remain in the past.
    out["lag364_smooth7"] = y.shift(361).rolling(7, min_periods=3).mean()
    out["lag364_smooth28"] = y.shift(350).rolling(28, min_periods=10).mean()

    out["ratio_28_364"] = out["roll_mean_28"] / out["roll_mean_364"]
    out["ratio_91_364"] = out["roll_mean_91"] / out["roll_mean_364"]
    out["trend_28_91"] = out["roll_mean_28"] - out["roll_mean_91"]
    out["cv_91"] = out["roll_std_91"] / out["roll_mean_91"]
    return out

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = out["date"]
    out["dow"] = d.dt.dayofweek
    out["dom"] = d.dt.day
    out["month"] = d.dt.month
    out["quarter"] = d.dt.quarter
    out["doy"] = d.dt.dayofyear
    out["days_in_month"] = d.dt.days_in_month
    out["dom_reverse"] = out["days_in_month"] - out["dom"]
    out["is_weekend"] = (out["dow"] >= 5).astype("int8")
    out["is_eom"] = (out["dom_reverse"] <= 3).astype("int8")
    out["is_som"] = (out["dom"] <= 2).astype("int8")
    out["is_odd_year"] = (d.dt.year % 2).astype("int8")
    for k in (1, 2, 3, 4):
        out[f"fourier_sin{k}"] = np.sin(2 * np.pi * k * out["doy"] / 365.25)
        out[f"fourier_cos{k}"] = np.cos(2 * np.pi * k * out["doy"] / 365.25)
    return out

def add_tet_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = out["date"]
    tet = pd.to_datetime(pd.Series(TET_DATES))
    offsets = np.stack([(d - day).dt.days.to_numpy() for day in tet])
    nearest = offsets[np.abs(offsets).argmin(axis=0), np.arange(len(out))]
    out["days_to_tet"] = nearest
    out["tet_before"] = out["days_to_tet"].between(-30, -1).astype("int8")
    out["tet_after"] = out["days_to_tet"].between(0, 14).astype("int8")
    special = set(RETAIL_SPECIAL_DAYS)
    out["is_special_day"] = np.array(
        [(m, day) in special for m, day in zip(d.dt.month, d.dt.day)],
        dtype="int8",
    )
    return out

def add_promo_features(df: pd.DataFrame, promotions: pd.DataFrame) -> pd.DataFrame:
    """Use only the supplied promotion calendar (assumed known ahead of time)."""
    out = df.copy()
    out["promo_n"] = 0
    out["promo_disc_max"] = 0.0
    out["promo_day_idx"] = -1
    out["promo_streetwear"] = 0
    out["promo_outdoor"] = 0

    for row in promotions.itertuples(index=False):
        mask = out["date"].between(row.start_date, row.end_date)
        if not mask.any():
            continue
        out.loc[mask, "promo_n"] += 1
        out.loc[mask, "promo_disc_max"] = np.maximum(
            out.loc[mask, "promo_disc_max"], float(row.discount_value)
        )
        days_since_start = (out.loc[mask, "date"] - row.start_date).dt.days
        current = out.loc[mask, "promo_day_idx"]
        out.loc[mask, "promo_day_idx"] = np.where(
            current < 0, days_since_start, np.minimum(current, days_since_start)
        )
        if getattr(row, "applicable_category", None) == "Streetwear":
            out.loc[mask, "promo_streetwear"] = 1
        elif getattr(row, "applicable_category", None) == "Outdoor":
            out.loc[mask, "promo_outdoor"] = 1

    out["promo_any"] = (out["promo_n"] > 0).astype("int8")
    return out

def build_features(sales: pd.DataFrame, promotions: pd.DataFrame,
                   horizon: int = HORIZON) -> tuple[pd.DataFrame, list[str]]:
    df = add_lag_features(sales, horizon)
    df = add_calendar_features(df)
    df = add_tet_features(df)
    df = add_promo_features(df, promotions)

    # Revenue is the target; COGS is contemporaneous and unavailable at forecast time.
    feature_cols = [c for c in df.columns if c not in {"date", "revenue", "cogs"}]
    df = df.dropna(subset=["lag_371", "roll_mean_364"]).reset_index(drop=True)
    if df[feature_cols].isna().any().any():
        bad = df[feature_cols].columns[df[feature_cols].isna().any()].tolist()
        raise ValueError(f"Unexpected missing feature values: {bad}")
    return df, feature_cols

def leakage_probe(sales: pd.DataFrame, horizon: int = HORIZON,
                  n_checkpoints: int = 8) -> dict:
    """Perturb the most recent H labels at several dates; historical features must not move."""
    base = add_lag_features(sales, horizon)
    cols = [c for c in base if c.startswith(HISTORY_PREFIXES)]
    checkpoints = np.linspace(max(horizon, 400), len(sales) - 1,
                               n_checkpoints, dtype=int)
    worst = 0.0
    y_col = "revenue"
    for row in checkpoints:
        perturbed = sales.copy()
        perturbed.loc[perturbed.index[row - horizon + 1:row + 1], y_col] *= 9.3
        changed = add_lag_features(perturbed, horizon)
        delta = (base[cols].iloc[row].fillna(-1) -
                 changed[cols].iloc[row].fillna(-1)).abs().max()
        worst = max(worst, float(delta))
    return {"max_change": worst, "n_checkpoints": len(checkpoints),
            "n_features_checked": len(cols), "passed": worst < 1e-9}
