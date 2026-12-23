from pathlib import Path
import pandas as pd

def _parse_mixed_dates(values: pd.Series) -> pd.Series:
    """Parse ISO dates and dd/mm/yyyy dates, optionally with midnight time."""
    text = values.astype(str).str.strip().str.split().str[0]
    slash = text.str.contains("/", regex=False)
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    parsed.loc[slash] = pd.to_datetime(text.loc[slash], format="%d/%m/%Y", errors="raise")
    parsed.loc[~slash] = pd.to_datetime(text.loc[~slash], format="%Y-%m-%d", errors="raise")
    return parsed

def clean_sales(raw_path: str | Path) -> pd.DataFrame:
    """Clean the source sales file and fail loudly on conflicting duplicate dates."""
    raw = pd.read_csv(raw_path, dtype=str)
    required = {"Date", "Revenue", "COGS"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"sales.csv is missing columns: {sorted(missing)}")

    df = raw.rename(columns={"Date": "date", "Revenue": "revenue", "COGS": "cogs"}).copy()
    df["date"] = _parse_mixed_dates(df["date"])

    for col in ("revenue", "cogs"):
        df[col] = (
            df[col].astype(str).str.strip()
            .str.replace(",", "", regex=False)
            .pipe(pd.to_numeric, errors="raise")
        )

    if df[["date", "revenue", "cogs"]].isna().any().any():
        raise ValueError("Missing values found after parsing; inspect the raw file.")

    # Only remove duplicate dates when all values for that date are identical.
    duplicated = df[df["date"].duplicated(keep=False)]
    if not duplicated.empty:
        n_unique_values = duplicated.groupby("date")[["revenue", "cogs"]].nunique()
        conflicts = n_unique_values[(n_unique_values > 1).any(axis=1)]
        if not conflicts.empty:
            raise ValueError(
                "Conflicting duplicate dates found. Do not aggregate or drop them "
                f"without a business rule. Examples: {conflicts.index[:5].tolist()}"
            )
        df = df.drop_duplicates(subset="date", keep="first")

    df = df.sort_values("date").reset_index(drop=True)
    if df["date"].duplicated().any():
        raise AssertionError("Duplicate dates remain after cleaning.")
    if not df["date"].is_monotonic_increasing:
        raise AssertionError("Dates are not sorted.")
    expected = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    if len(expected) != len(df) or not df["date"].reset_index(drop=True).equals(pd.Series(expected)):
        raise ValueError("The cleaned daily series contains missing calendar dates.")
    if not (df[["revenue", "cogs"]] > 0).all().all():
        raise ValueError("Expected strictly positive revenue and COGS values.")
    return df

def load_promotions(path: str | Path) -> pd.DataFrame:
    promotions = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    required = {"start_date", "end_date", "discount_value", "applicable_category"}
    missing = required - set(promotions.columns)
    if missing:
        raise ValueError(f"promotions.csv is missing columns: {sorted(missing)}")
    if (promotions["end_date"] < promotions["start_date"]).any():
        raise ValueError("Promotion end_date precedes start_date.")
    return promotions
