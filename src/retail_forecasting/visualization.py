from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_sales_overview(sales: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    daily = sales.set_index("date")["revenue"]
    fig, ax = plt.subplots(figsize=(12, 5))
    daily.plot(ax=ax, alpha=0.35, linewidth=0.7, label="Daily revenue")
    daily.rolling(30).mean().plot(ax=ax, linewidth=1.8, label="30-day rolling mean")
    ax.set(title="Daily retail revenue", xlabel="Date", ylabel="Revenue")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "daily_revenue_overview.png", dpi=160)
    plt.close(fig)

    annual = sales.assign(year=sales.date.dt.year).groupby("year").revenue.mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    annual.plot(kind="bar", ax=ax)
    ax.set(title="Mean daily revenue by year", xlabel="Year", ylabel="Mean daily revenue")
    fig.tight_layout()
    fig.savefig(output_dir / "annual_mean_revenue.png", dpi=160)
    plt.close(fig)


def plot_test_predictions(predictions: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(predictions.date, predictions.revenue, label="Actual", linewidth=1.2)
    ax.plot(predictions.date, predictions.prediction, label="Forecast", linewidth=1.2)
    ax.set(title="Rolling-origin 28-day-ahead forecast: final test window",
           xlabel="Target date", ylabel="Revenue")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "test_actual_vs_forecast.png", dpi=160)
    plt.close(fig)


def plot_shap_summary(shap_values, X_test: pd.DataFrame, output_dir: Path) -> None:
    import shap
    output_dir.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(shap_values, X_test, show=False, max_display=15)
    fig = plt.gcf()
    fig.set_size_inches(10, 7)
    fig.tight_layout()
    fig.savefig(output_dir / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
