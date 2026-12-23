from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

HORIZON = 28
SEED = 42

# Validation windows. Fold 1 is retained as a regime-shift diagnostic;
# model selection uses Fold 2 and Fold 3 only, as in the source analysis.
FOLDS = [
    ("Fold 1", "2019-05-31", "2019-07-01", "2019-12-31"),
    ("Fold 2", "2020-05-31", "2020-07-01", "2020-12-31"),
    ("Fold 3", "2021-05-31", "2021-07-01", "2021-12-31"),
]
TEST_FOLD = ("TEST", "2022-05-31", "2022-07-01", "2022-12-31")

TET_DATES = [
    "2012-01-23", "2013-02-10", "2014-01-31", "2015-02-19",
    "2016-02-08", "2017-01-28", "2018-02-16", "2019-02-05",
    "2020-01-25", "2021-02-12", "2022-02-01", "2023-01-22",
]
RETAIL_SPECIAL_DAYS = [
    (1, 1), (3, 8), (4, 30), (5, 1), (9, 2),
    (10, 20), (11, 11), (12, 12), (12, 24), (12, 25),
]
