"""Load the raw reviews, clean them, and split them by date.

In plain words: Step 1 of the pipeline. Loads the raw review CSVs and cleans them (drops broken user ids,
removes duplicate scrapes, keeps one row per (user, product)), cuts the reviews by date into
train / validation / test, and parses messy product size text into millilitres.

Contents (in order):
  1. Cleaning
  2. Temporal split
  3. Size parsing
"""
import numpy as np
import pandas as pd
import re
from dataclasses import dataclass
from pathlib import Path


# ==================================================================================================
# 1. Cleaning
#
# Load and clean the raw Sephora reviews into one row per (user, product).
#
# In plain words: Loads the raw review CSVs and cleans them: drops broken user ids, removes duplicate
# scrapes and keeps one row per (user, product) - the user's latest review.
#
# The cleaning rules mirror dbt_project/models/staging/stg_reviews.sql so the
# Python pipeline and the warehouse agree on what a "review" is:
#
# 1. drop corrupted author_ids (letters mixed into a numeric id);
# 2. collapse scrape duplicates that agree on (author_id, product_id,
#    submission_time, review_text), keeping the row with the most feedback.
#
# On top of that this module reduces to one *interaction* per (author_id,
# product_id), keeping the user's **latest** review of that product. The old
# pipeline averaged repeated ratings, which blends a later review into an
# earlier timestamp; under a temporal split that would leak. Keeping one row
# also means a (user, product) pair can never straddle train and test.
# ==================================================================================================

REVIEW_FILES = [
    "reviews_0-250.csv",
    "reviews_250-500.csv",
    "reviews_500-750.csv",
    "reviews_750-1250.csv",
    "reviews_1250-end.csv",
]

INTERACTION_COLUMNS = [
    "author_id",
    "product_id",
    "rating",
    "is_recommended",
    "helpfulness",
    "total_feedback_count",
    "submission_time",
    "review_text",
    "skin_tone",
    "skin_type",
    "eye_color",
    "hair_color",
]

_DEDUP_KEY = ["author_id", "product_id", "submission_time", "review_text"]


def load_raw_reviews(data_dir: str | Path) -> pd.DataFrame:
    """Concatenate the five raw review CSVs, keeping only the modelling columns."""
    data_dir = Path(data_dir)
    frames = [
        pd.read_csv(data_dir / f, usecols=INTERACTION_COLUMNS, low_memory=False)
        for f in REVIEW_FILES
    ]
    return pd.concat(frames, ignore_index=True)


def clean_reviews(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the stg_reviews rules, then keep each user's latest review per product.

    Returns a frame sorted by (submission_time, author_id, product_id) with a
    fresh RangeIndex, so row order is deterministic.
    """
    df = raw[INTERACTION_COLUMNS].copy()
    df["author_id"] = df["author_id"].astype(str)
    df["product_id"] = df["product_id"].astype(str)
    df = df.loc[~df["author_id"].str.contains(r"[a-zA-Z]", regex=True, na=False)]

    df["submission_time"] = pd.to_datetime(df["submission_time"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["submission_time", "rating"])
    df = df[df["rating"].between(1, 5)]

    # Scrape duplicates: keep the most complete snapshot (most feedback recorded).
    df = df.sort_values(
        ["total_feedback_count", "author_id", "product_id"],
        ascending=[False, True, True],
        na_position="last",
        kind="stable",
    )
    df = df.drop_duplicates(subset=_DEDUP_KEY, keep="first")

    # One interaction per (user, product): the latest review wins.
    df = df.sort_values(
        ["submission_time", "total_feedback_count"],
        ascending=[True, True],
        na_position="first",
        kind="stable",
    )
    df = df.drop_duplicates(subset=["author_id", "product_id"], keep="last")

    df = df.sort_values(
        ["submission_time", "author_id", "product_id"], kind="stable"
    ).reset_index(drop=True)
    return df


def load_interactions(
    data_dir: str | Path, cache_dir: str | Path | None = None, refresh: bool = False
) -> pd.DataFrame:
    """Cleaned interactions, read from a parquet cache when one exists."""
    cache_path = Path(cache_dir) / "interactions.parquet" if cache_dir else None
    if cache_path is not None and cache_path.exists() and not refresh:
        return pd.read_parquet(cache_path)

    df = clean_reviews(load_raw_reviews(data_dir))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


# ==================================================================================================
# 2. Temporal split
#
# Global temporal train/val/test split.
#
# In plain words: Cuts the reviews by date into train (oldest), validation and test (newest), and
# checks that nothing from the future leaks into the past.
#
# Interactions are ordered by ``submission_time``: the oldest go to train, the
# newest to test. Cut-offs fall on a timestamp, never inside one, so rows that
# share a timestamp (reviews are dated to the day) always land in the same
# split. That makes ``max(train) < min(val) <= max(val) < min(test)`` hold
# strictly, which is what lets later steps build "as of" features from strictly
# earlier rows without peeking at the future.
# ==================================================================================================

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitCutoffs:
    """The two dates that cut time into train (before val_start), validation, and test (from test_start
    on).
    """
    val_start: pd.Timestamp
    test_start: pd.Timestamp


def temporal_split(
    df: pd.DataFrame,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    time_col: str = "submission_time",
) -> tuple[pd.Series, SplitCutoffs]:
    """Label every row 'train' / 'val' / 'test'; returns (labels, cutoffs).

    Fractions are targets: because cut-offs snap to a timestamp, realised
    sizes differ slightly. ``labels`` is aligned to ``df.index``.
    """
    if val_frac <= 0 or test_frac <= 0:
        raise ValueError("val_frac and test_frac must be positive")
    if val_frac + test_frac >= 1:
        raise ValueError("val_frac + test_frac must be < 1")

    times = df[time_col].sort_values().to_numpy()
    n = len(times)
    val_start = pd.Timestamp(times[int(n * (1 - val_frac - test_frac))])
    test_start = pd.Timestamp(times[int(n * (1 - test_frac))])
    if not val_start < test_start:
        raise ValueError("Timestamps too coarse for the requested split fractions")

    t = df[time_col]
    labels = pd.Series("train", index=df.index, dtype="object")
    labels[t >= val_start] = "val"
    labels[t >= test_start] = "test"
    return labels.astype("category"), SplitCutoffs(val_start, test_start)


def assert_no_leakage(df: pd.DataFrame, labels: pd.Series, time_col: str = "submission_time") -> None:
    """Raise AssertionError if the split lets the future leak into the past."""
    t = df[time_col]
    train_max = t[labels == "train"].max()
    val_min, val_max = t[labels == "val"].min(), t[labels == "val"].max()
    test_min = t[labels == "test"].min()
    assert train_max < val_min, f"train ({train_max}) overlaps val ({val_min})"
    assert val_max < test_min, f"val ({val_max}) overlaps test ({test_min})"

    pairs = df.assign(_s=labels.to_numpy()).groupby(["author_id", "product_id"])["_s"].nunique()
    assert (pairs == 1).all(), "a (user, product) pair appears in more than one split"


def split_report(df: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Per-split size, date range and cold-start shares (the numbers to sanity-check).

    ``cold_user`` / ``cold_item`` is the share of a split's rows whose user /
    product has no row in *train*; for train itself it is 0 by definition.
    """
    train = df[labels == "train"]
    known_users = set(train["author_id"])
    known_items = set(train["product_id"])
    rows = []
    for name in SPLITS:
        part = df[labels == name]
        rows.append(
            {
                "split": name,
                "rows": len(part),
                "frac": len(part) / len(df),
                "start": part["submission_time"].min(),
                "end": part["submission_time"].max(),
                "cold_user": float((~part["author_id"].isin(known_users)).mean()),
                "cold_item": float((~part["product_id"].isin(known_items)).mean()),
                "mean_rating": float(part["rating"].mean()),
            }
        )
    return pd.DataFrame(rows).set_index("split")


# ==================================================================================================
# 3. Size parsing
#
# Feature-cleaning utilities used to build the item feature matrix.
#
# In plain words: Parses messy product size text such as "1.7 oz / 50 mL" into one number of
# millilitres.
#
# Parses the raw `size` strings for the item features in src/features.py; a standalone function so the logic can be
# unit tested on its own.
# ==================================================================================================

def normalize_size(text):
    """Convert the 'size' field to millilitres (mL), with oz converted to mL.

    Solids in g are left as-is. If parsing fails, returns np.nan.
    """
    if pd.isna(text):
        return np.nan

    text = str(text).strip().lower()

    # Match the first numeric value and a valid unit (ml, mL, g, oz), with optional
    # spaces or separators. Handles: "1 oz / 30 ml", "1oz/30ml", ".5 oz / 15 mL",
    # "2 x 0.5oz/15ml"
    m = re.search(r'(?<!\w)([\d.]+)\s*(oz|fl oz|ml|g|mL|grams?)(?!\w)', text)

    if not m:
        return np.nan

    val = m.group(1)
    unit = m.group(2)

    try:
        val = float(val)
    except ValueError:
        return np.nan

    unit = unit.lower()
    if unit in ('ml', 'mL'):
        return val
    elif unit in ('oz', 'fl oz'):
        return val * 29.5735  # Assume oz means fluid oz
    elif unit in ('g', 'gram', 'grams'):
        return val  # Leave solids in g
    else:
        return np.nan
