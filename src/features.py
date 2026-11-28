"""Every feature the model reads: as-of history, text embeddings, user and item features, transforms.

In plain words: Step 2 of the pipeline. Turns cleaned reviews into numbers describing each user and each
product, using only what was known BEFORE each review (the as-of rule), plus the
preprocessing that is fitted on train rows only. src/pipeline.py calls these in the safe order.

Contents (in order):
  1. As-of aggregation (the anti-leak helper)
  2. Text embeddings (TF-IDF + SVD)
  3. User features
  4. Item features
  5. Fit-on-train transforms (scaling, imputation, one-hot, id vocabularies)
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data import normalize_size


# ==================================================================================================
# 1. As-of aggregation (the anti-leak helper)
#
# Point-in-time ("as of") aggregation.
#
# In plain words: The key anti-leak helper. For every review it adds up what the same user (or
# product) did EARLIER, never including that review itself or anything later. "As-of" means "using
# only what was known at that moment".
#
# Every feature in this package is computed from rows that are **strictly
# earlier** than the row it describes. That one rule is what keeps the label
# and the future out of the inputs: a row's own rating, its own review text and
# anything written on the same timestamp never contribute.
# ==================================================================================================

def asof_prior_sums(keys: pd.Series, times: pd.Series, values: pd.DataFrame) -> pd.DataFrame:
    """For each row: column sums of ``values`` over rows with the same key and a strictly earlier time.

    Rows sharing a (key, time) pair see the same prior, so ties never leak
    into each other. Output is aligned to ``values.index``; a row with no
    earlier rows gets zeros.
    """
    k = keys.to_numpy()
    t = times.to_numpy()
    frame = values.astype("float64").copy()
    frame["_k"] = k
    frame["_t"] = t
    per_group = frame.groupby(["_k", "_t"], sort=True).sum()
    inclusive = per_group.groupby(level=0).cumsum()
    prior = inclusive - per_group  # drops the group's own (and later-tied) contribution
    out = prior.reindex(pd.MultiIndex.from_arrays([k, t]))
    out.index = values.index
    return out


# ==================================================================================================
# 2. Text embeddings (TF-IDF + SVD)
#
# TF-IDF + truncated SVD review-text embeddings (fit on train text only).
#
# In plain words: Turns review text into short lists of numbers (TF-IDF, then SVD) so the model can
# "read" what users wrote.
# ==================================================================================================

def fit_text_model(train_texts: pd.Series, *, max_features: int, min_df, max_df, n_components: int, seed: int):
    """Fit TF-IDF then SVD on the given (train) texts; returns (tfidf, svd)."""
    texts = train_texts.fillna("")
    tfidf = TfidfVectorizer(max_features=max_features, min_df=min_df, max_df=max_df)
    x = tfidf.fit_transform(texts)
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    svd.fit(x)
    return tfidf, svd


def has_text(texts: pd.Series) -> np.ndarray:
    """True for reviews that contain real text (not missing, not just spaces)."""
    return texts.fillna("").str.strip().ne("").to_numpy()


def embed_texts(tfidf, svd, texts: pd.Series) -> np.ndarray:
    """(n, n_components) float32 embeddings; rows with no text are all zeros."""
    emb = svd.transform(tfidf.transform(texts.fillna(""))).astype(np.float32)
    emb[~has_text(texts)] = 0.0
    return emb


# ==================================================================================================
# 3. User features
#
# User-side features, built as-of each interaction.
#
# In plain words: Builds the user-side numbers: how many reviews the user wrote before, their average
# rating, how often they recommend, a vector summarising the text they wrote, and their skin/eye/hair
# profile.
#
# For the interaction at time t, the history features aggregate only the same
# user's reviews with time < t. Demographics are the row's own self-reported
# profile (available at serving time as profile info, and not derived from the
# label). Review helpfulness / feedback counts are deliberately **not** used:
# they are 2023 snapshots that keep accruing after a review is posted, so they
# would leak the future into early rows.
# ==================================================================================================

DEMOGRAPHIC_COLUMNS = ["skin_tone", "skin_type", "eye_color", "hair_color"]


def text_columns(n: int) -> list[str]:
    """Names of the text-vector columns: u_text_00, u_text_01, ..."""
    return [f"u_text_{i:02d}" for i in range(n)]


def build_user_asof(df: pd.DataFrame, text_emb: np.ndarray) -> pd.DataFrame:
    """Raw (unscaled, un-imputed) user features, one row per interaction in ``df``.

    ``text_emb`` is the (len(df), d) embedding of each row's own review; it is
    only ever used through *earlier* rows of the same user.
    """
    d = text_emb.shape[1]
    tcols = text_columns(d)
    rec = df["is_recommended"]
    texted = has_text(df["review_text"])

    values = pd.DataFrame(
        {
            "n": 1.0,
            "rating": df["rating"].to_numpy(),
            "rec": rec.fillna(0).to_numpy(),
            "rec_n": rec.notna().astype(float).to_numpy(),
            "text_n": texted.astype(float),
        },
        index=df.index,
    )
    values[tcols] = text_emb  # zeros where the review has no text
    prior = asof_prior_sums(df["author_id"], df["submission_time"], values)

    n = prior["n"]
    out = pd.DataFrame(index=df.index)
    out["u_hist_count"] = n
    out["u_has_history"] = (n > 0).astype(float)
    out["u_rating_mean"] = (prior["rating"] / n).where(n > 0)
    out["u_rec_mean"] = (prior["rec"] / prior["rec_n"]).where(prior["rec_n"] > 0)
    text_n = prior["text_n"]
    text_mean = prior[tcols].div(text_n.where(text_n > 0), axis=0)  # NaN when no prior text
    out = pd.concat([out, text_mean], axis=1)
    for c in DEMOGRAPHIC_COLUMNS:
        out[c] = df[c]
    return out


# ==================================================================================================
# 4. Item features
#
# Item-side features: static catalog attributes + as-of interaction stats.
#
# In plain words: Builds the product-side numbers: catalogue facts (price, size, brand size, flags)
# plus how many reviews and what average rating the product had BEFORE each review.
#
# Dropped on purpose: product_info's ``rating``, ``reviews``, ``loves_count``
# and ``out_of_stock``. They are 2023 snapshots computed from all reviews
# (including test-period ones), so they would leak the future. The as-of
# popularity / mean-rating columns below replace them.
# ==================================================================================================

STATIC_BINARY = ["limited_edition", "new", "online_only", "sephora_exclusive"]
STATIC_NUMERIC = ["price_usd", "child_count", "child_max_price", "child_min_price", "size_ml", "brand_freq"]
STATIC_CATEGORICAL = ["primary_category", "variation_type"]


def build_item_static(product_info: pd.DataFrame) -> pd.DataFrame:
    """One row per product, indexed by product_id; raw values (scaling happens later)."""
    info = product_info.copy()
    info["product_id"] = info["product_id"].astype(str)
    info = info.drop_duplicates("product_id").set_index("product_id")

    out = pd.DataFrame(index=info.index)
    for c in STATIC_BINARY:
        out[c] = pd.to_numeric(info[c], errors="coerce").fillna(0.0)
    for c in ["price_usd", "child_count", "child_max_price", "child_min_price"]:
        out[c] = pd.to_numeric(info[c], errors="coerce")
    out["size_ml"] = info["size"].map(normalize_size)
    # catalog breadth of the brand: label-free, so safe to compute on the whole catalog
    out["brand_freq"] = info["brand_id"].map(info["brand_id"].value_counts()).astype(float)
    for c in STATIC_CATEGORICAL:
        out[c] = info[c]
    return out


def shrunk_mean(total, n, prior_mean: float, shrinkage: float):
    """(sum + k*prior) / (n + k): pulls sparse items toward the train mean."""
    return (total + shrinkage * prior_mean) / (n + shrinkage)


def build_item_asof(df: pd.DataFrame, prior_mean: float, shrinkage: float) -> pd.DataFrame:
    """As-of popularity and shrunk mean rating for each row's product.

    ``prior_mean`` must come from train only. An item with no earlier ratings
    gets exactly ``prior_mean`` and a count of 0.
    """
    values = pd.DataFrame({"n": 1.0, "rating": df["rating"].to_numpy()}, index=df.index)
    prior = asof_prior_sums(df["product_id"], df["submission_time"], values)
    out = pd.DataFrame(index=df.index)
    out["i_hist_count"] = prior["n"]
    out["i_rating_mean"] = shrunk_mean(prior["rating"], prior["n"], prior_mean, shrinkage)
    return out


def join_item_static(df: pd.DataFrame, static: pd.DataFrame) -> pd.DataFrame:
    """Per-interaction copy of the static attributes (NaN for products missing from the catalog)."""
    joined = static.reindex(df["product_id"].to_numpy())
    joined.index = df.index
    return joined


# ==================================================================================================
# 5. Fit-on-train transforms (scaling, imputation, one-hot, id vocabularies)
#
# Fit-on-train preprocessing: scaling, imputation, one-hot, and id vocabularies.
#
# In plain words: Preprocessing that is learned on the training data only: scale numbers, fill gaps,
# one-hot encode categories and map ids to integers.
#
# Everything learned (medians, means, stds, category lists, id lists) comes from
# the rows passed to ``fit`` - the pipeline only ever passes train rows. The
# same fitted object is what serving must load, so training and inference
# cannot disagree about column order or scaling.
# ==================================================================================================

OTHER = "__other__"


class TabularTransformer:
    """Numeric (optional log1p) -> impute -> standardise; binary passthrough; fixed-vocab one-hot.

    Output column order is fixed at fit time (``feature_names_``):
    numeric, missing indicators, binary, then one-hot blocks.
    """

    def __init__(self, numeric=(), log1p=(), binary=(), categorical=(), missing_indicators=(), min_count=1):
        """numeric: columns to scale (log1p: take log(1+x) first); binary: 0/1 columns passed through;
        categorical: columns to one-hot; missing_indicators: columns that also get a 0/1 "was
        missing" flag; min_count: rarest category to keep.
        """
        self.numeric = list(numeric)
        self.log1p = set(log1p)
        self.binary = list(binary)
        self.categorical = list(categorical)
        self.missing_indicators = list(missing_indicators)
        self.min_count = min_count

    def _numeric_values(self, df: pd.DataFrame, c: str) -> np.ndarray:
        """Read a numeric column as floats (optionally log-transformed); bad values become NaN."""
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype="float64")
        if c in self.log1p:
            x = np.log1p(np.clip(x, 0.0, None))  # NaN stays NaN
        return x

    def fit(self, df: pd.DataFrame) -> "TabularTransformer":
        """Learn from the training rows only: fill values, means and spreads, and the list of
        categories.
        """
        self.fill_, self.mean_, self.std_ = {}, {}, {}
        for c in self.numeric:
            x = self._numeric_values(df, c)
            fill = np.nanmedian(x) if np.isfinite(x).any() else 0.0
            filled = np.where(np.isnan(x), fill, x)
            std = filled.std()
            self.fill_[c] = float(fill)
            self.mean_[c] = float(filled.mean())
            self.std_[c] = float(std) if std > 0 else 1.0
        self.categories_ = {}
        for c in self.categorical:
            counts = df[c].dropna().astype(str).value_counts()
            self.categories_[c] = sorted(counts[counts >= self.min_count].index)
        self.feature_names_ = (
            self.numeric
            + [f"{c}__missing" for c in self.missing_indicators]
            + self.binary
            + [f"{c}={v}" for c in self.categorical for v in self.categories_[c] + [OTHER]]
        )
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Apply what was learned: fill gaps, scale, flag missing, one-hot; returns a float32 matrix.
        """
        cols = []
        for c in self.numeric:
            x = self._numeric_values(df, c)
            x = np.where(np.isnan(x), self.fill_[c], x)
            cols.append((x - self.mean_[c]) / self.std_[c])
        for c in self.missing_indicators:
            cols.append(pd.to_numeric(df[c], errors="coerce").isna().to_numpy(dtype="float64"))
        for c in self.binary:
            cols.append(pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype="float64"))
        for c in self.categorical:
            values = df[c].astype(object).where(df[c].notna(), None)
            values = values.map(lambda v: None if v is None else str(v)).to_numpy()
            known = set(self.categories_[c])
            for cat in self.categories_[c]:
                cols.append((values == cat).astype("float64"))
            cols.append(np.array([v is None or v not in known for v in values], dtype="float64"))
        return np.column_stack(cols).astype(np.float32)


class IdVocab:
    """Maps ids seen in train to 1..N; anything else (cold) maps to 0."""

    def fit(self, ids: pd.Series) -> "IdVocab":
        """Learn the ids that appear in training and number them 1..N."""
        self.index_ = {v: i + 1 for i, v in enumerate(sorted(pd.unique(ids.dropna())))}
        return self

    def __len__(self) -> int:  # number of embedding rows incl. the cold slot 0
        """Number of slots: the known ids plus slot 0 for "unknown"."""
        return len(self.index_) + 1

    def transform(self, ids: pd.Series) -> np.ndarray:
        """Convert ids to integers; ids never seen in training become 0."""
        return ids.map(self.index_).fillna(0).to_numpy(dtype="int64")
