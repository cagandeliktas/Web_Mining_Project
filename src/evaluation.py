"""Everything that scores methods: metrics, ranking, the benchmark, significance tests, neighbours.

In plain words: Step 4 of the pipeline. Rating metrics, full-catalog ranking, the benchmark that runs all
baselines and the two-tower on val and test, paired significance tests, and nearest-product
lookup over the learned item embeddings.

Contents (in order):
  1. Rating metrics
  2. Full-catalog ranking
  3. Benchmark: baselines vs two-tower
  4. Paired significance tests (A/B)
  5. Nearest products by item embedding
"""
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from scipy import stats

from src.baselines import BiasBaseline, GlobalMean, ItemKNN, ItemMean, UserMean, asof_additive
from src.features import build_item_static, join_item_static, shrunk_mean
from src.model import InteractionData, predict


# ==================================================================================================
# 1. Rating metrics
#
# Rating metrics, overall and by how much history the user had at prediction time.
#
# In plain words: Basic error measures (RMSE, MAE) and a breakdown by how many reviews the user had
# written before.
# ==================================================================================================

HISTORY_BUCKETS = [("no history", 0, 0), ("1 prior", 1, 1), ("2-4 prior", 2, 4), ("5+ prior", 5, 10**9)]


def rmse(y, pred) -> float:
    """Root mean squared error: the typical size of the prediction error in stars, punishing big misses
    more. Lower is better.
    """
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2)))


def mae(y, pred) -> float:
    """Mean absolute error: the average distance between prediction and truth, in stars. Lower is
    better.
    """
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))


def history_bucket_masks(u_hist_count) -> dict:
    """Group rows by how many reviews the user had written before (none / 1 / 2-4 / 5+) so we can see
    where a method works.
    """
    c = np.asarray(u_hist_count)
    return {name: (c >= lo) & (c <= hi) for name, lo, hi in HISTORY_BUCKETS}


def rating_report(y, preds: dict, u_hist_count) -> pd.DataFrame:
    """One row per method: overall RMSE/MAE plus RMSE inside each history bucket."""
    masks = history_bucket_masks(u_hist_count)
    rows = {}
    for name, p in preds.items():
        row = {"rmse": rmse(y, p), "mae": mae(y, p)}
        for b, m in masks.items():
            row[f"rmse [{b}]"] = rmse(np.asarray(y)[m], np.asarray(p)[m]) if m.any() else np.nan
        rows[name] = row
    return pd.DataFrame(rows).T


# ==================================================================================================
# 2. Full-catalog ranking
#
# Full-catalog ranking evaluation.
#
# In plain words: Tests how well each method finds the product a user really reviewed among the whole
# catalogue (the "which product next?" question), rather than predicting a rating.
#
# Question: at the moment a user posts a review they liked, how high does a
# method rank *that product* among every product they could have picked?
#
# Protocol (identical for every method):
# - targets are held-out interactions rated >= ``threshold`` ("liked");
# - candidates are all catalog products first reviewed on or before that day,
#   minus products the user had already reviewed (strictly earlier);
# - item-side features are rebuilt *as of that day* (popularity / mean rating
#   from strictly earlier reviews), so nothing from the future is used;
# - ties count half (average rank), so degenerate all-equal scores get no credit.
#
# A rating predictor ranks by predicted rating; popularity ranks by prior
# review count. They answer different questions, which is the point of showing
# both.
# ==================================================================================================

def rank_of_target(scores: np.ndarray, target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """1-based average rank of ``target`` among valid candidates, per row.

    scores, valid: (n_rows, n_items); target: (n_rows,) column indices (must be valid).
    """
    rows = np.arange(len(target))
    t = scores[rows, target][:, None]
    greater = ((scores > t) & valid).sum(1)
    ties = ((scores == t) & valid).sum(1) - 1  # exclude the target itself
    return 1.0 + greater + 0.5 * ties


def ranking_metrics(ranks: np.ndarray, ks) -> dict:
    """Turn the rank of the true product into: HR@k (was it in the top k?), NDCG@k (higher credit for
    higher ranks) and MRR (average 1/rank). Higher is better.
    """
    out = {"mrr": float(np.mean(1.0 / ranks))}
    for k in ks:
        hit = ranks <= k
        out[f"hr@{k}"] = float(hit.mean())
        out[f"ndcg@{k}"] = float(np.mean(np.where(hit, 1.0 / np.log2(ranks + 1.0), 0.0)))
    return out


class CatalogSnapshots:
    """Per-day item state (prior review count / rating sum / launched?) from strictly earlier reviews."""

    def __init__(self, inter: pd.DataFrame):
        """Sort all reviews by time and remember when each product was first reviewed."""
        order = np.argsort(inter["submission_time"].to_numpy(), kind="stable")
        self.t = inter["submission_time"].to_numpy()[order]
        self.items = np.array(sorted(inter["product_id"].unique()))
        self.pos = pd.Series(np.arange(len(self.items)), index=self.items)
        self.j = self.pos.reindex(inter["product_id"]).to_numpy()[order]
        self.r = inter["rating"].to_numpy(dtype="float64")[order]
        self.first_seen = (
            pd.Series(inter["submission_time"].to_numpy()).groupby(inter["product_id"].to_numpy()).min().reindex(self.items)
        ).to_numpy()

    def iter_days(self, days):
        """Yield (day, counts, sums, launched) for ascending ``days``; state covers rows with time < day."""
        counts = np.zeros(len(self.items))
        sums = np.zeros(len(self.items))
        ptr = 0
        for day in sorted(days):
            end = np.searchsorted(self.t, day, side="left")
            if end > ptr:
                np.add.at(counts, self.j[ptr:end], 1.0)
                np.add.at(sums, self.j[ptr:end], self.r[ptr:end])
                ptr = end
            yield day, counts.copy(), sums.copy(), self.first_seen <= day


def item_frame_at(snap_items, counts, sums, static: pd.DataFrame, mu: float, shrinkage: float) -> pd.DataFrame:
    """Raw item feature frame for every catalog item as of one day (same columns build_features produces)."""
    frame = pd.DataFrame({"product_id": snap_items})
    frame["i_hist_count"] = counts
    frame["i_rating_mean"] = shrunk_mean(sums, counts, mu, shrinkage)
    return pd.concat([frame, join_item_static(frame, static)], axis=1)


def evaluate_ranking(
    fs, inter: pd.DataFrame, static: pd.DataFrame, model, split: str, *, threshold: float, ks, n_sample: int,
    shrinkage: float, seed: int = 0,
) -> dict:
    """Rank liked held-out interactions of ``split`` against the catalog; returns per-row ranks per method.

    ``inter`` = author_id, product_id, rating, submission_time for ALL rows, aligned to ``fs`` row order.
    """
    rng = np.random.default_rng(seed)
    cand = np.where((fs.split == split) & (fs.y >= threshold))[0]
    rows = np.sort(rng.choice(cand, size=min(n_sample, len(cand)), replace=False))

    snaps = CatalogSnapshots(inter)
    n_items = len(snaps.items)
    target = snaps.pos.reindex(inter["product_id"].iloc[rows]).to_numpy()
    days = inter["submission_time"].iloc[rows].to_numpy()

    # products each sampled user had already reviewed, strictly before the target day
    sub = inter[inter["author_id"].isin(set(inter["author_id"].iloc[rows]))]
    by_author = {a: (g["submission_time"].to_numpy(), snaps.pos.reindex(g["product_id"]).to_numpy())
                 for a, g in sub.groupby("author_id")}

    item_idx = torch.from_numpy(fs.artifacts["item_vocab"].transform(pd.Series(snaps.items)).copy())
    item_tf = fs.artifacts["item_tf"]
    model = model.cpu().eval()
    with torch.no_grad():
        user_emb = model.user_tower(torch.from_numpy(fs.X_user[rows])).numpy()
        item_bias = model.item_bias(item_idx).squeeze(-1).numpy() if model.use_biases else np.zeros(n_items)

    ranks = {"random (expected)": None, "popularity": np.zeros(len(rows)), "item mean rating": np.zeros(len(rows)),
             "two-tower": np.zeros(len(rows))}
    n_valid = np.zeros(len(rows))
    for day, counts, sums, launched in snaps.iter_days(np.unique(days)):
        sel = np.where(days == day)[0]
        valid = np.tile(launched, (len(sel), 1))
        for r, k in enumerate(sel):
            times, pos = by_author.get(inter["author_id"].iloc[rows[k]], (np.array([]), np.array([], dtype=int)))
            valid[r, pos[times < day].astype(int)] = False
        valid[np.arange(len(sel)), target[sel].astype(int)] = True
        n_valid[sel] = valid.sum(1)

        frame = item_frame_at(snaps.items, counts, sums, static, fs.mu, shrinkage)
        with torch.no_grad():
            v = model.item_tower(torch.from_numpy(item_tf.transform(frame))).numpy()
        model_scores = user_emb[sel] @ v.T + item_bias[None, :]
        tgt = target[sel].astype(int)
        ranks["popularity"][sel] = rank_of_target(np.tile(counts, (len(sel), 1)), tgt, valid)
        ranks["item mean rating"][sel] = rank_of_target(np.tile(frame["i_rating_mean"].to_numpy(), (len(sel), 1)), tgt, valid)
        ranks["two-tower"][sel] = rank_of_target(model_scores, tgt, valid)

    # random ranking: the target's rank is uniform on 1..m, so expectations are closed-form
    ranks.pop("random (expected)")
    out = {name: ranking_metrics(r, ks) for name, r in ranks.items()}
    out["random (expected)"] = _random_expectation(n_valid.astype(int), ks)
    out["_ranks"] = ranks
    out["_rows"] = rows
    out["_mean_candidates"] = float(n_valid.mean())
    return out


def _random_expectation(m: np.ndarray, ks) -> dict:
    """Expected MRR / HR@k / NDCG@k when the target lands uniformly among ``m`` candidates (per row)."""
    harmonic = np.cumsum(1.0 / np.arange(1, m.max() + 1))
    gain = np.cumsum(1.0 / np.log2(np.arange(1, m.max() + 1) + 1.0))
    out = {"mrr": float(np.mean(harmonic[m - 1] / m))}
    for k in ks:
        kk = np.minimum(k, m)
        out[f"hr@{k}"] = float(np.mean(kk / m))
        out[f"ndcg@{k}"] = float(np.mean(gain[kk - 1] / m))
    return out


def catalog_embeddings(fs, inter: pd.DataFrame, static: pd.DataFrame, model, shrinkage: float, day=None):
    """(product_ids, item embeddings) for the whole catalog as of ``day`` (default: after the last review)."""
    snaps = CatalogSnapshots(inter)
    day = inter["submission_time"].max() + pd.Timedelta(days=1) if day is None else pd.Timestamp(day)
    _, counts, sums, _ = next(snaps.iter_days([day]))
    frame = item_frame_at(snaps.items, counts, sums, static, fs.mu, shrinkage)
    with torch.no_grad():
        emb = model.cpu().eval().item_tower(torch.from_numpy(fs.artifacts["item_tf"].transform(frame))).numpy()
    return snaps.items, emb


# ==================================================================================================
# 3. Benchmark: baselines vs two-tower
#
# Baselines vs the two-tower on val/test, as one reusable call.
#
# In plain words: Runs every method (all baselines plus the neural network) on validation and test and
# collects the numbers into tables.
#
# Baseline hyper-parameters (shrinkage strengths) are chosen on **val only**;
# the test split is scored once per call, for every method.
# ==================================================================================================

def _best(candidates: dict, val_df, verbose: bool):
    """Try several settings and return the one with the lowest validation RMSE (the test set is never
    used to choose).
    """
    scored = {n: rmse(val_df["rating"], m.predict(val_df)) for n, m in candidates.items()}
    name = min(scored, key=scored.get)
    if verbose:
        print(f"  tuned on val: {name} (rmse {scored[name]:.4f})")
    return candidates[name]


def rating_predictions(fs, model, skip_knn: bool = False, verbose: bool = True) -> dict:
    """{'val': {method: preds}, 'test': {...}} for every baseline and the neural model."""
    inter = fs.meta[["author_id", "product_id", "submission_time"]].assign(rating=fs.y.astype("float64"))
    train = inter[fs.split == "train"]
    parts = {s: inter[fs.split == s] for s in ("val", "test")}
    preds = {s: {} for s in parts}

    def add(name, m):
        """Predict the val and test rows with one fitted baseline and store them under `name`."""
        for s, df in parts.items():
            preds[s][name] = m.predict(df)

    add("global mean", GlobalMean().fit(train))
    add("item mean", _best({f"k={k}": ItemMean(k).fit(train) for k in (1, 5, 10, 25, 100)}, parts["val"], verbose))
    add("user mean", _best({f"k={k}": UserMean(k).fit(train) for k in (1, 5, 10, 25, 100)}, parts["val"], verbose))
    add("user+item bias", _best(
        {f"lu={lu},li={li}": BiasBaseline(lu, li).fit(train) for lu in (5, 15, 40) for li in (5, 10, 25)},
        parts["val"], verbose))

    # as-of additive sees every split's strictly-earlier rows, like the neural features do
    grid = {(ku, ki): asof_additive(inter, fs.mu, ku, ki) for ku in (1, 5, 15) for ki in (5, 10, 25)}
    val_mask = fs.split == "val"
    best_k = min(grid, key=lambda k: rmse(fs.y[val_mask], grid[k][val_mask]))
    if verbose:
        print(f"  tuned on val: as-of additive k_user,k_item={best_k}")
    for s in parts:
        preds[s]["user+item as-of"] = grid[best_k][fs.split == s]

    if not skip_knn:
        add("item kNN (k=40)", _best(
            {f"sim_shrink={sh},den={d}": ItemKNN(40, sh, d).fit(train) for sh in (10, 50) for d in (0.3, 1.0)},
            parts["val"], verbose))

    for s in parts:
        preds[s]["two-tower (PyTorch)"] = predict(model, InteractionData(fs.part(s), "cpu"))
    return preds


def run_benchmark(cfg, fs, model, n_rank_sample: int = 20000, skip_knn: bool = False, verbose: bool = True) -> dict:
    """Returns {'rating': {split: DataFrame}, 'ranking': {split: {method: metrics}}}."""
    preds = rating_predictions(fs, model, skip_knn, verbose)
    rating = {
        s: rating_report(fs.y[fs.split == s], preds[s], fs.meta.loc[fs.split == s, "u_hist_count"].to_numpy())
        for s in preds
    }
    inter = fs.meta[["author_id", "product_id", "submission_time"]].assign(rating=fs.y.astype("float64"))
    static = build_item_static(pd.read_csv(cfg.data.product_info))
    ranking = {}
    for s in ("val", "test"):
        r = evaluate_ranking(fs, inter, static, model, s, threshold=cfg.eval.rating_threshold, ks=cfg.eval.top_k,
                             n_sample=n_rank_sample, shrinkage=cfg.features.item_shrinkage, seed=cfg.seed)
        ranking[s] = {k: v for k, v in r.items() if not k.startswith("_")}
        ranking[s]["_meta"] = {"n_targets": len(r["_rows"]), "mean_candidates": r["_mean_candidates"]}
    return {"rating": rating, "ranking": ranking}


def write_results(results: dict, out_dir) -> None:
    """Save the tables as results.json (for programs) and results.md (for people) in out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"rating": {s: df.to_dict(orient="index") for s, df in results["rating"].items()},
         "ranking": results["ranking"]}, indent=2))
    with open(out / "results.md", "w") as f:
        for s, df in results["rating"].items():
            f.write(f"### Rating prediction - {s}\n\n{df.sort_values('rmse').round(4).to_markdown()}\n\n")
        for s, r in results["ranking"].items():
            table = pd.DataFrame({k: v for k, v in r.items() if k != "_meta"}).T
            f.write(f"### Full-catalog ranking - {s} ({r['_meta']['n_targets']:,} liked interactions, "
                    f"~{r['_meta']['mean_candidates']:.0f} candidates each)\n\n{table.round(4).to_markdown()}\n\n")


# ==================================================================================================
# 4. Paired significance tests (A/B)
#
# Paired significance testing between two rating predictors on the same held-out rows.
#
# In plain words: Statistics for "is method B really better than method A on the same reviews?".
# Reviews by one user resemble each other, so instead of treating every row as independent it
# resamples whole users (a "bootstrap") to get honest uncertainty ranges.
#
# Reviews by one user are correlated, so row-level tests (paired t, Wilcoxon)
# overstate certainty. The primary evidence here is therefore a **user-clustered
# bootstrap**: whole users are resampled, which keeps their rows together. The
# row-level tests are reported alongside for reference.
#
# Convention: ``a`` is the reference (baseline), ``b`` the challenger. Every
# "delta" is metric(a) - metric(b), so a positive value means b is better.
# ==================================================================================================

def _arrays(y, pred_a, pred_b, groups):
    """Check the inputs are valid (same length, 1-D, at least 2 rows) and turn user ids into integer
    group codes.
    """
    y, pa, pb = (np.asarray(v, dtype="float64") for v in (y, pred_a, pred_b))
    if not (y.shape == pa.shape == pb.shape) or y.ndim != 1:
        raise ValueError("y, pred_a and pred_b must be 1-D arrays of the same length")
    if len(y) < 2:
        raise ValueError("need at least 2 paired instances")
    codes = np.unique(np.asarray(groups), return_inverse=True)[1] if groups is not None else np.arange(len(y))
    if len(codes) != len(y):
        raise ValueError("groups must have one entry per row")
    return y, pa, pb, codes


def cluster_bootstrap(y, pred_a, pred_b, groups=None, n_boot: int = 1000, seed: int = 0, ci: float = 0.95) -> dict:
    """Bootstrap delta-RMSE and delta-MAE (a minus b) by resampling whole groups (users)."""
    y, pa, pb, g = _arrays(y, pred_a, pred_b, groups)
    n_groups = g.max() + 1
    stats_by_group = {
        "n": np.bincount(g, minlength=n_groups).astype("float64"),
        "se_a": np.bincount(g, weights=(y - pa) ** 2, minlength=n_groups),
        "se_b": np.bincount(g, weights=(y - pb) ** 2, minlength=n_groups),
        "ae_a": np.bincount(g, weights=np.abs(y - pa), minlength=n_groups),
        "ae_b": np.bincount(g, weights=np.abs(y - pb), minlength=n_groups),
    }

    def deltas(w):
        """For one resample (w = how many times each user was drawn) compute baseline-minus-challenger
        RMSE and MAE.
        """
        n = w @ stats_by_group["n"]
        d_rmse = np.sqrt(w @ stats_by_group["se_a"] / n) - np.sqrt(w @ stats_by_group["se_b"] / n)
        d_mae = (w @ stats_by_group["ae_a"] - w @ stats_by_group["ae_b"]) / n
        return d_rmse, d_mae

    point_rmse, point_mae = deltas(np.ones(n_groups))
    rng = np.random.default_rng(seed)
    draws = np.array([deltas(np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups).astype("float64"))
                      for _ in range(n_boot)])
    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    out = {"n_rows": int(len(y)), "n_groups": int(n_groups)}
    for name, point, col in (("rmse", point_rmse, 0), ("mae", point_mae, 1)):
        d = draws[:, col]
        out[f"delta_{name}"] = float(point)
        out[f"delta_{name}_ci"] = [float(np.percentile(d, lo)), float(np.percentile(d, hi))]
        # two-sided bootstrap p: how often the resampled delta falls on the other side of zero
        out[f"delta_{name}_p"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1.0 / (n_boot + 1)))
    return out


def row_level_tests(y, pred_a, pred_b) -> dict:
    """Paired t-test on squared errors (RMSE's basis) and Wilcoxon signed-rank on absolute errors."""
    y, pa, pb, _ = _arrays(y, pred_a, pred_b, None)
    sq_a, sq_b = (y - pa) ** 2, (y - pb) ** 2
    ab_a, ab_b = np.abs(y - pa), np.abs(y - pb)
    t_p = 1.0 if np.all(sq_a == sq_b) else float(stats.ttest_rel(sq_a, sq_b).pvalue)
    w_p = 1.0 if np.all(ab_a == ab_b) else float(stats.wilcoxon(ab_a, ab_b).pvalue)
    return {"ttest_sq_error_p": t_p, "wilcoxon_abs_error_p": w_p}


def compare_methods(y, pred_a, pred_b, groups=None, n_boot: int = 1000, seed: int = 0) -> dict:
    """Everything for one (baseline a, challenger b) pair."""
    y_ = np.asarray(y, dtype="float64")
    rmse = lambda p: float(np.sqrt(np.mean((y_ - np.asarray(p, dtype="float64")) ** 2)))
    mae = lambda p: float(np.mean(np.abs(y_ - np.asarray(p, dtype="float64"))))
    result = {"rmse_a": rmse(pred_a), "rmse_b": rmse(pred_b), "mae_a": mae(pred_a), "mae_b": mae(pred_b)}
    result.update(cluster_bootstrap(y, pred_a, pred_b, groups, n_boot, seed))
    result.update(row_level_tests(y, pred_a, pred_b))
    return result


def holm_adjust(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls family-wise error across several comparisons)."""
    p = np.asarray(pvalues, dtype="float64")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


# ==================================================================================================
# 5. Nearest products by item embedding
#
# Nearest-neighbour lookup over item embeddings learned by the two-tower model.
#
# In plain words: Finds the products most similar to a given product by comparing the vectors the item
# network learned.
#
# Framework-agnostic: takes `prod_ids` and the embedding matrix `vm_all` explicitly
# (e.g. from catalog_embeddings in section 2 above), so it can be unit tested in isolation
# and is used by notebooks/two_tower_pytorch.ipynb.
# ==================================================================================================

def most_similar_items(query_prod_id, prod_ids, vm_all, top_k=5):
    """Find the top_k items most similar to query_prod_id by embedding distance.

    Parameters
    ----------
    query_prod_id : the product id to look up.
    prod_ids : ndarray of shape (n_items,), product ids aligned with the rows of vm_all.
    vm_all : ndarray of shape (n_items, embed_dim), item embeddings from the trained model.
    top_k : int, number of neighbours to return.

    Returns
    -------
    DataFrame with columns product_id and sq_distance, ordered by increasing distance,
    excluding the query item itself and any duplicate product ids.
    """
    try:
        q_idx = np.where(prod_ids == query_prod_id)[0][0]
    except IndexError:
        raise ValueError(f"Product ID '{query_prod_id}' not found!")

    q_vec = vm_all[q_idx]  # shape (embed_dim,)
    dists = (np.sum(vm_all**2, axis=1) +
             np.sum(q_vec**2) -
             2 * vm_all @ q_vec)

    # Get top_k closest items (excluding the query item itself)
    nearest = np.argsort(dists)
    nearest = nearest[nearest != q_idx]  # exclude self

    # ensure unique product_ids in result (just in case)
    seen = set()
    unique_nearest = []
    for idx in nearest:
        pid = prod_ids[idx]
        if pid not in seen:
            seen.add(pid)
            unique_nearest.append(idx)
        if len(unique_nearest) == top_k:
            break

    return pd.DataFrame({
        "product_id": prod_ids[unique_nearest],
        "sq_distance": dists[unique_nearest]
    })
