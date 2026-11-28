"""The PyTorch two-tower network, its data loader, the training loop and predict().

In plain words: Step 3 of the pipeline. Everything PyTorch lives here: the network architecture, the
dataset that batches feature arrays, the training loop with early stopping, and predict(),
which produces rating predictions for any split (used for val/test scoring).

Contents (in order):
  1. Seeding and device
  2. Architecture: the two-tower network
  3. Dataset / batching
  4. Training loop and predict()
"""
import copy
import numpy as np
import random
import torch
from dataclasses import dataclass, field
from torch import nn
from torch.utils.data import Dataset

from src.pipeline import FeatureSet


# ==================================================================================================
# 1. Seeding and device
#
# Seeding and device selection, so every run is reproducible.
#
# In plain words: Two small helpers: make random numbers repeatable, and pick the device (CPU or GPU)
# to compute on.
# ==================================================================================================

def set_seed(seed: int) -> None:
    """Fix every random number generator so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str = "auto") -> torch.device:
    """Choose where to compute. "auto" picks an NVIDIA GPU, else the Apple GPU (mps), else the CPU.
    """
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ==================================================================================================
# 2. Architecture: the two-tower network
#
# Two-tower rating model with a bias head.
#
# In plain words: The neural network itself: one small network for users, one for products, and a
# score made from how well their outputs match.
#
#     y_hat = mu + b_user + b_item + <tower_u(x_user), tower_i(x_item)>
#
# ``mu`` is the train mean rating. The biases are looked up by id; slot 0 is the
# cold slot (user/item unseen in train) and is pinned to zero via
# ``padding_idx``, so an unseen id contributes exactly 0 and the prediction
# falls back to content features alone. No target rescaling and no cosine
# squashing: the output lives on the 1-5 rating scale directly.
# ==================================================================================================

def _mlp(n_in: int, hidden: list[int], n_out: int, dropout: float) -> nn.Sequential:
    """Build a small neural network: linear layers with ReLU and dropout that turn n_in numbers into
    n_out numbers.
    """
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    last = nn.Linear(prev, n_out)
    nn.init.normal_(last.weight, std=0.02)  # start with a near-zero interaction term
    nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class TwoTower(nn.Module):
    """Predicts a rating as: overall average + user offset + product offset + how well the user vector
    matches the product vector. Each vector comes from its own "tower" (a small network).
    """
    def __init__(
        self,
        n_user_features: int,
        n_item_features: int,
        n_users: int,
        n_items: int,
        mu: float,
        embed_dim: int = 32,
        hidden: tuple = (256, 128),
        dropout: float = 0.1,
        use_biases: bool = True,
    ):
        """Build the two towers and the offset lookup tables. n_users / n_items count the known ids
        plus slot 0 for "unknown"; mu is the training average rating.
        """
        super().__init__()
        self.init_args = dict(
            n_user_features=n_user_features, n_item_features=n_item_features,
            n_users=n_users, n_items=n_items, mu=float(mu), embed_dim=embed_dim,
            hidden=list(hidden), dropout=dropout, use_biases=use_biases,
        )
        self.mu = float(mu)
        self.use_biases = use_biases
        self.user_tower = _mlp(n_user_features, list(hidden), embed_dim, dropout)
        self.item_tower = _mlp(n_item_features, list(hidden), embed_dim, dropout)
        if use_biases:
            self.user_bias = nn.Embedding(n_users, 1, padding_idx=0)
            self.item_bias = nn.Embedding(n_items, 1, padding_idx=0)
            nn.init.zeros_(self.user_bias.weight)
            nn.init.zeros_(self.item_bias.weight)

    def biases(self, user_idx: torch.Tensor, item_idx: torch.Tensor):
        """Look up the learned offset of each user and product (always 0 for slot 0, i.e. unknown ids).
        """
        return self.user_bias(user_idx).squeeze(-1), self.item_bias(item_idx).squeeze(-1)

    def forward(self, x_user, x_item, user_idx, item_idx) -> torch.Tensor:
        """Predict ratings for a batch of (user, product) pairs."""
        score = (self.user_tower(x_user) * self.item_tower(x_item)).sum(dim=-1)
        out = self.mu + score
        if self.use_biases:
            b_u, b_i = self.biases(user_idx, item_idx)
            out = out + b_u + b_i
        return out


def save_model(model: TwoTower, path) -> None:
    """Save the model's settings and learned weights to one file."""
    torch.save({"init_args": model.init_args, "state_dict": model.state_dict()}, path)


def load_model(path, map_location="cpu") -> TwoTower:
    """Rebuild a model from a saved file and put it in evaluation mode."""
    blob = torch.load(path, map_location=map_location, weights_only=True)
    model = TwoTower(**blob["init_args"])
    model.load_state_dict(blob["state_dict"])
    return model.eval()


# ==================================================================================================
# 3. Dataset / batching
#
# In-memory torch dataset over a FeatureSet split, with fast tensor batching.
#
# In plain words: Holds one split's arrays as PyTorch tensors and hands them to the training loop in
# batches.
# ==================================================================================================

class InteractionData(Dataset):
    """One split of a FeatureSet as tensors. ``batches`` slices tensors directly
    (no per-row Python), which is much faster than a DataLoader for dense data."""

    def __init__(self, part: dict, device: torch.device | str = "cpu"):
        """Convert one split's arrays to tensors and move them to the chosen device."""
        self.device = torch.device(device)
        self.X_user = torch.from_numpy(np.ascontiguousarray(part["X_user"])).to(self.device)
        self.X_item = torch.from_numpy(np.ascontiguousarray(part["X_item"])).to(self.device)
        self.user_idx = torch.from_numpy(part["user_idx"]).to(self.device)
        self.item_idx = torch.from_numpy(part["item_idx"]).to(self.device)
        self.y = torch.from_numpy(part["y"]).to(self.device)

    def __len__(self) -> int:
        """Number of reviews in this split."""
        return len(self.y)

    def __getitem__(self, i):
        """Return the user features, item features, ids and true rating for row(s) i."""
        return self.X_user[i], self.X_item[i], self.user_idx[i], self.item_idx[i], self.y[i]

    def batches(self, batch_size: int, shuffle: bool = False, generator: torch.Generator | None = None):
        """Yield the data in chunks of `batch_size` (shuffled for training, in order for evaluation).
        """
        n = len(self)
        order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
        order = order.to(self.device)
        for start in range(0, n, batch_size):
            yield self[order[start : start + batch_size]]


# ==================================================================================================
# 4. Training loop and predict()
#
# Training loop: AdamW, MSE/Huber + bias shrinkage, id dropout, val-based early stopping.
#
# In plain words: The training loop: show the network batches of reviews, adjust it to reduce error,
# and stop when validation error stops improving.
# ==================================================================================================

RATING_MIN, RATING_MAX = 1.0, 5.0


@dataclass
class TrainResult:
    """What training returns: the best model, the per-epoch history, and which epoch was best."""
    model: TwoTower
    history: list = field(default_factory=list)
    best_epoch: int = -1
    best_val_rmse: float = float("inf")


def build_model(cfg, fs: FeatureSet) -> TwoTower:
    """Create an untrained TwoTower sized to the features and id lists in `fs`, using the settings in
    `cfg`.
    """
    art = fs.artifacts
    return TwoTower(
        n_user_features=fs.X_user.shape[1],
        n_item_features=fs.X_item.shape[1],
        n_users=len(art["user_vocab"]),
        n_items=len(art["item_vocab"]),
        mu=fs.mu,
        embed_dim=cfg.model.embed_dim,
        hidden=cfg.model.hidden,
        dropout=cfg.model.dropout,
        use_biases=cfg.model.use_biases,
    )


@torch.no_grad()
def predict(model: TwoTower, data: InteractionData, batch_size: int = 16384, clip: bool = True) -> np.ndarray:
    """Predict ratings for every row in `data` (clipped to 1-5 by default)."""
    model.eval()
    dev = next(model.parameters()).device  # the data may live on a different device than the model
    out = [model(xu.to(dev), xi.to(dev), ui.to(dev), ii.to(dev)) for xu, xi, ui, ii, _ in data.batches(batch_size)]
    pred = torch.cat(out)
    if clip:
        pred = pred.clamp(RATING_MIN, RATING_MAX)
    return pred.cpu().numpy()


@torch.no_grad()
def evaluate_split(model: TwoTower, data: InteractionData) -> dict:
    """RMSE and MAE of the model on one split."""
    pred = torch.from_numpy(predict(model, data)).to(data.device)
    err = pred - data.y
    return {"rmse": float(err.pow(2).mean().sqrt()), "mae": float(err.abs().mean())}


def apply_id_dropout(idx: torch.Tensor, p: float) -> torch.Tensor:
    """Randomly send ids to the cold slot 0, so the model also learns to predict without id biases."""
    if p <= 0:
        return idx
    return torch.where(torch.rand(idx.shape, device=idx.device) < p, torch.zeros_like(idx), idx)


def train_model(fs: FeatureSet, cfg, device=None, verbose: bool = True) -> TrainResult:
    """Train with early stopping: after each epoch measure validation error, keep the best weights, and
    stop after `patience` epochs without improvement.
    """
    set_seed(cfg.seed)
    device = resolve_device(cfg.train.device) if device is None else torch.device(device)
    tc = cfg.train

    train = InteractionData(fs.part("train"), device)
    val = InteractionData(fs.part("val"), device)
    model = build_model(cfg, fs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    loss_fn = nn.MSELoss() if tc.loss == "mse" else nn.HuberLoss(delta=1.0)

    # Koren-style shrinkage: lambda * b^2 per id, spread over that id's train rows,
    # so ids with few ratings are pulled hard toward 0 and popular ones barely move.
    n_user_rows = torch.bincount(train.user_idx, minlength=model.init_args["n_users"]).clamp(min=1).float()
    n_item_rows = torch.bincount(train.item_idx, minlength=model.init_args["n_items"]).clamp(min=1).float()

    gen = torch.Generator().manual_seed(cfg.seed)
    result = TrainResult(model=model)
    best_state, bad_epochs = None, 0

    for epoch in range(1, tc.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for xu, xi, ui, ii, y in train.batches(tc.batch_size, shuffle=True, generator=gen):
            ui_in = apply_id_dropout(ui, cfg.model.id_dropout)
            ii_in = apply_id_dropout(ii, cfg.model.id_dropout)
            pred = model(xu, xi, ui_in, ii_in)
            loss = loss_fn(pred, y)
            if model.use_biases:
                b_u, b_i = model.biases(ui_in, ii_in)
                reg = (b_u.pow(2) / n_user_rows[ui_in] + b_i.pow(2) / n_item_rows[ii_in]).mean()
                loss = loss + tc.bias_reg * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(y)
            seen += len(y)

        val_metrics = evaluate_split(model, val)
        row = {"epoch": epoch, "train_loss": total / seen, "val_rmse": val_metrics["rmse"], "val_mae": val_metrics["mae"]}
        result.history.append(row)
        if verbose:
            print(f"epoch {epoch:2d}  train_loss {row['train_loss']:.4f}  val_rmse {row['val_rmse']:.4f}  val_mae {row['val_mae']:.4f}")

        if val_metrics["rmse"] < result.best_val_rmse - 1e-5:
            result.best_val_rmse, result.best_epoch = val_metrics["rmse"], epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= tc.patience:
                if verbose:
                    print(f"early stop at epoch {epoch} (best {result.best_epoch}, val_rmse {result.best_val_rmse:.4f})")
                break

    model.load_state_dict(best_state)
    result.model = model.eval()
    return result
