"""Li et al. DES-IDAC DeepFM model and fold-specific preprocessing."""
import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import CONFIGS, read_json, save_json


class Preprocessor:
    def __init__(self, variant="paper_adapted"):
        self.variant = variant

    def fit(self, frame, raw, original_basis):
        self.basis = {}
        for role, kind in [('solvent', 'ILs and DESs'), ('solute', 'Solutes')]:
            original = original_basis[role]
            extra = sorted(set(np.flatnonzero(raw[role].any(0)).tolist()) - set(original))
            self.basis[role] = original + extra
        cats = self.categorical(frame, raw)
        self.vocab = [{str(v): i + 1 for i, v in enumerate(sorted(set(col)))} for col in cats.T]
        self.dense_indices = list(range(13)) if self.variant != 'no_abraham' else [0, 1, 2, 8, 9, 10, 11]
        x = raw['dense'][:, self.dense_indices]
        self.median = np.nanmedian(x, axis=0)
        if not np.isfinite(self.median).all():
            raise ValueError('A dense feature has no observed training values.')
        x = np.where(np.isnan(x), self.median, x)
        self.minimum = x.min(0)
        self.scale = x.max(0) - x.min(0)
        self.scale[self.scale == 0] = 1.
        return self

    def categorical(self, frame, raw):
        columns = []
        if self.variant != 'no_identity':
            columns.extend([frame.recipe.to_numpy(str), frame.solute.to_numpy(str)])
        for role in ['solvent', 'solute']:
            for j in self.basis[role]:
                columns.append(np.array([format(float(v), '.6f') for v in raw[role][:, j]]))
        return np.column_stack(columns)

    def transform(self, frame, raw):
        cats = self.categorical(frame, raw)
        sparse = np.column_stack([[vocab.get(v, 0) for v in col] for col, vocab in zip(cats.T, self.vocab)])
        dense = raw['dense'][:, self.dense_indices]
        dense = (np.where(np.isnan(dense), self.median, dense) - self.minimum) / self.scale
        if not np.isfinite(dense).all():
            raise ValueError('Nonfinite processed features.')
        return sparse.astype(np.int64), dense.astype(np.float32)

    def state(self):
        return dict(variant=self.variant, basis=self.basis, vocab=self.vocab, dense_indices=self.dense_indices,
                    median=self.median.tolist(), minimum=self.minimum.tolist(), scale=self.scale.tolist())


def glorot_normal(weight):
    # Keras GlorotNormal uses variance-corrected truncated normal (not plain normal).
    fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(weight)
    std = math.sqrt(2. / (fan_in + fan_out)) / .8796256610342398
    nn.init.trunc_normal_(weight, mean=0., std=std, a=-2 * std, b=2 * std)


class DeepFM(nn.Module):
    def __init__(self, vocab_sizes, dense_dim):
        super().__init__()
        self.register_buffer('offsets', torch.tensor([0] + list(np.cumsum(vocab_sizes)[:-1]), dtype=torch.long))
        self.embedding = nn.Embedding(sum(vocab_sizes), 5)
        self.linear_sparse = nn.Embedding(sum(vocab_sizes), 1)
        self.linear_dense = nn.Linear(dense_dim, 1, bias=False)
        self.global_bias = nn.Parameter(torch.zeros(1))
        self.dnn = nn.Sequential(nn.Linear(len(vocab_sizes) * 5 + dense_dim, 512), nn.ReLU(),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, 1, bias=False))
        nn.init.normal_(self.embedding.weight, std=.0001)
        nn.init.zeros_(self.linear_sparse.weight)
        for layer in [self.linear_dense, *self.dnn]:
            if isinstance(layer, nn.Linear):
                glorot_normal(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.embedding.weight[self.offsets] = 0.

    @staticmethod
    def fm(embedding):
        return .5 * (embedding.sum(1).square() - embedding.square().sum(1)).sum(1, keepdim=True)

    def forward(self, sparse, dense):
        indexes = sparse + self.offsets
        mask = sparse.ne(0).unsqueeze(-1)
        embeddings = self.embedding(indexes) * mask
        linear = (self.linear_sparse(indexes) * mask).sum(1) + self.linear_dense(dense)
        dnn = self.dnn(torch.cat([embeddings.flatten(1), dense], dim=1))
        return (linear + self.fm(embeddings) + dnn + self.global_bias).squeeze(-1)

    def regularization(self, coefficient=1e-5):
        # Explicit DeepCTR linear/embedding L2; no DNN penalty or bias penalty.
        return coefficient * (self.embedding.weight.square().sum() + self.linear_sparse.weight.square().sum()
                       + self.linear_dense.weight.square().sum())


def inputs(frame, features):
    locations = pd.Index(features["sample_id"]).get_indexer(frame.sample_id)
    if (locations < 0).any():
        raise KeyError("DeepFM descriptors are missing for one or more sample IDs")
    meta = pd.DataFrame({key: [features[key][i] for i in locations] for key in ("recipe", "solute")})
    raw = {name: features[key][locations].numpy() for name, key in
           [("solvent", "solvent"), ("solute", "solute_counts"), ("dense", "dense")]}
    return meta, raw


def load_features(path):
    if path is None:
        raise ValueError("DeepFM requires --features with the molecular descriptor tensors")
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def predict(frame, checkpoint, features, device):
    from .common import prediction_frame
    meta, raw = inputs(frame, load_features(features))
    state = read_json(checkpoint / "preprocessing.json")
    prep = Preprocessor(state["variant"])
    for name, value in state.items():
        setattr(prep, name, np.asarray(value) if name in ("scale", "minimum", "median") else value)
    model = DeepFM([len(v) + 1 for v in prep.vocab], len(prep.dense_indices)).to(device)
    model.load_state_dict(torch.load(checkpoint / "best_model.pt", map_location=device, weights_only=True))
    model.eval()
    sparse, dense = (torch.from_numpy(a).to(device) for a in prep.transform(meta, raw))
    values = torch.cat([model(x, y) for x, y in zip(sparse.split(256), dense.split(256))])
    return prediction_frame(frame, values.cpu().numpy())


def fit(frames, config, out, device, features):
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    features = load_features(features)
    ordered_ids = pd.Index(features["sample_id"])
    for split, frame in frames.items():
        if not frame.sample_id.isin(ordered_ids).all():
            raise KeyError(f"Missing DeepFM descriptors for {split} sample IDs")
        order = ordered_ids[ordered_ids.isin(frame.sample_id)]
        frames[split] = frame.set_index("sample_id", drop=False).loc[order].reset_index(drop=True)
    raw_inputs = {s: inputs(f, features) for s, f in frames.items()}
    prep = Preprocessor().fit(*raw_inputs["train"], read_json(CONFIGS / "deepfm_fragment_basis.json"))
    tensors = {}
    for s, frame in frames.items():
        sparse, dense = prep.transform(*raw_inputs[s])
        tensors[s] = (torch.from_numpy(sparse).to(device), torch.from_numpy(dense).to(device),
                      torch.tensor(frame.ln_gamma.to_numpy(), dtype=torch.float32, device=device))
    model = DeepFM([len(v) + 1 for v in prep.vocab], len(prep.dense_indices)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"], eps=1e-7)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "preprocessing.json", prep.state())
    best_loss = float("inf")
    train_x, train_d, train_y = tensors["train"]
    val_x, val_d, val_y = tensors["val"]
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        for ix in torch.randperm(len(train_y), device=device).split(config["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = (model(train_x[ix], train_d[ix]) - train_y[ix]).square().mean() + model.regularization(config["l2"])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(val_x, val_d)
            val_loss = float((pred - val_y).square().mean() + model.regularization(config["l2"]))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            score = float(np.abs(pred.cpu().numpy() - frames["val"].ln_gamma.to_numpy()).mean())
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "best_model.pt")
        if epoch - best_epoch >= config["patience"]:
            break
    return {"best_epoch": best_epoch, "score": score, "metric": "val_idac_mae"}
