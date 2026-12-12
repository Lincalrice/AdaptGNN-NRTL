"""Compare IDAC models on the same held-out observations in each fold."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

try:
    from analysis.summarize import prediction_file, metrics
except ImportError:
    from summarize import prediction_file, metrics


def discover_folds(root, domain, protocol, series):
    fold_sets = []
    for name in series:
        base = root / domain / name / protocol
        if not base.is_dir():
            raise FileNotFoundError(f"Prediction directory not found: {base}")
        fold_sets.append({p.name for p in base.glob("fold_*") if p.is_dir() and prediction_file(p, "activity")})
    folds = sorted(set.intersection(*fold_sets)) if fold_sets else []
    if not folds:
        raise FileNotFoundError(f"No common fold directories with activity_predictions.csv under {root / domain}")
    return folds


def compare(root, domain, protocol, series, out, folds=None):
    frames = {name: [] for name in series}
    rows = []
    selected_folds = folds or discover_folds(root, domain, protocol, series)
    for fold in selected_folds:
        data = {}
        for name in series:
            folder = root / domain / name / protocol / fold
            file = prediction_file(folder, "activity")
            if file is None:
                raise FileNotFoundError(f"No IDAC prediction table under {folder}")
            frame = pd.read_csv(file, usecols=["sample_id", "target_ln_gamma", "pred_ln_gamma"])
            if not frame.sample_id.is_unique:
                raise ValueError(f"Duplicate sample IDs in {file}")
            data[name] = frame.set_index("sample_id")
        ids = data[series[0]].index
        for frame in data.values():
            ids = ids.intersection(frame.index, sort=False)
        if ids.empty:
            raise ValueError(f"No common test records in {fold}")
        targets = data[series[0]].loc[ids, "target_ln_gamma"]
        for name, frame in data.items():
            matched = frame.loc[ids]
            if not np.allclose(matched.target_ln_gamma, targets, rtol=2e-6, atol=2e-6):
                raise ValueError(f"Mismatched target_ln_gamma values in {fold} for {name}")
            rows.append(dict(series=name, fold=fold, **metrics(matched, None)))
            frames[name].append(matched)
    pooled_frames = {name: pd.concat(parts) for name, parts in frames.items()}
    for name, frame in pooled_frames.items():
        rows.append(dict(series=name, fold="pooled", **metrics(frame, None)))
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "matched_idac.csv", index=False)
    pooled = table.loc[table.fold.eq("pooled")]
    fig, ax = plt.subplots(figsize=(5.4, 3.2), layout="constrained")
    ax.barh(pooled.series, pooled.idac_mae)
    ax.set_xlabel("MAE in ln γ∞")
    ax.set_title(f"{domain} · {protocol.replace('_', ' ')} · {pooled.idac_count.iloc[0]:,} shared test records")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "matched_idac_mae.pdf")
    plt.close(fig)

    limits = (min(f.min().min() for f in pooled_frames.values()),
              max(f.max().max() for f in pooled_frames.values()))
    fig, axes = plt.subplots(1, len(series), squeeze=False, sharex=True, sharey=True,
                             figsize=(3.4 * len(series) + 0.8, 3.6), layout="constrained")
    grids = []
    for ax, (name, frame) in zip(axes.flat, pooled_frames.items()):
        grids.append(ax.hexbin(frame.target_ln_gamma, frame.pred_ln_gamma, gridsize=55,
                               extent=(*limits, *limits), mincnt=1, cmap="viridis"))
        ax.plot(limits, limits, color="0.35", lw=0.7, ls="--")
        ax.set(title=name, xlabel="Experimental ln γ∞", xlim=limits, ylim=limits, aspect="equal")
    norm = LogNorm(vmin=1, vmax=max(grid.get_array().max() for grid in grids))
    for grid in grids:
        grid.set_norm(norm)
    axes[0, 0].set_ylabel("Predicted ln γ∞")
    fig.colorbar(grids[0], ax=list(axes.flat), label="Records per hexagon", shrink=0.8)
    fig.savefig(out / "matched_idac_parity.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--series", nargs="+", required=True, help="Model/stage names, e.g. Rittig/IDAC")
    parser.add_argument("--folds", nargs="+", help="Optional subset of fold names, e.g. fold_00")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    compare(options.predictions, options.domain, options.protocol, options.series, options.out, options.folds)

