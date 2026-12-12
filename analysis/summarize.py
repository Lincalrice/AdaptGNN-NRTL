"""Summarize held-out IDAC and tie-line predictions and plot cumulative endpoint coverage."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def prediction_file(folder, task):
    path = folder / f"{task}_predictions.csv"
    return path if path.is_file() else None


def metrics(activity, tielines):
    target = activity.target_ln_gamma.to_numpy(dtype=float)
    diff = activity.pred_ln_gamma.to_numpy(dtype=float) - target
    if not np.isfinite(diff).all():
        raise ValueError("Non-finite IDAC target or prediction")
    variation = np.square(target - target.mean()).sum()
    row = dict(idac_count=len(target), idac_mae=np.abs(diff).mean(),
               idac_rmse=np.sqrt(np.square(diff).mean()),
               idac_r2=1 - np.square(diff).sum() / variation if variation else np.nan)
    if tielines is not None:
        supported = tielines.polished_phase_split_supported
        if not supported.isin([True, False]).all():
            raise ValueError("Expected a boolean phase-split status for every tie line")
        rmsd = tielines.get("polished_endpoint_rmsd_percent", pd.Series(np.nan, index=tielines.index)) / 100
        valid = rmsd[supported]
        if not np.isfinite(valid).all():
            raise ValueError("Missing endpoint RMSD for an accepted phase split")
        row.update(tieline_count=len(tielines), valid_splits=int(supported.sum()),
                   valid_split_pct=100 * supported.mean(), mean_valid_rmsd=valid.mean())
        for cut in (0.025, 0.05, 0.10):
            row[f"H({cut:.3f})_pct"] = 100 * (valid <= cut).sum() / len(tielines)
    return row


def load_rows(folder):
    act_path = prediction_file(folder, "activity")
    activity = pd.read_csv(act_path, usecols=["target_ln_gamma", "pred_ln_gamma"])
    tie_path = prediction_file(folder, "tieline")
    tielines = None
    if tie_path is not None:
        tielines = pd.read_csv(tie_path, usecols=lambda k: k in
                               ("polished_phase_split_supported", "polished_endpoint_rmsd_percent"))
    return activity, tielines


def summarize(root, out, fold=None):
    out.mkdir(parents=True, exist_ok=True)
    scores, curves = [], []
    folders = sorted({path.parent for path in root.glob("*/*/*/*/fold_*/activity_predictions.csv")})
    if not folders:
        raise ValueError("Expected DOMAIN/MODEL/STAGE/PROTOCOL/fold_XX/activity_predictions.csv")
    protocols = sorted({f.parent for f in folders})
    for protocol in protocols:
        keys = dict(zip(("domain", "model", "stage", "protocol"), protocol.relative_to(root).parts))
        selected = [f for f in folders if f.parent == protocol and (fold is None or f.name == fold)]
        if not selected:
            continue
        if fold is None and [f.name for f in selected] != [f"fold_{i:02d}" for i in range(10)]:
            raise ValueError(f"Incomplete ten-fold series under {protocol}. Select a single fold with --fold.")
        activities, lines = [], []
        for folder in selected:
            activity, tielines = load_rows(folder)
            activities.append(activity)
            if tielines is not None:
                lines.append(tielines)
            scores.append(dict(**keys, fold=folder.name, **metrics(activity, tielines)))
        if lines and len(lines) != len(activities):
            raise ValueError(f"Missing tie-line file for one or more folds under {protocol}")
        combined = pd.concat(lines, ignore_index=True) if lines else None
        if fold is None:
            scores.append(dict(**keys, fold="pooled", **metrics(pd.concat(activities), combined)))
        if combined is not None:
            cutoffs = np.linspace(0, 0.25, 251)
            rmsd = combined.get("polished_endpoint_rmsd_percent", pd.Series(np.nan, index=combined.index))
            valid_rmsd = np.sort(rmsd[combined.polished_phase_split_supported].to_numpy() / 100)
            coverage = 100 * np.searchsorted(valid_rmsd, cutoffs, side="right") / len(combined)
            curves.append(pd.DataFrame(dict(**keys, threshold=cutoffs, coverage_pct=coverage)))
    if not scores:
        raise ValueError(f"No predictions found for {fold}")
    pd.DataFrame(scores).to_csv(out / "metrics.csv", index=False)
    if curves:
        curve_table = pd.concat(curves, ignore_index=True)
        curve_table.to_csv(out / "endpoint_coverage.csv", index=False)
        for domain, domain_rows in curve_table.groupby("domain"):
            protocols = list(domain_rows.protocol.unique())
            fig, axes = plt.subplots(1, len(protocols), figsize=(4.1 * len(protocols), 3.4),
                                     squeeze=False, sharey=True, layout="constrained")
            for ax, protocol in zip(axes.flat, protocols):
                panel = domain_rows.loc[domain_rows.protocol.eq(protocol)]
                for (model, stage), line in panel.groupby(["model", "stage"]):
                    ax.plot(line.threshold, line.coverage_pct, label=f"{model} ({stage})")
                ax.set(xlim=(0, .25), ylim=(0, 100), title=protocol.replace("_", " "),
                       xlabel="Endpoint RMSD threshold (mole fraction)")
                ax.legend(frameon=False, fontsize=8)
            axes[0, 0].set_ylabel("Coverage of all test tie lines (%)")
            fig.savefig(out / f"{domain}_endpoint_coverage.pdf")
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", help="Summarize a single fold, e.g. fold_00")
    args = parser.parse_args()
    summarize(args.predictions, args.out, args.fold)

