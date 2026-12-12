"""Fixed-budget HANNA training on activity and tie-line observations."""
import math

import numpy as np
import torch

from .hanna_loss import begin_batch, lipschitz_product, loss_sums


def epoch(model, groups, recipe, device, number, optimizer=None, scheduler=None, *, observe=None):
    training = optimizer is not None
    lengths = [len(ids) for _, ids, _ in groups]
    n = sum(lengths)
    order = np.arange(n)
    if training:
        np.random.default_rng(recipe["seed"] + number).shuffle(order)
    totals = dict(data_sum=0., gibbs_sum=0., idac_abs_sum=0., risk_sum=0.)
    offsets = np.cumsum([0, *lengths])
    for start in range(0, n, recipe["batch_size"]):
        rows = order[start:start + recipe["batch_size"]]
        begin_batch(model, training)
        if training:
            optimizer.zero_grad(set_to_none=True)
        for group, (task, ids, tensors) in enumerate(groups):
            local = rows[(rows >= offsets[group]) & (rows < offsets[group + 1])] - offsets[group]
            # The grid solver uses bounded memory. All slices accumulate into one optimizer update.
            chunk = recipe["microbatch_size"] if task == "tieline_equilibrium" else len(rows)
            for i in range(0, len(local), chunk):
                ix = local[i:i + chunk]
                indices = torch.from_numpy(ix)
                batch = {k: v.index_select(0, indices).to(device) for k, v in tensors.items()}
                batch.update(task_type=task, sample_id=[ids[j] for j in ix])
                scaled, encoded = batch.pop("temperature"), batch.pop("embeddings")
                sums = loss_sums(model, batch, scaled, encoded, recipe, training, observe=observe)
                if training:
                    ((sums["data_sum"] + recipe["w_gibbs"] * sums["gibbs_sum"]) / len(rows)).backward()
                for key in totals:
                    totals[key] += float(sums[key].detach())
        if training:
            (recipe["w_lips"] * lipschitz_product(model) / len(rows)).backward()
            if not all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()):
                raise FloatingPointError(f"Nonfinite parameter gradient at epoch {number}, batch {start}")
            optimizer.step()
            scheduler.step()
    if not all(math.isfinite(v) for v in totals.values()):
        raise FloatingPointError(f"Nonfinite validation or training sums at epoch {number}: {totals}")
    n_idac = sum(length for (task, _, _), length in zip(groups, lengths) if task == "activity_coefficient")
    scores = {"weighted_data_loss": totals["data_sum"] / n, "val_idac_mae": totals["idac_abs_sum"] / n_idac,
              "n_idac": n_idac, "n_lle": n - n_idac}
    if n > n_idac:
        scores["val_prediction_endpoint_risk"] = totals["risk_sum"] / (n - n_idac)
    return scores


def fit(partitions, recipe, out, device, init, embeddings, encoder, scalers, scale_frames):
    from .common import CONFIGS, read_json, save_json
    from .hanna import groups, molecular_embeddings, fit_scalers
    from Model.hanna import HANNA_Multicomponent

    frames = [f for partition in partitions.values() for f in partition]
    raw, mapping = molecular_embeddings(frames + scale_frames, embeddings, encoder, device)
    if init is not None:
        scales = read_json(init / "scalers.json")
    elif scalers is not None:
        scales = read_json(scalers)
    else:
        scales = fit_scalers(scale_frames, raw, mapping)
    samples = {p: [g for frame in parts for g in groups(frame, raw, scales)] for p, parts in partitions.items()}
    torch.manual_seed(recipe["seed"])
    np.random.seed(recipe["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = HANNA_Multicomponent(**read_json(CONFIGS / "hanna_model.json")).to(device)
    if init is not None:
        model.load_state_dict(torch.load(init / "best_model.pt", map_location=device, weights_only=True))
    n = sum(len(ids) for _, ids, _ in samples["train"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["max_lr"], weight_decay=recipe["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=recipe["max_lr"], epochs=recipe["epochs"],
                                                     steps_per_epoch=math.ceil(n / recipe["batch_size"]))
    if not 1 <= recipe["min_selection_epoch"] <= recipe["epochs"]:
        raise ValueError("min_selection_epoch must lie in the training epoch range")
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "scalers.json", scales)
    best = float("inf")
    for number in range(1, recipe["epochs"] + 1):
        epoch(model, samples["train"], recipe, device, number, optimizer, scheduler)
        scores = epoch(model, samples["val"], recipe, device, number)
        if number >= recipe["min_selection_epoch"] and scores["weighted_data_loss"] < best:
            best, best_epoch = scores["weighted_data_loss"], number
            best_scores = scores
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "best_model.pt")
        print(f"Epoch {number} validation weighted data loss {scores['weighted_data_loss']:.8g}", flush=True)
    return {"best_epoch": best_epoch, "score": best, "metric": "weighted_data_loss", "validation": best_scores}
