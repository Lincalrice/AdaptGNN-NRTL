# AdaptGNN-NRTL

AdaptGNN-NRTL predicts temperature-dependent NRTL interaction parameters directly from molecular and ionic graphs. A single thermodynamic parameter head unifies infinite-dilution activity coefficient (IDAC) prediction and liquid–liquid equilibrium (LLE) tie-line calculation across ionic liquid (IL) and deep eutectic solvent (DES) systems. This repository provides the model implementation, thermodynamic flash and equilibrium solvers, curated IL and DES datasets, fixed 10-fold splits, training and inference entry points, baseline comparisons, ablation workflows, hyperparameter search grids, and evaluation scripts.

## Scientific scope

AdaptGNN-NRTL models multicomponent mixtures of neutral species, ionic liquids (cation–anion pairs), and deep eutectic solvents (stoichiometric HBA–HBD mixtures) across temperature. The IL and DES models use separate datasets, cross-validation folds, and checkpoints. The repository supports:

- two-stage training: IDAC pretraining followed by joint IDAC + LLE fine-tuning;
- IDAC and binary/ternary LLE tie-line prediction on held-out observations (`random`), held-out chemical systems (`system_cold`), and held-out molecular species (`component_cold`);
- inference on custom or unlabeled datasets with automated featurization and split generation;
- comparison against Rittig GNN (IL IDAC), DeepFM (DES IDAC), and Multicomponent HANNA (IL IDAC and joint) baselines;
- Adapt component-fusion architecture ablations and xTB electronic-feature ablations (`--xtb-off`);
- validation-fold hyperparameter grid search across AdaptGNN-NRTL and all baselines.

## Model architecture

The model maps molecular graphs and operating temperature to pairwise NRTL parameters in four stages:

1. **Molecular and ionic graph encoding**: family-shared graph encoders (`GINEConv` + `GATv2Conv` with structural positional encoding and attention pooling) encode neutral molecules, IL ions, and DES constituents, fused with masked xTB electronic descriptors via vector-gated residual adapters (`Model/nrtl.py`, `Model/encoders.py`, `Model/electronic.py`).
2. **Role-adapted component fusion**: ionic-liquid cation and anion embeddings are combined through a learned ionic-pair adapter, while DES hydrogen-bond acceptor (HBA) and donor (HBD) embeddings are combined with stoichiometric molar-ratio encoding and ratio-gated interaction layers.
3. **Temperature-dependent NRTL parameter head**: directed and symmetric pair trunks predict bounded NRTL interaction coefficients (`aspen_A`, `aspen_B`, and `alpha_C`), giving $\tau_{ij}(T) = A_{ij} + B_{ij} / T$ across the mixture.
4. **Thermodynamic layer**: the shared NRTL model computes $\ln\gamma_i$ analytically for IDAC observations (`Model/nrtl.py`), uses a differentiable DISCOMAX two-phase flash objective during joint training (`Utils/solver.py`, `Model/losses.py`), and solves LLE tie lines at inference with Gibbs convex-hull initialization followed by Newton equilibrium polishing (`Utils/gibbs.py`, `Utils/phase.py`).

## Repository layout

### Quick navigation

| I want to... | Start here |
| --- | --- |
| Set up the environment and run a quick smoke test | [Installation](#installation) → [Quick start](#quick-start) |
| Reproduce the two held-out IL examples | [Quick start](#quick-start) → [Held-out examples](examples/README.md) |
| Inspect dataset schemas or prepare custom data | [Data summary](#data-summary) → [Datasets and split formats](datasets/README.md) → [Featurizer](Data/featurize.py) |
| Train or evaluate AdaptGNN-NRTL folds | [Training and inference](#training-and-inference) → [train.py](train.py) & [predict.py](predict.py) |
| Run 10-fold evaluation and generate summary plots | [Ten-fold evaluation](#ten-fold-evaluation-and-metrics) → [summarize.py](analysis/summarize.py) & [compare_idac.py](analysis/compare_idac.py) |
| Run baselines, ablations, or hyperparameter search | [Baselines, ablations, and search](#baselines-ablations-and-hyperparameter-search) → [Experiment guide](experiments/README.md) |
| Inspect model, data, or solver implementations | [Model/](Model/) · [Data/](Data/) · [Utils/](Utils/) |

### Directory map

Expand a folder below to browse the repository contents. All paths are relative to the repository root.

<details>
<summary>Model/ — Graph encoders, Adapt fusion, NRTL head, losses, and HANNA</summary>

- [Model/](Model/) — Core PyTorch modules.
  - [nrtl.py](Model/nrtl.py) — Graph encoders, IL/DES Adapt fusion modules, temperature-dependent NRTL parameter head, and `compute_nrtl_ln_gamma`.
  - [encoders.py](Model/encoders.py) — Structured atom and bond categorical/continuous encoders.
  - [electronic.py](Model/electronic.py) — Masked xTB and Gasteiger electronic-feature adapters and gated fusion.
  - [losses.py](Model/losses.py) & [prediction_losses.py](Model/prediction_losses.py) — IDAC loss, differentiable DISCOMAX tie-line loss, and endpoint risk metrics.
  - [training.py](Model/training.py) — Epoch training/evaluation loops, LR warmup/scheduling, and early stopping.
  - [hanna.py](Model/hanna.py) & [HANNA-LICENSE](Model/HANNA-LICENSE) — Multicomponent HANNA baseline architecture and MIT license.

</details>

<details>
<summary>Data/ — Datasets, featurization, split generation, scaling, and sampling</summary>

- [Data/](Data/) — Data loading and preprocessing utilities.
  - [dataset.py](Data/dataset.py) — `ActivityCoefficientDataset`, `TielineDataset`, and `nrtl_collate_fn`.
  - [featurize.py](Data/featurize.py) — CLI to validate custom CSV/Parquet tables and build `graphs.pt`.
  - [splits.py](Data/splits.py) — CLI to generate stratified `random`, `system_cold`, and `component_cold` splits.
  - [graphs.py](Data/graphs.py), [graph_keys.py](Data/graph_keys.py), [components.py](Data/components.py), [smiles.py](Data/smiles.py), [xtb.py](Data/xtb.py) — Graph reader, canonical SMILES/role keys, and descriptor definitions.
  - [scaling.py](Data/scaling.py) & [sampling.py](Data/sampling.py) — Masked robust feature scaler and tempered system-level batch sampler.

</details>

<details>
<summary>Utils/ — Differentiable flash, Gibbs convex-hull + Newton solver, and basis conversions</summary>

- [Utils/](Utils/) — Thermodynamic solvers and diagnostics.
  - [solver.py](Utils/solver.py) & [solver_metrics.py](Utils/solver_metrics.py) — Differentiable DISCOMAX two-phase flash solver and eligibility/residual metrics.
  - [gibbs.py](Utils/gibbs.py) & [phase.py](Utils/phase.py) — Gibbs convex-hull initialization, Newton equilibrium polishing, and frame-level tie-line evaluation.
  - [composition.py](Utils/composition.py) — Mole-fraction and mass-fraction basis conversions for DES observations.

</details>

<details>
<summary>configs/ — Training recipes, architectures, solvers, baselines, ablations, and search grids</summary>

- [configs/](configs/) — JSON configuration files.
  - [il_idac.json](configs/il_idac.json), [il_joint.json](configs/il_joint.json), [il_model.json](configs/il_model.json), [il_solver.json](configs/il_solver.json) — IL training stages, architecture, and equilibrium solver settings.
  - [des_idac.json](configs/des_idac.json), [des_joint.json](configs/des_joint.json), [des_model.json](configs/des_model.json), [des_solver.json](configs/des_solver.json) — DES training stages, architecture, and equilibrium solver settings.
  - [ilanddes_idac.json](configs/ilanddes_idac.json), [ilanddes_joint.json](configs/ilanddes_joint.json), [ilanddes_model.json](configs/ilanddes_model.json), [ilanddes_solver.json](configs/ilanddes_solver.json) — Pooled cross-class IL+DES training stages, architecture, and equilibrium solver settings.
  - [baselines/](configs/baselines/) — Hyperparameters and architectures for Rittig, DeepFM (including the 126-fragment basis), and HANNA.
  - [ablations/](configs/ablations/) — `no_projection` and `with_projection` Adapt architecture ablation configs for IL and DES.
  - [hyperparameter_search/development.json](configs/hyperparameter_search/development.json) — Validation-fold search grids for all five model/domain groups.

</details>

<details>
<summary>datasets/ — Curated IL/DES/ILandDES tables, precomputed features, and fixed 10-fold splits</summary>

- [datasets/](datasets/) — Experimental data and splits; see [datasets/README.md](datasets/README.md) for full schemas.
  - [IL/](datasets/IL/) — `activity.parquet`, `tieline.parquet`, `graphs.pt`, and `hanna_embeddings.npz`.
  - [DES/](datasets/DES/) — `activity.parquet`, `tieline.parquet`, `graphs.pt`, and `deepfm_features.pt`.
  - [ILandDES/](datasets/ILandDES/) — Pooled cross-class `activity.parquet` (51,698 rows), `tieline.parquet` (14,949 rows), and `graphs.pt` (493 graphs).
  - [splits/](datasets/splits/) — Fixed 10-fold assignments (`random`, `system_cold`, `component_cold`, `fold_00`–`fold_09`) with fold scalers for IL and DES, plus leakage-free cross-library `ILandDES/` splits (`system_cold`, `component_cold`).

</details>

<details>
<summary>checkpoints/ — Trained model weights, scalers, and shared configs</summary>

- [checkpoints/](checkpoints/) — Pure CPU `state_dict` checkpoints and scalers organized by domain, model, stage, protocol, and fold.
  - `IL/AdaptGNN-NRTL/` & `DES/AdaptGNN-NRTL/` — 10-fold `IDAC` and `joint` checkpoints with `model_config.json` and `solver.json`.
  - `ILandDES/AdaptGNN-NRTL/` — 10-fold pooled cross-class IL+DES `IDAC` and `joint` checkpoints (`system_cold` and `component_cold`, 40 weights) with `model_config.json` and `solver.json`, evaluable on `datasets/ILandDES` (combined IL+DES splits) or directly on `datasets/DES` (`datasets/splits/DES`).
  - `IL/HANNA/` — 10-fold `IDAC` and `joint` checkpoints, `architecture.json`, `solver.json`, and local `ChemBERTa/` encoder weights.
  - `IL/Rittig/` & `DES/DeepFM/` — 10-fold `IDAC` checkpoints and preprocessing/scaler files.
  - `hyperparameter_search/` — Validation-fold candidate checkpoints for `il_adaptgnn`, `des_adaptgnn`, `il_hanna`, `il_rittig`, and `des_deepfm`.

</details>

<details>
<summary>examples/, experiments/, and analysis/ — Worked examples, baselines, ablations, search, and metrics</summary>

- [examples/](examples/) — Minimal bundled subset (`examples/data/`), [predict_idac.py](examples/predict_idac.py), [solve_tieline.py](examples/solve_tieline.py), and [examples/README.md](examples/README.md).
- [experiments/](experiments/) — [baselines/](experiments/baselines/) (Rittig, DeepFM, HANNA), [ablations/](experiments/ablations/), [hyperparameter_search/](experiments/hyperparameter_search/), and [experiments/README.md](experiments/README.md).
- [analysis/](analysis/) — [summarize.py](analysis/summarize.py) (per-fold/pooled metrics and endpoint-coverage curves) and [compare_idac.py](analysis/compare_idac.py) (matched out-of-fold IDAC comparison and parity plots).

</details>

**Root-level entry points and metadata:** [train.py](train.py), [predict.py](predict.py), [environment.yml](environment.yml), and [LICENSE](LICENSE).

## Installation

The reference Conda environment is named `adaptgnn-nrtl` (Python 3.11). Run all commands from the repository root.

```bash
conda env create -f environment.yml
conda activate adaptgnn-nrtl
```

The default commands below run on CPU. Pass `--device cuda` to run on a CUDA-capable GPU (install the matching CUDA build of PyTorch and PyTorch Geometric from [pytorch.org](https://pytorch.org/get-started/locally/) if needed, as RDKit and PyTorch Geometric wheels depend on the PyTorch/CUDA version).

## Quick start

### 1. One-step CPU smoke test

Train for one step on the bundled example subset (`examples/data`) and predict the held-out IDAC example:

```bash
python train.py --config configs/il_idac.json --dataset examples/data --split examples/data/splits --output runs/demo --epochs 1 --steps-per-epoch 1 --batch-size 4 --device cpu
python -m examples.predict_idac --checkpoint runs/demo/IDAC/system_cold/fold_00
```

### 2. Evaluate a trained checkpoint

Each trained or released AdaptGNN-NRTL root stores the shared architecture and solver configs alongside the per-stage, per-protocol fold checkpoints:

```text
checkpoints/IL/AdaptGNN-NRTL/
├── model_config.json
├── solver.json
└── joint/system_cold/fold_00/
    ├── best_model.pt
    └── xtb_scaler_activity.json
```

With the IL joint `system_cold/fold_00` checkpoint placed under `checkpoints/` (or trained locally), reproduce the two held-out examples:

```bash
python -m examples.predict_idac --checkpoint checkpoints/IL/AdaptGNN-NRTL/joint/system_cold/fold_00
python -m examples.solve_tieline --checkpoint checkpoints/IL/AdaptGNN-NRTL/joint/system_cold/fold_00
```

| Case | Sample ID | Expected fold-00 prediction |
| --- | --- | --- |
| IDAC (293.15 K) | `ilthermo_idac_bin_fvVzw_0_3_225` | `ln γ∞ = 0.85232` |
| Ternary LLE tie line (298.15 K) | `FGGyP:1` | `valid_supported_split`, `xᴵ = [0.92505, 0.07395, 0.00100]`, `xᴵᴵ = [0.01022, 0.01736, 0.97243]`, `phase1_fraction = 0.49904` |

Phase compositions follow the input component order; swapping the two phase labels represents the same tie line. See [examples/README.md](examples/README.md) for details on the two cases.

## Data summary

| Dataset | IDAC observations | LLE tie lines | Precomputed features |
| --- | ---: | ---: | --- |
| IL (`datasets/IL/`) | 48,486 | 10,990 | `graphs.pt` (390 graphs), `hanna_embeddings.npz` (459 molecules) |
| DES (`datasets/DES/`) | 3,829 | 4,651 | `graphs.pt` (196 graphs), `deepfm_features.pt` |
| Pooled IL+DES (`datasets/ILandDES/`) | 51,698 | 14,949 | `graphs.pt` (493 graphs); `47,869 IL + 3,829 DES` IDACs, `10,298 IL + 4,651 DES` tie lines |

Fixed 10-fold splits (`fold_00`–`fold_09`) under `datasets/splits/` cover `random`, `system_cold`, and `component_cold` protocols for IL and DES, and leakage-free cross-library `system_cold` and `component_cold` splits for `ILandDES`. Full column definitions, mole/mass-fraction basis details, and instructions for preparing custom datasets (`python -m Data.featurize` and `python -m Data.splits`) are documented in [datasets/README.md](datasets/README.md).

## Training and inference

AdaptGNN-NRTL is trained in two stages: IDAC pretraining followed by joint IDAC + LLE fine-tuning initialized from the IDAC checkpoint.

```bash
# IL system-holdout fold 00
python train.py --config configs/il_idac.json --dataset datasets/IL --split datasets/splits/IL/system_cold/fold_00 --protocol system_cold --fold 0 --output runs/IL/AdaptGNN-NRTL
python train.py --config configs/il_joint.json --dataset datasets/IL --split datasets/splits/IL/system_cold/fold_00 --protocol system_cold --fold 0 --output runs/IL/AdaptGNN-NRTL
```

For DES, use `configs/des_idac.json`, `configs/des_joint.json`, `datasets/DES`, and `datasets/splits/DES`. For pooled cross-class IL+DES training, use `configs/ilanddes_idac.json`, `configs/ilanddes_joint.json`, `datasets/ILandDES`, and `datasets/splits/ILandDES` (`system_cold` or `component_cold`). Each stage config defines the learning rate, sampling schedule, loss objective, validation monitor (`mae` for IDAC; `prediction_endpoint_risk` for joint), and early-stopping criterion.

To train on a custom dataset, build tables and `graphs.pt` with `python -m Data.featurize`, generate splits with `python -m Data.splits`, and pass the resulting directories via `--dataset` and `--split` (optionally supplying `--model-config` or `--solver-config`). Use `--init path/to/best_model.pt` for explicit initialization, and `--steps-per-epoch 0` to derive the epoch budget from dataset size.

Run inference on a test fold to generate prediction and NRTL parameter CSV tables:

```bash
python predict.py --task activity --checkpoint checkpoints/IL/AdaptGNN-NRTL/joint/system_cold/fold_00 --data datasets/IL --split-dir datasets/splits/IL/system_cold/fold_00 --out results/predictions/IL/AdaptGNN-NRTL/joint/system_cold/fold_00
python predict.py --task tieline --checkpoint checkpoints/IL/AdaptGNN-NRTL/joint/system_cold/fold_00 --data datasets/IL --split-dir datasets/splits/IL/system_cold/fold_00 --out results/predictions/IL/AdaptGNN-NRTL/joint/system_cold/fold_00
```

Pass `--split val` for validation predictions, or omit `--split-dir` to predict all records in `--data` (including unlabeled custom datasets where `ln_gamma` is omitted for activity or only `feed_x_json` is provided for tie lines). If `model_config.json` or `solver.json` is stored outside the checkpoint directory or model root, pass `--model-config` or `--solver-config`.

## Ten-fold evaluation and metrics

Evaluate both stages across both domains, all three split protocols, and all ten folds:

```bash
for domain in IL DES; do
  for stage in IDAC joint; do
    for protocol in random system_cold component_cold; do
      for i in $(seq -w 0 9); do
        series="${domain}/AdaptGNN-NRTL/${stage}/${protocol}/fold_${i}"
        for task in activity tieline; do
          python predict.py --task "${task}" \
            --checkpoint "checkpoints/${series}" \
            --data "datasets/${domain}" \
            --split-dir "datasets/splits/${domain}/${protocol}/fold_${i}" \
            --out "results/predictions/${series}"
        done
      done
    done
  done
done
```

For pooled cross-class IL+DES evaluation (`system_cold` and `component_cold`), point `--checkpoint` to `checkpoints/ILandDES/AdaptGNN-NRTL/<stage>/<protocol>/fold_<i>` with either `--data datasets/ILandDES --split-dir datasets/splits/ILandDES/<protocol>/fold_<i>` (combined IL+DES test sets) or `--data datasets/DES --split-dir datasets/splits/DES/<protocol>/fold_<i>` (DES-only evaluation on the identical DES test folds).

Summarize per-fold and pooled metrics and generate cumulative endpoint-coverage curves:

```bash
python analysis/summarize.py --predictions results/predictions --out results/metrics
```

Pass `--fold fold_00` to summarize a single fold. The summary reports IDAC MAE, RMSE, and R², tie-line valid-split rates, and endpoint RMSD coverage at `0.025`, `0.050`, and `0.100` mole-fraction thresholds (using all evaluated tie lines, including failed splits, as the denominator). For DES mass-fraction observations, the tie-line prediction table also reports native-basis RMSD.

To compare models on matched out-of-fold IDAC observations (intersecting `sample_id` within each fold and pooling across folds):

```bash
python analysis/compare_idac.py --predictions results/predictions --domain IL --protocol component_cold --series AdaptGNN-NRTL/IDAC AdaptGNN-NRTL/joint Rittig/IDAC --out results/metrics/IL_component_cold
python analysis/compare_idac.py --predictions results/predictions --domain DES --protocol component_cold --series AdaptGNN-NRTL/IDAC AdaptGNN-NRTL/joint DeepFM/IDAC --out results/metrics/DES_component_cold
```

## Baselines, ablations, and hyperparameter search

The `experiments/` package provides training and evaluation workflows for the Rittig GNN (IL IDAC), DeepFM (DES IDAC), and Multicomponent HANNA (IL IDAC and joint) baselines, Adapt architecture and xTB feature ablations, and grid hyperparameter searches.

```bash
# Baseline inference examples
python -m experiments.baselines.run rittig --data datasets/IL/activity.parquet --split datasets/splits/IL/system_cold/fold_00/activity.parquet --checkpoint checkpoints/IL/Rittig/IDAC/system_cold/fold_00 --out results/predictions/IL/Rittig/IDAC/system_cold/fold_00/activity_predictions.csv
python -m experiments.baselines.run deepfm --data datasets/DES/activity.parquet --split datasets/splits/DES/system_cold/fold_00/activity.parquet --checkpoint checkpoints/DES/DeepFM/IDAC/system_cold/fold_00 --features datasets/DES/deepfm_features.pt --out results/predictions/DES/DeepFM/IDAC/system_cold/fold_00/activity_predictions.csv
python -m experiments.baselines.run hanna --data datasets/IL/activity.parquet --split datasets/splits/IL/system_cold/fold_00/activity.parquet --checkpoint checkpoints/IL/HANNA/joint/system_cold/fold_00 --embeddings datasets/IL/hanna_embeddings.npz --out results/predictions/IL/HANNA/joint/system_cold/fold_00/activity_predictions.csv

# Adapt architecture ablation and xTB-off inference ablation
python -m experiments.ablations.run IL no_projection --protocol system_cold --fold 0 --output runs/ablation
python predict.py --task activity --xtb-off --checkpoint checkpoints/IL/AdaptGNN-NRTL/joint/system_cold/fold_00 --data datasets/IL --split-dir datasets/splits/IL/system_cold/fold_00 --out results/predictions_xtb_off/IL/AdaptGNN-NRTL/joint/system_cold/fold_00

# Inspect or run hyperparameter search
python -m experiments.hyperparameter_search.run il_adaptgnn idac --list
```

Full baseline options, custom feature formats, ablation variants, and search grids are documented in [experiments/README.md](experiments/README.md).

## License

Original AdaptGNN-NRTL source code is released under the [MIT License](LICENSE). Bundled third-party baseline implementations retain their original license terms:

- Multicomponent HANNA (`Model/hanna.py`): [Model/HANNA-LICENSE](Model/HANNA-LICENSE) (MIT License)
- Rittig GNN (`experiments/baselines/rittig_network.py`): [experiments/baselines/Rittig-LICENSE](experiments/baselines/Rittig-LICENSE) (Eclipse Public License 2.0)

Experimental dataset measurements compiled in `datasets/` retain the attribution and reuse terms of their original published sources.
