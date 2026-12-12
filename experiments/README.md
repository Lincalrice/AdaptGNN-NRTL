# Baselines, Ablations, and Hyperparameter Search

Run all commands from the repository root.

## Baseline models

| Model | Domain & task | Training recipe | Inputs |
| --- | --- | --- | --- |
| Rittig GNN | Binary ILs, neutral solute IDAC | Adam (`lr=1e-3`), batch size 64, early stopping on validation MAE | 22 atom and 6 bond features computed from SMILES; temperature scaled as `(T_K - 288.15) / 160`. Predictions cover observations within the model's feature vocabulary. |
| DeepFM | DES IDAC | Adam (`lr=1e-3`), batch size 256, L2 `1e-5` on linear/embedding weights, early stopping on validation MSE + L2 | DES recipe and solute identities, fragment counts, temperature, and molecular descriptors; vocabulary and scaling are fit on the training split. |
| Multicomponent HANNA | IL IDAC, followed by joint IDAC + LLE | AdamW + OneCycleLR, 200 epochs/stage, batch size 512 (LLE microbatch 16), best validation weighted data loss in epochs 50–200 | Frozen 384-D ChemBERTa embeddings and temperature (`max_lr=3e-3`, `w_lips=5e-4` for IDAC; `max_lr=1e-2` for joint initialized from IDAC). |

### Training baselines

```bash
python -m experiments.baselines.train rittig --dataset datasets/IL --split datasets/splits/IL/component_cold/fold_02 --out runs/rittig/fold_02
python -m experiments.baselines.train deepfm --dataset datasets/DES --split datasets/splits/DES/system_cold/fold_02 --out runs/deepfm/fold_02
python -m experiments.baselines.train hanna --dataset datasets/IL --split datasets/splits/IL/system_cold/fold_00 --embeddings datasets/IL/hanna_embeddings.npz --out runs/hanna/idac
python -m experiments.baselines.train hanna --dataset datasets/IL --split datasets/splits/IL/system_cold/fold_00 --stage joint --init runs/hanna/idac --embeddings datasets/IL/hanna_embeddings.npz --out runs/hanna/joint
```

Default hyperparameters and protocol/fold seed offsets are defined in `configs/baselines/`. For custom split directory names, pass `--protocol` and `--fold` explicitly. Pass a flat JSON file via `--config` to override training settings (for example `{"epochs": 10, "seed": 42}`); for HANNA runs shorter than 50 epochs, also set `min_selection_epoch` accordingly.

For HANNA, if `hanna_scalers.json` is present in `--split` (as in the bundled IL folds), the trainer loads it directly; otherwise it fits temperature and embedding standardization on the training partition. Joint training reloads both weights and scalers from `--init`.

### Baseline inference

```bash
python -m experiments.baselines.run rittig --data datasets/IL/activity.parquet --split datasets/splits/IL/system_cold/fold_00/activity.parquet --checkpoint checkpoints/IL/Rittig/IDAC/system_cold/fold_00 --out results/predictions/IL/Rittig/IDAC/system_cold/fold_00/activity_predictions.csv
python -m experiments.baselines.run deepfm --data datasets/DES/activity.parquet --split datasets/splits/DES/system_cold/fold_00/activity.parquet --checkpoint checkpoints/DES/DeepFM/IDAC/system_cold/fold_00 --features datasets/DES/deepfm_features.pt --out results/predictions/DES/DeepFM/IDAC/system_cold/fold_00/activity_predictions.csv
python -m experiments.baselines.run hanna --data datasets/IL/tieline.parquet --split datasets/splits/IL/system_cold/fold_00/tieline.parquet --partition test --checkpoint checkpoints/IL/HANNA/joint/system_cold/fold_00 --embeddings datasets/IL/hanna_embeddings.npz --out results/predictions/IL/HANNA/joint/system_cold/fold_00/tieline_predictions.csv
```

For HANNA tie-line inference, `--partition test` defaults to the Gibbs-hull + Newton equilibrium solver (`--hanna-evaluation equilibrium`), while `--partition val` defaults to the differentiable grid evaluation (`--hanna-evaluation grid`).

The bundled `datasets/IL/hanna_embeddings.npz` contains four arrays: `original` and `mapped` (SMILES-to-canonical lookup), `canonical`, and `embeddings` (one row per entry in `canonical`). For unseen molecules, supply an NPZ file with the same schema or pass `--encoder checkpoints/IL/HANNA/ChemBERTa` (or another local ChemBERTa directory with `config.json`, model weights, `vocab.json`, and optional `canonical_smiles.json`; requires `transformers` and `tokenizers`).

### DeepFM descriptor format

Pass a PyTorch tensor dictionary via `--features` (or store it at `<dataset>/deepfm_features.pt`), aligned along the first axis to `sample_id`:

| Key | Shape | Description |
| --- | --- | --- |
| `sample_id` | `N` strings | Unique observation IDs matching `activity.parquet` and the split file. |
| `recipe` | `N` strings | JSON-encoded `[HBA_SMILES, HBD_SMILES, ratio_features]` used as a categorical identity. |
| `solute` | `N` strings | Canonical solute SMILES. |
| `solute_counts` | `N × 126` | Solute fragment counts ordered by `fragment_names` in `configs/baselines/deepfm_fragment_basis.json`. |
| `solvent` | `N × 126` | DES fragment counts on the same basis (HBA and HBD counts weighted by stoichiometric coefficients normalized so the smaller coefficient is 1, then summed). |
| `dense` | `N × 13` | Temperature (K), DES stoichiometric formula mass and solute exact mass (g/mol), Abraham descriptors `(E, S, A, B, L)`, four ratio features (`x_HBA`, `x_HBD`, `ln(x_HBD / x_HBA)`, `x_HBA * x_HBD`), and a binary missing-Abraham indicator (missing values stored as `NaN`). |

The 126-fragment basis extends the fragmentation scheme of Li et al. with `urea`, `ZnCl2`, `AlCl4`, and `phosphoric_acid` ([DeepFM paper](https://doi.org/10.1021/acssuschemeng.2c02600), [fragmentation code](https://github.com/lijingzhepp/IDAC_DeepFM)).

## Architecture and xTB ablations

The Adapt ablations replace the role-adapted IL/DES fusion modules with simple aggregation:
- **IL**: sum of cation and anion embeddings, with neutral embeddings passed directly (`adapt_mode: "none_sum"`).
- **DES**: stoichiometric weighted mean of HBA and HBD embeddings (`des_adapt_mode: "weighted_mean"`).

Two projection variants are provided under `configs/ablations/`: `with_projection` retains the 128-to-256 graph readout projection, while `no_projection` keeps 128-dimensional embeddings throughout. Both run two-stage training using the corresponding domain IDAC and joint configs:

```bash
python -m experiments.ablations.run IL no_projection --protocol system_cold --fold 0 --output runs/il_ablation
python -m experiments.ablations.run DES with_projection --protocol system_cold --fold 0 --output runs/des_ablation
```

To evaluate a trained AdaptGNN-NRTL checkpoint without xTB features (zeroing node, edge, and global xTB availability masks with weights held fixed), add `--xtb-off` to `predict.py`.

## Hyperparameter search

Search grids are defined in `configs/hyperparameter_search/development.json` for `il_adaptgnn`, `des_adaptgnn`, `il_hanna`, `il_rittig`, and `des_deepfm`.

```bash
python -m experiments.hyperparameter_search.run il_adaptgnn idac --list
python -m experiments.hyperparameter_search.run il_adaptgnn idac --device cuda
python -m experiments.hyperparameter_search.run il_adaptgnn joint --device cuda
```

By default, searches run on `system_cold/fold_00` of the corresponding bundled dataset; pass `--protocol`, `--fold`, `--dataset`, or `--split` to target another fold or custom dataset. Run `idac` before `joint` so joint candidates initialize from the selected IDAC candidate (`selected.json`). Ranking minimizes validation IDAC MAE (AdaptGNN IDAC, DeepFM, Rittig), validation endpoint risk (AdaptGNN joint), or validation weighted data loss (HANNA). Outputs (`ranking.csv`, `selected.json`, and per-candidate checkpoints) are saved under `<out>/<experiment>/<stage>/`. Released candidate checkpoints are organized under `checkpoints/hyperparameter_search/<experiment>/<stage>/<candidate>/` and can be evaluated directly on the validation fold with `predict.py --split val` or `experiments.baselines.run --partition val`.
