# Datasets and Split Formats

| Dataset | IDAC observations | Liquid–liquid tie lines | Sources |
| --- | ---: | ---: | --- |
| IL | 48,486 | 10,990 | ILThermo binary and mixed-solvent IDACs, ILThermo LLE tie lines and paired phase compositions, and ThermoML organic binary data |
| DES | 3,829 | 4,651 | Literature articles and theses reporting DES activity coefficients or liquid–liquid phase compositions |
| ILandDES | 51,698 | 14,949 | Pooled cross-class dataset combining IL-containing records (`47,869` IDACs, `10,298` LLE tie lines, excluding IL-free organic binaries) with all DES records (`3,829` IDACs, `4,651` LLE tie lines) |

The IL dataset also includes ordinary organic mixtures. In the IL tables, `source_dataset` identifies the source collection and `metadata_json` stores available database entry IDs, references, titles, or DOIs. DES tables retain available DOIs (`doi`) and public source URLs (`source_url`) for non-DOI theses. The `ILandDES` tables include a `domain` column (`IL` or `DES`) for stratified evaluation.

## Files and schema

Each dataset directory (`datasets/IL/`, `datasets/DES/`, `datasets/ILandDES/`) contains `activity.parquet`, `tieline.parquet`, and `graphs.pt`. `graphs.pt` stores unscaled PyTorch Geometric graphs keyed by canonical SMILES and molecular role (`neutral`, `cation`, `anion`, `hba`, `hbd`). Additional baseline feature files are `datasets/DES/deepfm_features.pt` (DeepFM) and `datasets/IL/hanna_embeddings.npz` (459 precomputed molecular embeddings for HANNA, paired with `hanna_scalers.json` in each IL split fold).

| Column | Meaning |
| --- | --- |
| `sample_id`, `system_key` | Unique observation ID within a table and thermodynamic system identifier. |
| `components_json`, `n_components` | Ordered list of component specifications and its length; defines composition vector and NRTL matrix ordering. |
| `temperature_K`, `pressure_kPa` | Temperature (K) and reported pressure (kPa), when available. |
| `observation_type`, `target_component_index` | Activity observation type (`idac`) and zero-based solute component index. |
| `x_json`, `gamma`, `ln_gamma` | Mixture mole fractions, dimensionless activity coefficient, and its natural logarithm (solute mole fraction is `0` for IDAC rows). |
| `feed_x_json`, `feed_source` | Overall feed mole fractions and their origin (midpoint of observed endpoints in the bundled tie-line tables). |
| `phase1_x_json`, `phase2_x_json` | Observed equilibrium phase compositions in mole fractions. |
| `endpoint_observation_basis`, `phase1_native_json`, `phase2_native_json` | DES experimental reporting basis (`mole_fraction` or `mass_fraction`) and endpoints in the reported basis. |
| `endpoint_molar_masses_json` | Component molar masses (g/mol) for DES mass-fraction observations. |
| `sample_weight` | Relative training weight when supplied. |

Composition JSON payloads map `x1`, `x2`, … in component order. All IL tie-line endpoints are in mole fractions. Of the 4,651 DES tie lines, 2,478 are reported in mole fractions and 2,173 in mass fractions; mole fractions map to mass fractions via `w_i = x_i M_i / sum_j(x_j M_j)`. Each DES entry in `components_json` specifies its HBA, HBD, and stoichiometric molar ratios (`hba_mole_ratio`, `hbd_mole_ratio`, `hbd_per_hba`, and `stoichiometry`).

## Cross-validation splits

`datasets/splits/<IL|DES>/<protocol>/fold_00` through `fold_09` store fixed 10-fold assignments for all three protocols (`random`, `system_cold`, `component_cold`), and `datasets/splits/ILandDES/<system_cold|component_cold>/fold_00` through `fold_09` store the leakage-free cross-library pooled assignments (preserving the exact DES fold partitions while excluding IL records containing held-out DES ordinary solutes from IL training). Each split parquet file contains `sample_id`, `split` (`train`, `val`, or `test`), and `position` (row order within each partition). Every fold assigns each row in the corresponding task table to exactly one partition.

| Protocol | Holdout unit |
| --- | --- |
| `random` | Individual observations (the same chemical system may appear in both train and test). |
| `system_cold` | Entire thermodynamic systems held out across observations. |
| `component_cold` | Designated molecular species held out from training. |

Each fold directory includes `xtb_scaler_activity.json`, the precomputed masked feature scaler shared by the IDAC and joint stages of that fold. When training on a new dataset without a saved scaler file, `train.py` fits the scaler automatically on the training split.

## Preparing a custom dataset

1. Place `activity.parquet` or `activity.csv` (and `tieline.parquet` or `tieline.csv` for joint training or tie-line inference) in a dataset directory. See `examples/data/` for minimal working tables.
2. Include `sample_id`, `temperature_K`, and `components_json` in every table (`n_components` and `system_key` are derived automatically by `Data.featurize` if omitted):
   - Activity rows also require `x_json` and `target_component_index` (`observation_type` defaults to `"idac"` if omitted; `ln_gamma` is required for training/evaluation and optional for unlabeled inference).
   - Tie-line rows require `phase1_x_json` and `phase2_x_json` for training/evaluation (`feed_x_json` is optional; if omitted, the endpoint midpoint is used), or `feed_x_json` alone for unlabeled tie-line inference. For mass-fraction observations, also provide `endpoint_observation_basis`, `phase1_native_json`, `phase2_native_json`, and `endpoint_molar_masses_json`.
3. Format each entry in `components_json` with a component key, name, and `component_type`:
   - `neutral`: `smiles`
   - `ionic_liquid`: `cation_smiles`, `anion_smiles`
   - `deep_eutectic_solvent`: `hba_smiles`, `hbd_smiles`, and molar ratio fields (`hba_mole_ratio`, `hbd_mole_ratio` or `hbd_per_hba`).
   Use existing rows in `datasets/IL/` and `datasets/DES/` as templates.
4. Validate tables (converting CSV inputs to Parquet and populating missing `n_components`, `system_key`, or `observation_type` columns) and build `graphs.pt` from the repository root:

```bash
python -m Data.featurize --data my_data --reuse-graphs datasets/IL/graphs.pt datasets/DES/graphs.pt
```

Matching `(role, canonical_smiles)` entries are copied from `--reuse-graphs` with their precomputed descriptors. New structures are featurized with RDKit structural and Gasteiger descriptors. To attach xTB features to new structures, pass `--xtb-cache raw_records.json` containing raw xTB records keyed by canonical SMILES under `"entries"`; structures without xTB records retain zeroed xTB channels with `False` availability masks.

5. For training or held-out evaluation, generate cross-validation splits (`random`, `system_cold`, or `component_cold`; pass `--n-folds 1` for a single train/val/test split):

```bash
python -m Data.splits --data my_data --out my_splits/system_cold --protocol system_cold --n-folds 5 --seed 42
```

This writes `fold_00/` … `fold_04/` containing aligned `activity.parquet` (and `tieline.parquet`, if present) split tables with `sample_id`, `split`, and `position` columns ready for `train.py` and `predict.py`.
