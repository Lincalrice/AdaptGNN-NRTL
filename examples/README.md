# Held-out Examples

Run these commands from the repository root with an IL joint checkpoint for `system_cold/fold_00` (`--checkpoint`). Both commands run on CPU; expected values below are rounded to five decimal places.

## Infinite-dilution activity coefficient

- **System**: 2-methyl-1-propanol in 1-hexyl-3-methylimidazolium bis[(trifluoromethyl)sulfonyl]imide at 293.15 K
- **Experimental `ln γ∞`**: `0.87129`

```bash
python -m examples.predict_idac --checkpoint checkpoints/IL/AdaptGNN-NRTL/joint/system_cold/fold_00
```

Expected output:

```text
sample_id = ilthermo_idac_bin_fvVzw_0_3_225
temperature_K = 293.15
pred_ln_gamma = 0.85232
```

## Liquid–liquid equilibrium tie line

- **Components**: oct-1-ene, 2-hexanone, and 1-ethyl-3-methylimidazolium acetate
- **Feed mole fractions**: `[0.46675, 0.04560, 0.48765]` at 298.15 K

```bash
python -m examples.solve_tieline --checkpoint checkpoints/IL/AdaptGNN-NRTL/joint/system_cold/fold_00
```

Expected output:

```text
sample_id = FGGyP:1
status = valid_supported_split
phase1_x = [0.92505, 0.07395, 0.00100]
phase2_x = [0.01022, 0.01736, 0.97243]
phase1_fraction = 0.49904
```

`examples/data/` contains these two test observations along with four training and two validation observations per task from `system_cold/fold_00`, paired with split assignments in `examples/data/splits/` for quick end-to-end smoke tests. See [datasets/README.md](../datasets/README.md) for the table schema.
