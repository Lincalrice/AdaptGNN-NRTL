"""Train and evaluate the Rittig GNN baseline on neutral-solute IDAC in binary ILs."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem.rdchem import BondType as BT
from rdkit.Chem.rdchem import HybridizationType
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from .common import CONFIGS, read_json, save_json
from .rittig_network import GNN


# Atom and bond vocabulary from Rittig et al.
SUPPORTED_ATOMS = {
    "C": 0,
    "O": 1,
    "N": 2,
    "F": 3,
    "S": 4,
    "Cl": 5,
    "P": 6,
    "B": 7,
    "Br": 8,
}


SUPPORTED_BONDS = {
    BT.SINGLE: 0,
    BT.DOUBLE: 1,
    BT.TRIPLE: 2,
    BT.AROMATIC: 3,
}


SUPPORTED_HYBRIDIZATIONS = {
    HybridizationType.SP,
    HybridizationType.SP2,
    HybridizationType.SP3,
    HybridizationType.SP3D2,
}


class RittigFeatureError(ValueError):
    """Molecule lies outside the supported Rittig feature vocabulary."""


class RittigPairData(Data):
    def __inc__(self, key: str, value: Any, *args: Any, **kwargs: Any) -> Any:
        if key == "edge_index_i":
            return self.x_i.size(0)
        if key == "edge_index_s":
            return self.x_s.size(0)
        return super().__inc__(key, value, *args, **kwargs)


def _rdkit_molecule(smiles: str) -> Chem.Mol:
    # Match Rittig et al.'s RDKit parsing (partial sanitization for perchlorate; MolBlock roundtrip otherwise).
    if "[O-]Cl(=O)(=O)=O" in smiles:
        molecule = Chem.MolFromSmiles(smiles, sanitize=False)
        if molecule is not None:
            molecule.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(
                molecule,
                Chem.SanitizeFlags.SANITIZE_FINDRADICALS
                | Chem.SanitizeFlags.SANITIZE_KEKULIZE
                | Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
                | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
                | Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION
                | Chem.SanitizeFlags.SANITIZE_SYMMRINGS,
                catchErrors=True,
            )
    else:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is not None:
            molecule = Chem.MolFromMolBlock(Chem.MolToMolBlock(molecule))
    if molecule is None:
        raise RittigFeatureError("invalid_smiles")
    return molecule


def compute_graph_features(smiles: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the 22 atom and 6 bond features defined by Rittig et al."""

    molecule = _rdkit_molecule(str(smiles))
    atom_types: list[int] = []
    aromatic: list[int] = []
    ring: list[int] = []
    sp: list[int] = []
    sp2: list[int] = []
    sp3: list[int] = []
    sp3d2: list[int] = []
    formal_negative: list[int] = []
    formal_zero: list[int] = []
    formal_positive: list[int] = []
    total_hydrogens: list[int] = []
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in SUPPORTED_ATOMS:
            raise RittigFeatureError(f"unsupported_atom:{symbol}")
        hybridization = atom.GetHybridization()
        if hybridization not in SUPPORTED_HYBRIDIZATIONS:
            raise RittigFeatureError(f"unsupported_hybridization:{hybridization}")
        charge = int(atom.GetFormalCharge())
        if charge not in {-1, 0, 1}:
            raise RittigFeatureError(f"unsupported_formal_charge:{charge}")
        hydrogen_count = int(atom.GetTotalNumHs(includeNeighbors=True))
        if hydrogen_count not in {0, 1, 2, 3}:
            raise RittigFeatureError(f"unsupported_total_h:{hydrogen_count}")
        atom_types.append(SUPPORTED_ATOMS[symbol])
        aromatic.append(int(atom.GetIsAromatic()))
        ring.append(int(atom.IsInRing()))
        sp.append(int(hybridization == HybridizationType.SP))
        sp2.append(int(hybridization == HybridizationType.SP2))
        sp3.append(int(hybridization == HybridizationType.SP3))
        sp3d2.append(int(hybridization == HybridizationType.SP3D2))
        formal_negative.append(int(charge == -1))
        formal_zero.append(int(charge == 0))
        formal_positive.append(int(charge == 1))
        total_hydrogens.append(hydrogen_count)

    atom_one_hot = F.one_hot(
        torch.tensor(atom_types, dtype=torch.long),
        num_classes=len(SUPPORTED_ATOMS),
    ).to(torch.float32)
    atom_flags = torch.tensor(
        [
            aromatic,
            ring,
            sp,
            sp2,
            sp3,
            sp3d2,
            formal_negative,
            formal_zero,
            formal_positive,
        ],
        dtype=torch.float32,
    ).t().contiguous()
    hydrogen_one_hot = F.one_hot(
        torch.tensor(total_hydrogens, dtype=torch.long),
        num_classes=4,
    ).to(torch.float32)
    node_features = torch.cat(
        [atom_one_hot, atom_flags, hydrogen_one_hot],
        dim=-1,
    )

    row: list[int] = []
    column: list[int] = []
    bond_types: list[int] = []
    conjugated: list[int] = []
    bond_ring: list[int] = []
    for bond in molecule.GetBonds():
        bond_type = bond.GetBondType()
        if bond_type not in SUPPORTED_BONDS:
            raise RittigFeatureError(f"unsupported_bond:{bond_type}")
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        row.extend([start, end])
        column.extend([end, start])
        bond_types.extend([SUPPORTED_BONDS[bond_type]] * 2)
        conjugated.extend([int(bond.GetIsConjugated())] * 2)
        bond_ring.extend([int(bond.IsInRing())] * 2)
    if molecule.GetNumAtoms() == 1:
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        edge_features = torch.zeros((1, 6), dtype=torch.float32)
    else:
        edge_index = torch.tensor([row, column], dtype=torch.long)
        bond_one_hot = F.one_hot(
            torch.tensor(bond_types, dtype=torch.long),
            num_classes=len(SUPPORTED_BONDS),
        ).to(torch.float32)
        bond_flags = torch.tensor(
            [conjugated, bond_ring],
            dtype=torch.float32,
        ).t().contiguous()
        edge_features = torch.cat([bond_one_hot, bond_flags], dim=-1)
    if node_features.shape[1] != 22 or edge_features.shape[1] != 6:
        raise RuntimeError("Rittig feature dimension mismatch")
    return node_features, edge_index, edge_features


def graph_features(smiles, cache):
    if smiles not in cache:
        try:
            cache[smiles] = compute_graph_features(smiles)
        except RittigFeatureError:
            cache[smiles] = None
    return cache[smiles]


def pairs(frame, temperature, graph_cache):
    frame = frame.loc[frame.is_infinite_dilution.eq(True) & frame.n_components.eq(2)]
    dataset, positions = [], []
    for row in frame.itertuples():
        target = (int(row.target_component_number) if pd.notna(row.target_component_number)
                  else int(row.target_component_index) + 1)
        if target not in (1, 2):
            continue
        solvent = 3 - target
        if (getattr(row, f"component_{target}_type") != "neutral"
                or getattr(row, f"component_{solvent}_type") != "ionic_liquid"):
            continue
        if not (abs(getattr(row, f"component_{target}_x")) <= 1e-8
                and abs(getattr(row, f"component_{solvent}_x") - 1.0) <= 1e-8):
            continue
        il = graph_features(str(getattr(row, f"component_{solvent}_smiles")), graph_cache)
        solute = graph_features(str(getattr(row, f"component_{target}_smiles")), graph_cache)
        if il is None or solute is None:
            continue
        value = (row.temperature_K - temperature["center"]) / temperature["scale"]
        dataset.append(RittigPairData(x_i=il[0], edge_index_i=il[1], edge_attr_i=il[2],
                                     x_s=solute[0], edge_index_s=solute[1], edge_attr_s=solute[2],
                                     y=torch.tensor(row.ln_gamma, dtype=torch.float32),
                                     normalized_T=torch.tensor(value, dtype=torch.float32)))
        positions.append(row.Index)
    if not dataset:
        raise ValueError("No Rittig-compatible IDAC records in this partition")

    return frame.loc[positions], dataset


def data_loader(dataset, batch_size, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=batch_size, follow_batch=["x_i", "x_s"],
                      shuffle=shuffle, generator=generator)


@torch.no_grad()
def outputs(model, loader, device):
    model.eval()
    return torch.cat([model(batch.to(device)).view(-1).cpu() for batch in loader]).numpy()


def predict(frame, checkpoint, device):
    from .common import prediction_frame
    temperature = read_json(checkpoint / "scalers.json")["temperature_scaler"]
    frame, dataset = pairs(frame, temperature, {})
    model = GNN(**read_json(CONFIGS / "rittig_model.json")).to(device)
    model.load_state_dict(torch.load(checkpoint / "best_model.pt", map_location=device, weights_only=True))
    values = outputs(model, data_loader(dataset, 64), device)
    result = prediction_frame(frame, values)
    result["target_ln_gamma"] = result.target_ln_gamma.astype(np.float32)
    return result


def fit(frames, config, out, device):
    torch.manual_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    cache = {}
    temperature = config["temperature_scaler"]
    _, train = pairs(frames["train"], temperature, cache)
    val_frame, val = pairs(frames["val"], temperature, cache)
    loader = data_loader(train, config["batch_size"], shuffle=True, generator=generator)
    val_loader = data_loader(val, config["batch_size"])
    target = val_frame.ln_gamma.to_numpy(np.float32)
    model = GNN(**read_json(CONFIGS / "rittig_model.json")).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=config["lr_factor"], patience=config["lr_patience"], min_lr=1e-7)
    best_mae = float("inf")
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "scalers.json", {"temperature_scaler": temperature})
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch).view(-1), batch.y.view(-1))
            loss.backward()
            opt.step()
        value = float(np.abs(outputs(model, val_loader, device) - target).mean())
        scheduler.step(value)
        if value < best_mae - config["early_stopping_min_delta"]:
            best_mae, best_epoch = value, epoch
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "best_model.pt")
        if epoch - best_epoch >= config["early_stopping_patience"]:
            break
    return {"best_epoch": best_epoch, "score": best_mae, "metric": "val_idac_mae"}
