"""Molecular graph construction and fold-specific feature transforms."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from torch_geometric.data import Data

from Data.smiles import normalize_smiles, RDKIT_VERSION
from Data.graph_keys import GRAPH_CACHE_SCHEMA_VERSION, graph_key_for_smiles
from Data.xtb import CollapsedCharges, XTBFeatureBundle, compute_gasteiger_charge_features, align_xtb_record
from Data.scaling import RobustMaskedScaler
BOND_CATEGORICAL_NAMES = ("bond_type_id", "bond_stereo_id")
BOND_FLAG_NAMES = ("conjugated", "in_ring")
ATOMIC_NUMBER_UNKNOWN = 0
ATOMIC_NUMBER_CARDINALITY = 119
ATOM_DEGREE_MAX = 8
ATOM_DEGREE_UNKNOWN = ATOM_DEGREE_MAX + 1
ATOM_TOTAL_H_MAX = 8
ATOM_TOTAL_H_UNKNOWN = ATOM_TOTAL_H_MAX + 1
ATOM_TOTAL_VALENCE_MAX = 8
ATOM_TOTAL_VALENCE_UNKNOWN = ATOM_TOTAL_VALENCE_MAX + 1
FORMAL_CHARGE_MIN = -4
FORMAL_CHARGE_MAX = 4
FORMAL_CHARGE_UNKNOWN = FORMAL_CHARGE_MAX - FORMAL_CHARGE_MIN + 1
HYBRIDIZATION_UNKNOWN = 0
HYBRIDIZATION_TO_ID = {
    Chem.HybridizationType.S: 1,
    Chem.HybridizationType.SP: 2,
    Chem.HybridizationType.SP2: 3,
    Chem.HybridizationType.SP3: 4,
    Chem.HybridizationType.SP2D: 5,
    Chem.HybridizationType.SP3D: 6,
    Chem.HybridizationType.SP3D2: 7,
    Chem.HybridizationType.OTHER: 8,
}
CHIRALITY_UNKNOWN = 0
CHIRALITY_TO_ID = {
    Chem.ChiralType.CHI_UNSPECIFIED: 1,
    Chem.ChiralType.CHI_TETRAHEDRAL_CW: 2,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW: 3,
    Chem.ChiralType.CHI_OTHER: 4,
}
RADICAL_ELECTRONS_MAX = 4
RADICAL_ELECTRONS_UNKNOWN = RADICAL_ELECTRONS_MAX + 1
BOND_TYPE_UNKNOWN = 0
BOND_TYPE_TO_ID = {
    Chem.rdchem.BondType.SINGLE: 1,
    Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3,
    Chem.rdchem.BondType.AROMATIC: 4,
    Chem.rdchem.BondType.DATIVE: 5,
    Chem.rdchem.BondType.QUADRUPLE: 6,
}
BOND_STEREO_UNKNOWN = 0
BOND_STEREO_TO_ID = {
    Chem.rdchem.BondStereo.STEREONONE: 1,
    Chem.rdchem.BondStereo.STEREOANY: 2,
    Chem.rdchem.BondStereo.STEREOZ: 3,
    Chem.rdchem.BondStereo.STEREOE: 4,
    Chem.rdchem.BondStereo.STEREOCIS: 5,
    Chem.rdchem.BondStereo.STEREOTRANS: 6,
}
ELECTRONIC_FEATURE_SCHEMA_VERSION = 1
GASTEIGER_FEATURE_DIM = 2
XTB_NODE_FEATURE_DIM = 6
XTB_EDGE_FEATURE_DIM = 1
XTB_QUALITY_DIM = 5


class GraphBuildError(ValueError):
    pass


class GraphCacheValidationError(ValueError):
    pass


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}


def text_or_empty(value: Any) -> str:
    if is_missing(value):
        return ""
    return str(value).strip()


def smiles_to_mol(smiles: str) -> Chem.Mol:
    normalization = normalize_smiles(smiles)
    if not normalization.valid or normalization.canonical is None:
        raise GraphBuildError(
            f"Cannot build graph: SMILES normalization failed: error={normalization.error}, raw={normalization.raw!r}"
        )
    mol = Chem.MolFromSmiles(normalization.canonical)
    if mol is None:
        raise GraphBuildError(f"RDKit cannot parse canonical SMILES: {normalization.canonical}")
    return mol


def safe_tpsa_contribs(mol: Chem.Mol) -> list[float]:
    try:
        return [float(value) for value in rdMolDescriptors._CalcTPSAContribs(mol)]
    except Exception:
        return [0.0] * mol.GetNumAtoms()


def safe_crippen_contribs(mol: Chem.Mol) -> tuple[list[float], list[float]]:
    try:
        contribs = rdMolDescriptors._CalcCrippenContribs(mol)
    except Exception:
        return [0.0] * mol.GetNumAtoms(), [0.0] * mol.GetNumAtoms()
    logp = [float(item[0]) for item in contribs]
    mr = [float(item[1]) for item in contribs]
    return logp, mr


def _bounded_category(value: int, minimum: int, maximum: int, unknown_id: int) -> int:
    if minimum <= value <= maximum:
        return value - minimum
    return unknown_id


def atom_structured_tensors(mol: Chem.Mol) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tpsa = safe_tpsa_contribs(mol)
    logp, mr = safe_crippen_contribs(mol)
    categorical: list[list[int]] = []
    continuous: list[list[float]] = []
    flags: list[list[float]] = []
    for atom_index, atom in enumerate(mol.GetAtoms()):
        atomic_number = int(atom.GetAtomicNum())
        if not 1 <= atomic_number < ATOMIC_NUMBER_CARDINALITY:
            atomic_number = ATOMIC_NUMBER_UNKNOWN
        formal_charge = int(atom.GetFormalCharge())
        categorical.append(
            [
                atomic_number,
                _bounded_category(int(atom.GetDegree()), 0, ATOM_DEGREE_MAX, ATOM_DEGREE_UNKNOWN),
                _bounded_category(
                    int(atom.GetTotalNumHs(includeNeighbors=True)),
                    0,
                    ATOM_TOTAL_H_MAX,
                    ATOM_TOTAL_H_UNKNOWN,
                ),
                _bounded_category(
                    int(atom.GetTotalValence()),
                    0,
                    ATOM_TOTAL_VALENCE_MAX,
                    ATOM_TOTAL_VALENCE_UNKNOWN,
                ),
                _bounded_category(
                    formal_charge,
                    FORMAL_CHARGE_MIN,
                    FORMAL_CHARGE_MAX,
                    FORMAL_CHARGE_UNKNOWN,
                ),
                HYBRIDIZATION_TO_ID.get(atom.GetHybridization(), HYBRIDIZATION_UNKNOWN),
                CHIRALITY_TO_ID.get(atom.GetChiralTag(), CHIRALITY_UNKNOWN),
                _bounded_category(
                    int(atom.GetNumRadicalElectrons()),
                    0,
                    RADICAL_ELECTRONS_MAX,
                    RADICAL_ELECTRONS_UNKNOWN,
                ),
            ]
        )
        atom_continuous = [atom.GetMass() / 100.0, tpsa[atom_index], logp[atom_index], mr[atom_index]]
        continuous.append([float(value) if math.isfinite(float(value)) else 0.0 for value in atom_continuous])
        flags.append(
            [
                1.0 if atom.GetIsAromatic() else 0.0,
                1.0 if atom.IsInRing() else 0.0,
            ]
        )
    return (
        torch.tensor(categorical, dtype=torch.long),
        torch.tensor(continuous, dtype=torch.float32),
        torch.tensor(flags, dtype=torch.float32),
    )


def bond_structured_tensors(
    mol: Chem.Mol,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows: list[int] = []
    cols: list[int] = []
    categorical: list[list[int]] = []
    flags: list[list[float]] = []

    for bond in mol.GetBonds():
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        rows.extend([start, end])
        cols.extend([end, start])
        row = [
            BOND_TYPE_TO_ID.get(bond.GetBondType(), BOND_TYPE_UNKNOWN),
            BOND_STEREO_TO_ID.get(bond.GetStereo(), BOND_STEREO_UNKNOWN),
        ]
        flag_row = [
            1.0 if bond.GetIsConjugated() else 0.0,
            1.0 if bond.IsInRing() else 0.0,
        ]
        categorical.extend([row, row])
        flags.extend([flag_row, flag_row])

    if not rows:
        return (
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0, len(BOND_CATEGORICAL_NAMES)), dtype=torch.long),
            torch.empty((0, len(BOND_FLAG_NAMES)), dtype=torch.float32),
        )

    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    return (
        edge_index,
        torch.tensor(categorical, dtype=torch.long),
        torch.tensor(flags, dtype=torch.float32),
    )


def build_undirected_adjacency(num_nodes: int, edge_index: torch.Tensor) -> list[set[int]]:
    adjacency = [set() for _ in range(num_nodes)]
    if edge_index.numel() == 0:
        return adjacency
    for src, dst in edge_index.detach().cpu().long().t().tolist():
        if 0 <= src < num_nodes and 0 <= dst < num_nodes and src != dst:
            adjacency[src].add(dst)
            adjacency[dst].add(src)
    return adjacency


def compute_path_structural_features(num_nodes: int, edge_index: torch.Tensor) -> torch.Tensor:
    adjacency = build_undirected_adjacency(num_nodes, edge_index)
    distances = np.full((num_nodes, num_nodes), np.inf, dtype=float)
    for start in range(num_nodes):
        distances[start, start] = 0.0
        queue = [start]
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            for neighbor in adjacency[node]:
                if np.isinf(distances[start, neighbor]):
                    distances[start, neighbor] = distances[start, node] + 1.0
                    queue.append(neighbor)

    features = np.zeros((num_nodes, 6), dtype=np.float32)
    for node in range(num_nodes):
        reachable = distances[node][np.isfinite(distances[node]) & (distances[node] > 0)]
        if reachable.size == 0:
            continue
        distance_sum = float(reachable.sum())
        features[node, 0] = float(reachable.mean())
        features[node, 1] = float(reachable.max())
        features[node, 2] = float(np.sum(reachable == 1))
        features[node, 3] = float(np.sum(reachable == 2))
        features[node, 4] = float(np.sum(reachable == 3))
        features[node, 5] = float(reachable.size / distance_sum) if distance_sum > 0 else 0.0
    return torch.tensor(features, dtype=torch.float)


def compute_laplacian_positional_encoding(
    num_nodes: int,
    edge_index: torch.Tensor,
    pos_dim: int = 8,
) -> torch.Tensor:
    if pos_dim <= 0:
        return torch.empty((num_nodes, 0), dtype=torch.float)

    adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.float)
    for node, neighbors in enumerate(build_undirected_adjacency(num_nodes, edge_index)):
        for neighbor in neighbors:
            adjacency[node, neighbor] = 1.0

    degree = adjacency.sum(dim=1)
    inv_sqrt_degree = torch.zeros_like(degree)
    nonzero_degree = degree > 0
    inv_sqrt_degree[nonzero_degree] = 1.0 / torch.sqrt(degree[nonzero_degree])
    normalized_adjacency = inv_sqrt_degree[:, None] * adjacency * inv_sqrt_degree[None, :]
    laplacian = torch.eye(num_nodes, dtype=torch.float) - normalized_adjacency
    _, eigenvectors = torch.linalg.eigh(laplacian)
    positional = eigenvectors[:, 1 : pos_dim + 1].clone()

    for col in range(positional.shape[1]):
        nonzero = torch.nonzero(torch.abs(positional[:, col]) > 1e-12, as_tuple=False).flatten()
        if nonzero.numel() > 0 and positional[nonzero[0], col] < 0:
            positional[:, col] *= -1

    if positional.shape[1] < pos_dim:
        padding = torch.zeros((num_nodes, pos_dim - positional.shape[1]), dtype=torch.float)
        positional = torch.cat([positional, padding], dim=1)
    return positional


def build_structural_positional_encoding(num_nodes: int, edge_index: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [
            compute_laplacian_positional_encoding(num_nodes, edge_index, pos_dim=8),
            compute_path_structural_features(num_nodes, edge_index),
        ],
        dim=1,
    )


def _attach_xtb_fields(graph: Data, bundle: XTBFeatureBundle) -> None:
    num_nodes = int(graph.atom_categorical.shape[0])
    num_edges = int(graph.edge_index.shape[1])
    if bundle.node_values.shape != (num_nodes, XTB_NODE_FEATURE_DIM):
        raise GraphBuildError("xTB node feature shape does not match graph")
    if bundle.edge_values.shape != (num_edges, XTB_EDGE_FEATURE_DIM):
        raise GraphBuildError("xTB edge feature shape does not match graph")

    graph.xtb_node_attr = torch.tensor(bundle.node_values, dtype=torch.float)
    graph.xtb_node_mask = torch.tensor(bundle.node_mask, dtype=torch.bool)
    graph.xtb_edge_attr = torch.tensor(bundle.edge_values, dtype=torch.float)
    graph.xtb_edge_mask = torch.tensor(bundle.edge_mask, dtype=torch.bool)
    graph.xtb_global_attr = torch.tensor(bundle.global_values, dtype=torch.float)
    graph.xtb_global_mask = torch.tensor(bundle.global_mask, dtype=torch.bool)
    graph.xtb_quality = torch.tensor(bundle.quality, dtype=torch.float).reshape(
        1,
        XTB_QUALITY_DIM,
    )
    graph.xtb_status_code = torch.tensor([bundle.status_code], dtype=torch.long)
    graph.xtb_status = bundle.status


def ensure_explicit_num_nodes(
    graph: Data,
    *,
    expected_key: str = "",
) -> Data:
    """Ensure graph.num_nodes is explicitly set and matches atom_categorical."""
    if not isinstance(graph, Data):
        raise GraphCacheValidationError(
            f"Cached graph {expected_key or '<unknown>'} must be a torch_geometric.data.Data object"
        )
    atom_categorical = getattr(graph, "atom_categorical", None)
    if not isinstance(atom_categorical, torch.Tensor) or atom_categorical.ndim != 2:
        raise GraphCacheValidationError(
            f"Cannot infer node count from atom_categorical: key={expected_key or '<unknown>'}"
        )
    feature_num_nodes = int(atom_categorical.shape[0])
    explicit_num_nodes = graph["num_nodes"] if "num_nodes" in graph.keys() else None
    if (
        explicit_num_nodes is not None
        and int(explicit_num_nodes) != feature_num_nodes
    ):
        raise GraphCacheValidationError(
            "Cached node count differs from the number of atom feature rows: "
            f"key={expected_key or '<unknown>'}, "
            f"num_nodes={explicit_num_nodes}, atom_rows={feature_num_nodes}"
        )
    graph.num_nodes = feature_num_nodes
    return graph
def attach_electronic_fields(
    graph: Data,
    mol: Chem.Mol,
    xtb_bundle: XTBFeatureBundle,
    collapsed_gasteiger: CollapsedCharges,
) -> Data:
    num_nodes = int(graph.atom_categorical.shape[0])
    gasteiger_attr = torch.zeros(
        (num_nodes, GASTEIGER_FEATURE_DIM),
        dtype=torch.float,
    )
    gasteiger_mask = torch.zeros_like(gasteiger_attr, dtype=torch.bool)
    if (
        collapsed_gasteiger.valid
        and collapsed_gasteiger.heavy.shape == (num_nodes,)
        and collapsed_gasteiger.attached_h.shape == (num_nodes,)
    ):
        values = np.column_stack(
            (collapsed_gasteiger.heavy, collapsed_gasteiger.attached_h)
        )
        if np.isfinite(values).all():
            gasteiger_attr = torch.tensor(values, dtype=torch.float)
            gasteiger_mask.fill_(True)

    graph.gasteiger_attr = gasteiger_attr
    graph.gasteiger_mask = gasteiger_mask
    _attach_xtb_fields(graph, xtb_bundle)
    graph.electronic_feature_schema_version = ELECTRONIC_FEATURE_SCHEMA_VERSION
    return graph

def build_molecular_graph(
    smiles: str,
    graph_key: str | None = None,
    graph_role: str = "molecule",
    xtb_records=None,
) -> Data:
    normalization = normalize_smiles(smiles)
    if not normalization.valid or normalization.canonical is None:
        raise GraphBuildError(
            f"Cannot build graph: SMILES normalization failed: error={normalization.error}, raw={normalization.raw!r}"
        )
    canonical_smiles = normalization.canonical
    mol = smiles_to_mol(canonical_smiles)
    collapsed_gasteiger = compute_gasteiger_charge_features(mol)
    atom_categorical, atom_continuous, atom_flags = atom_structured_tensors(mol)
    edge_index, bond_categorical, bond_flags = bond_structured_tensors(mol)
    struct_pos = build_structural_positional_encoding(mol.GetNumAtoms(), edge_index)
    graph = Data(
        num_nodes=mol.GetNumAtoms(),
        atom_categorical=atom_categorical,
        atom_continuous=atom_continuous,
        atom_flags=atom_flags,
        edge_index=edge_index,
        bond_categorical=bond_categorical,
        bond_flags=bond_flags,
        struct_pos=struct_pos,
        smiles=canonical_smiles,
        source_smiles=normalization.raw,
        canonical_smiles=canonical_smiles,
        rdkit_version=RDKIT_VERSION,
        graph_schema_version=GRAPH_CACHE_SCHEMA_VERSION,
        graph_key=graph_key or graph_key_for_smiles(canonical_smiles, graph_role),
        graph_role=graph_role,
    )
    record = (xtb_records or {}).get(canonical_smiles)
    xtb_bundle = (align_xtb_record(record, mol, edge_index) if record is not None
                  else XTBFeatureBundle.failed(mol.GetNumAtoms(), edge_index.shape[1], "missing"))
    return attach_electronic_fields(
        graph,
        mol,
        xtb_bundle,
        collapsed_gasteiger,
    )


class GraphReader:
    """Load prebuilt molecular graphs and apply saved feature scalers."""

    def __init__(self, graphs, scaler_payload, architecture):
        self.graphs = graphs
        self.architecture = architecture
        names = ["xtb_node", "xtb_edge", "xtb_global"] if architecture["use_xtb_features"] else []
        if architecture.get("use_gasteiger_features", False):
            names.append("gasteiger")
        self.scalers = {
            name: RobustMaskedScaler(**{
                key: scaler_payload[name][key] for key in ("center", "scale", "clip")
            }) for name in names
        }

    def get_graph(self, smiles, *, graph_key, graph_role):
        graph = self.graphs[graph_key].clone()
        graph.graph_key = graph_key
        graph.graph_role = graph_role
        for name, scaler in self.scalers.items():
            setattr(graph, name + "_attr", scaler.transform(
                getattr(graph, name + "_attr"), getattr(graph, name + "_mask")))
        return graph

