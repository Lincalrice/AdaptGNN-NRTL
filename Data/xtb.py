"""Align xTB descriptors and explicit-hydrogen charges to heavy-atom graph order."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges
XTB_NODE_FEATURE_NAMES = (
    "heavy_charge",
    "attached_h_charge",
    "covcn",
    "log1p_c6aa",
    "log1p_alpha",
    "total_wbo",
)
XTB_EDGE_FEATURE_NAMES = ("wbo",)
XTB_GLOBAL_FEATURE_NAMES = (
    "homo_ev",
    "lumo_ev",
    "gap_ev",
    "dipole_debye",
    "molecular_c6",
    "molecular_c8",
    "molecular_alpha",
    "total_energy_eh",
    "electronic_energy_eh",
)
XTB_QUALITY_NAMES = (
    "charge_sum_error",
    "wbo_coverage",
    "mapping_completeness",
    "optimization_converged",
    "supported_elements",
)
XTB_STATUS_FAILED = 0
XTB_STATUS_SINGLE_POINT = 1
XTB_STATUS_OPT_CONVERGED = 2
XTB_SINGLE_POINT_FALLBACK_REASON = (
    "geometry optimization did not converge; single-point fallback used"
)
HIGH_CONFIDENCE_ELEMENTS = frozenset(
    {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
)
_CHARGE_SUM_TOLERANCE = 1e-4
_XTB_STATUS_NAMES = {
    XTB_STATUS_FAILED: "failed",
    XTB_STATUS_SINGLE_POINT: "single_point",
    XTB_STATUS_OPT_CONVERGED: "opt_converged",
}


class XTBDataError(ValueError):
    pass


class XTBAlignmentError(XTBDataError):
    pass


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value,
        (bool, np.bool_),
    )


def _object_array(value: Any, *, name: str) -> np.ndarray:
    try:
        return np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular array") from exc


def _float64_array(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    raw = _object_array(value, name=name)
    if shape is not None and raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}")
    if any(not _is_real_number(item) for item in raw.flat):
        raise ValueError(f"{name} must contain only JSON numeric values")
    values = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    values.setflags(write=False)
    return values


def _int64_array(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    raw = _object_array(value, name=name)
    if shape is not None and raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}")
    if any(
        not isinstance(item, (int, np.integer))
        or isinstance(item, (bool, np.bool_))
        for item in raw.flat
    ):
        raise ValueError(f"{name} must contain only integer values")
    values = np.array(raw, dtype=np.int64, copy=True)
    values.setflags(write=False)
    return values


def _bool_array(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    raw = _object_array(value, name=name)
    if shape is not None and raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}")
    if any(not isinstance(item, (bool, np.bool_)) for item in raw.flat):
        raise ValueError(f"{name} must contain only boolean values")
    values = np.array(raw, dtype=np.bool_, copy=True)
    values.setflags(write=False)
    return values


def _validate_status(status_code: Any, status: Any) -> tuple[int, str]:
    if (
        not isinstance(status_code, (int, np.integer))
        or isinstance(status_code, (bool, np.bool_))
    ):
        raise ValueError("xTB status_code must be an integer")
    code = int(status_code)
    expected = _XTB_STATUS_NAMES.get(code)
    if expected is None or status != expected:
        raise ValueError(f"invalid xTB status pair: {status_code!r}/{status!r}")
    return code, expected


def build_explicit_to_run_heavy(mol_with_h: Chem.Mol) -> np.ndarray:
    heavy_indices = [
        atom.GetIdx() for atom in mol_with_h.GetAtoms() if atom.GetAtomicNum() != 1
    ]
    heavy_positions = {
        atom_index: position for position, atom_index in enumerate(heavy_indices)
    }
    mapping = np.empty(mol_with_h.GetNumAtoms(), dtype=np.int64)
    for atom in mol_with_h.GetAtoms():
        atom_index = atom.GetIdx()
        if atom.GetAtomicNum() != 1:
            mapping[atom_index] = heavy_positions[atom_index]
            continue
        heavy_neighbors = [
            neighbor.GetIdx()
            for neighbor in atom.GetNeighbors()
            if neighbor.GetAtomicNum() != 1
        ]
        if len(atom.GetNeighbors()) != 1 or len(heavy_neighbors) != 1:
            raise ValueError(
                f"explicit hydrogen {atom_index} does not have one unique heavy parent"
            )
        mapping[atom_index] = heavy_positions[heavy_neighbors[0]]
    mapping.setflags(write=False)
    return mapping


@dataclass(frozen=True)
class XTBRawRecord:
    run_smiles: str
    explicit_symbols: tuple[str, ...]
    explicit_charges: np.ndarray
    atomic_properties: np.ndarray
    explicit_to_run_heavy: np.ndarray
    wbo_pairs: Mapping[tuple[int, int], float]
    global_values: np.ndarray
    global_mask: np.ndarray
    status_code: int
    status: str
    atomic_property_mask: np.ndarray | None = None
    wbo_available: bool = True
    xtbout_json_available: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.run_smiles, str) or not self.run_smiles.strip():
            raise ValueError("run_smiles must be a non-empty string")
        run_mol = Chem.MolFromSmiles(self.run_smiles)
        if run_mol is None:
            raise ValueError("run_smiles is not a valid SMILES")
        run_mol_h = Chem.AddHs(Chem.Mol(run_mol))

        if not isinstance(self.explicit_symbols, (tuple, list)) or any(
            not isinstance(symbol, str) or not symbol
            for symbol in self.explicit_symbols
        ):
            raise ValueError("explicit_symbols must be a sequence of element symbols")
        symbols = tuple(self.explicit_symbols)
        expected_symbols = tuple(atom.GetSymbol() for atom in run_mol_h.GetAtoms())
        if symbols != expected_symbols:
            raise ValueError("explicit_symbols do not match run_smiles atom order")
        explicit_count = len(symbols)

        charges = _float64_array(
            self.explicit_charges,
            name="explicit_charges",
            shape=(explicit_count,),
        )
        atomic_properties = _float64_array(
            self.atomic_properties,
            name="atomic_properties",
            shape=(explicit_count, 4),
        )
        raw_atomic_property_mask = (
            np.ones((explicit_count, 4), dtype=np.bool_)
            if self.atomic_property_mask is None
            else self.atomic_property_mask
        )
        atomic_property_mask = _bool_array(
            raw_atomic_property_mask,
            name="atomic_property_mask",
            shape=(explicit_count, 4),
        )
        if np.any(atomic_properties[~atomic_property_mask] != 0.0):
            raise ValueError("masked atomic-property values must be zero")
        explicit_to_run_heavy = _int64_array(
            self.explicit_to_run_heavy,
            name="explicit_to_run_heavy",
            shape=(explicit_count,),
        )
        expected_mapping = build_explicit_to_run_heavy(run_mol_h)
        if not np.array_equal(explicit_to_run_heavy, expected_mapping):
            raise ValueError("explicit_to_run_heavy does not match run atom adjacency")

        if not isinstance(self.wbo_pairs, Mapping):
            raise ValueError("wbo_pairs must be a mapping")
        if not isinstance(self.wbo_available, (bool, np.bool_)):
            raise ValueError("wbo_available must be boolean")
        if not isinstance(self.xtbout_json_available, (bool, np.bool_)):
            raise ValueError("xtbout_json_available must be boolean")
        wbo_pairs: dict[tuple[int, int], float] = {}
        for pair, raw_value in sorted(self.wbo_pairs.items()):
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or any(
                    not isinstance(index, (int, np.integer))
                    or isinstance(index, (bool, np.bool_))
                    for index in pair
                )
            ):
                raise ValueError("WBO keys must be integer index pairs")
            atom_i, atom_j = (int(pair[0]), int(pair[1]))
            if not (0 <= atom_i < atom_j < explicit_count):
                raise ValueError("WBO pair indices must be sorted and in range")
            if not _is_real_number(raw_value) or not math.isfinite(float(raw_value)):
                raise ValueError("WBO values must be finite numbers")
            wbo_pairs[(atom_i, atom_j)] = float(raw_value)

        global_values = _float64_array(
            self.global_values,
            name="global_values",
            shape=(1, len(XTB_GLOBAL_FEATURE_NAMES)),
        )
        global_mask = _bool_array(
            self.global_mask,
            name="global_mask",
            shape=(1, len(XTB_GLOBAL_FEATURE_NAMES)),
        )
        if np.any(global_values[~global_mask] != 0.0):
            raise ValueError("masked global values must be zero")

        code, status = _validate_status(self.status_code, self.status)
        if code == XTB_STATUS_FAILED:
            raise ValueError("raw xTB records cannot have failed status")
        if code == XTB_STATUS_SINGLE_POINT and global_mask.any():
            raise ValueError(
                "single-point raw records cannot expose global features"
            )
        object.__setattr__(self, "run_smiles", self.run_smiles.strip())
        object.__setattr__(self, "explicit_symbols", symbols)
        object.__setattr__(self, "explicit_charges", charges)
        object.__setattr__(self, "atomic_properties", atomic_properties)
        object.__setattr__(self, "atomic_property_mask", atomic_property_mask)
        object.__setattr__(self, "explicit_to_run_heavy", explicit_to_run_heavy)
        object.__setattr__(self, "wbo_pairs", MappingProxyType(wbo_pairs))
        object.__setattr__(self, "wbo_available", bool(self.wbo_available))
        object.__setattr__(
            self,
            "xtbout_json_available",
            bool(self.xtbout_json_available),
        )
        object.__setattr__(self, "global_values", global_values)
        object.__setattr__(self, "global_mask", global_mask)
        object.__setattr__(self, "status_code", code)
        object.__setattr__(self, "status", status)

    @classmethod
    def from_cache_entry(cls, entry: Any) -> "XTBRawRecord":
        if not isinstance(entry, dict):
            raise ValueError("xTB cache entry must be an object")
        required = {
            "run_smiles",
            "explicit_symbols",
            "explicit_charges",
            "atomic_properties",
            "explicit_to_run_heavy",
            "wbo_pairs",
            "global_values",
            "global_mask",
            "status_code",
            "status",
        }
        missing = sorted(required.difference(entry))
        if missing:
            raise ValueError(f"xTB cache entry is missing fields: {', '.join(missing)}")

        raw_pairs = entry["wbo_pairs"]
        if not isinstance(raw_pairs, list):
            raise ValueError("cached wbo_pairs must be a list")
        wbo_pairs: dict[tuple[int, int], float] = {}
        for item in raw_pairs:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError("each cached WBO pair must have three values")
            atom_i, atom_j, value = item
            if (
                not isinstance(atom_i, int)
                or isinstance(atom_i, bool)
                or not isinstance(atom_j, int)
                or isinstance(atom_j, bool)
                or not _is_real_number(value)
            ):
                raise ValueError("cached WBO pair has invalid value types")
            pair = (atom_i, atom_j)
            if pair in wbo_pairs:
                raise ValueError("cached WBO pairs contain a duplicate")
            wbo_pairs[pair] = float(value)

        try:
            return cls(
                run_smiles=entry["run_smiles"],
                explicit_symbols=entry["explicit_symbols"],
                explicit_charges=entry["explicit_charges"],
                atomic_properties=entry["atomic_properties"],
                atomic_property_mask=entry.get("atomic_property_mask"),
                explicit_to_run_heavy=entry["explicit_to_run_heavy"],
                wbo_pairs=wbo_pairs,
                wbo_available=entry.get("wbo_available", True),
                xtbout_json_available=entry.get("xtbout_json_available", True),
                global_values=entry["global_values"],
                global_mask=entry["global_mask"],
                status_code=entry["status_code"],
                status=entry["status"],
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid xTB cache entry: {exc}") from exc


@dataclass(frozen=True)
class XTBFeatureBundle:
    node_values: np.ndarray
    node_mask: np.ndarray
    edge_values: np.ndarray
    edge_mask: np.ndarray
    global_values: np.ndarray
    global_mask: np.ndarray
    status_code: int
    status: str
    quality: np.ndarray
    reason: str

    def __post_init__(self) -> None:
        raw_node_values = _object_array(self.node_values, name="node_values")
        if raw_node_values.ndim != 2 or raw_node_values.shape[1] != len(
            XTB_NODE_FEATURE_NAMES
        ):
            raise ValueError("node_values must have shape [Nnode, 6]")
        node_values = _float64_array(
            self.node_values,
            name="node_values",
            shape=raw_node_values.shape,
        )
        node_mask = _bool_array(
            self.node_mask,
            name="node_mask",
            shape=node_values.shape,
        )

        raw_edge_values = _object_array(self.edge_values, name="edge_values")
        if raw_edge_values.ndim != 2 or raw_edge_values.shape[1] != len(
            XTB_EDGE_FEATURE_NAMES
        ):
            raise ValueError("edge_values must have shape [E, 1]")
        edge_values = _float64_array(
            self.edge_values,
            name="edge_values",
            shape=raw_edge_values.shape,
        )
        edge_mask = _bool_array(
            self.edge_mask,
            name="edge_mask",
            shape=edge_values.shape,
        )
        global_values = _float64_array(
            self.global_values,
            name="global_values",
            shape=(1, len(XTB_GLOBAL_FEATURE_NAMES)),
        )
        global_mask = _bool_array(
            self.global_mask,
            name="global_mask",
            shape=global_values.shape,
        )
        quality = _float64_array(
            self.quality,
            name="quality",
            shape=(len(XTB_QUALITY_NAMES),),
        )

        for values, mask, name in (
            (node_values, node_mask, "node"),
            (edge_values, edge_mask, "edge"),
            (global_values, global_mask, "global"),
        ):
            if np.any(values[~mask] != 0.0):
                raise ValueError(f"masked {name} values must be zero")
        if quality[0] < 0.0 or not 0.0 <= quality[1] <= 1.0:
            raise ValueError("xTB quality values are outside their valid ranges")
        if any(value not in (0.0, 1.0) for value in quality[2:]):
            raise ValueError("xTB quality flags must be zero or one")

        code, status = _validate_status(self.status_code, self.status)
        if not isinstance(self.reason, str):
            raise ValueError("xTB bundle reason must be a string")
        if code == XTB_STATUS_FAILED:
            if not self.reason.strip():
                raise ValueError("failed xTB bundles require a non-empty reason")
            if node_mask.any() or edge_mask.any() or global_mask.any():
                raise ValueError("failed xTB bundles must have all masks false")
            if np.any(quality != 0.0):
                raise ValueError("failed xTB bundles must have all-zero quality")
        if code == XTB_STATUS_SINGLE_POINT:
            if not self.reason.strip():
                raise ValueError(
                    "single-point xTB bundles require a non-empty reason"
                )
            if global_mask.any():
                raise ValueError(
                    "single-point xTB bundles cannot expose global features"
                )

        object.__setattr__(self, "node_values", node_values)
        object.__setattr__(self, "node_mask", node_mask)
        object.__setattr__(self, "edge_values", edge_values)
        object.__setattr__(self, "edge_mask", edge_mask)
        object.__setattr__(self, "global_values", global_values)
        object.__setattr__(self, "global_mask", global_mask)
        object.__setattr__(self, "quality", quality)
        object.__setattr__(self, "status_code", code)
        object.__setattr__(self, "status", status)

    @classmethod
    def failed(
        cls,
        num_nodes: int,
        num_edges: int,
        reason: str,
    ) -> "XTBFeatureBundle":
        if (
            not isinstance(num_nodes, int)
            or isinstance(num_nodes, bool)
            or num_nodes < 0
            or not isinstance(num_edges, int)
            or isinstance(num_edges, bool)
            or num_edges < 0
        ):
            raise ValueError("num_nodes and num_edges must be non-negative integers")
        return cls(
            node_values=np.zeros((num_nodes, len(XTB_NODE_FEATURE_NAMES))),
            node_mask=np.zeros(
                (num_nodes, len(XTB_NODE_FEATURE_NAMES)),
                dtype=np.bool_,
            ),
            edge_values=np.zeros((num_edges, len(XTB_EDGE_FEATURE_NAMES))),
            edge_mask=np.zeros(
                (num_edges, len(XTB_EDGE_FEATURE_NAMES)),
                dtype=np.bool_,
            ),
            global_values=np.zeros((1, len(XTB_GLOBAL_FEATURE_NAMES))),
            global_mask=np.zeros(
                (1, len(XTB_GLOBAL_FEATURE_NAMES)),
                dtype=np.bool_,
            ),
            status_code=XTB_STATUS_FAILED,
            status="failed",
            quality=np.zeros(len(XTB_QUALITY_NAMES)),
            reason=reason,
        )


def _single_atom_match(
    run_mol: Chem.Mol,
    graph_mol: Chem.Mol,
    *,
    use_chirality: bool,
) -> tuple[int, ...]:
    parameters = Chem.SubstructMatchParameters()
    parameters.useChirality = use_chirality
    return tuple(
        int(index)
        for index in graph_mol.GetSubstructMatch(run_mol, parameters)
    )


def build_run_to_graph_mapping(
    run_mol: Chem.Mol,
    graph_mol: Chem.Mol,
) -> tuple[int, ...]:
    run_atom_count = run_mol.GetNumAtoms()
    graph_atom_count = graph_mol.GetNumAtoms()
    if run_atom_count != graph_atom_count:
        raise ValueError("run and graph molecules have different atom counts")
    if run_mol.GetNumBonds() != graph_mol.GetNumBonds():
        raise ValueError("run and graph molecules have different bond counts")
    if run_atom_count == 0:
        return ()

    mapping = _single_atom_match(
        run_mol,
        graph_mol,
        use_chirality=True,
    )
    if not mapping:
        mapping = _single_atom_match(
            run_mol,
            graph_mol,
            use_chirality=False,
        )
    if not mapping:
        raise ValueError("run and graph molecules are not isomorphic")

    if (
        len(mapping) != run_atom_count
        or len(set(mapping)) != graph_atom_count
        or sorted(mapping) != list(range(graph_atom_count))
    ):
        raise ValueError("atom mapping is not a complete one-to-one mapping")
    return mapping


@dataclass(frozen=True)
class CollapsedCharges:
    heavy: np.ndarray
    attached_h: np.ndarray
    all_explicit: np.ndarray
    charge_sum_error: float
    mapping_complete: bool
    valid: bool

    def __post_init__(self) -> None:
        for field_name in ("heavy", "attached_h", "all_explicit"):
            values = np.array(
                getattr(self, field_name),
                dtype=np.float64,
                copy=True,
            )
            values.setflags(write=False)
            object.__setattr__(self, field_name, values)


def collapse_explicit_hydrogen_charges(
    mol_with_h: Chem.Mol,
    charges: Any,
    formal_charge: float,
) -> CollapsedCharges:
    values = np.array(charges, dtype=np.float64, copy=True)
    heavy_indices = [
        atom.GetIdx() for atom in mol_with_h.GetAtoms() if atom.GetAtomicNum() != 1
    ]
    heavy_positions = {
        atom_index: position for position, atom_index in enumerate(heavy_indices)
    }
    heavy = np.zeros(len(heavy_indices), dtype=np.float64)
    attached_h = np.zeros(len(heavy_indices), dtype=np.float64)

    expected_atom_count = mol_with_h.GetNumAtoms()
    vector_complete = values.ndim == 1 and values.shape[0] == expected_atom_count
    mapping_complete = vector_complete

    if vector_complete:
        heavy[:] = values[heavy_indices]
        for atom in mol_with_h.GetAtoms():
            if atom.GetAtomicNum() != 1:
                continue
            heavy_neighbors = [
                neighbor.GetIdx()
                for neighbor in atom.GetNeighbors()
                if neighbor.GetAtomicNum() != 1
            ]
            if len(atom.GetNeighbors()) != 1 or len(heavy_neighbors) != 1:
                mapping_complete = False
                continue
            attached_h[heavy_positions[heavy_neighbors[0]]] += values[atom.GetIdx()]

    charge_sum_error = abs(float(values.sum()) - float(formal_charge))
    finite = bool(np.isfinite(values).all()) and np.isfinite(charge_sum_error)
    valid = bool(
        mapping_complete
        and finite
        and charge_sum_error <= _CHARGE_SUM_TOLERANCE
    )
    return CollapsedCharges(
        heavy=heavy,
        attached_h=attached_h,
        all_explicit=values,
        charge_sum_error=charge_sum_error,
        mapping_complete=bool(mapping_complete),
        valid=valid,
    )


def compute_gasteiger_charge_features(mol: Chem.Mol) -> CollapsedCharges:
    mol_with_h = Chem.AddHs(Chem.Mol(mol))
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol_with_h)
        charges = np.array(
            [
                float(atom.GetProp("_GasteigerCharge"))
                for atom in mol_with_h.GetAtoms()
            ],
            dtype=np.float64,
        )
    except Exception:
        charges = np.full(mol_with_h.GetNumAtoms(), np.nan, dtype=np.float64)

    return collapse_explicit_hydrogen_charges(
        mol_with_h,
        charges,
        formal_charge=Chem.GetFormalCharge(mol_with_h),
    )


def _edge_count_hint(edge_index: Any) -> int:
    shape = getattr(edge_index, "shape", None)
    if shape is None or len(shape) != 2:
        return 0
    try:
        return int(shape[1]) if int(shape[0]) == 2 and int(shape[1]) >= 0 else 0
    except (TypeError, ValueError):
        return 0


def _normalize_edge_index(edge_index: Any) -> np.ndarray:
    if hasattr(edge_index, "detach"):
        raw_value = edge_index.detach().cpu().numpy()
    else:
        raw_value = edge_index
    try:
        raw = _object_array(raw_value, name="edge_index")
    except ValueError as exc:
        raise XTBAlignmentError(str(exc)) from exc
    if raw.ndim != 2 or raw.shape[0] != 2:
        raise XTBAlignmentError("edge_index must have shape [2, E]")
    if any(
        not isinstance(index, (int, np.integer))
        or isinstance(index, (bool, np.bool_))
        for index in raw.flat
    ):
        raise XTBAlignmentError("edge_index must contain only integer indices")
    return np.array(raw, dtype=np.int64, copy=True)


def _run_heavy_explicit_indices(record: XTBRawRecord, heavy_count: int) -> np.ndarray:
    result = np.full(heavy_count, -1, dtype=np.int64)
    for explicit_index, symbol in enumerate(record.explicit_symbols):
        if symbol == "H":
            continue
        heavy_position = int(record.explicit_to_run_heavy[explicit_index])
        if not 0 <= heavy_position < heavy_count or result[heavy_position] >= 0:
            raise XTBAlignmentError(
                "raw heavy-to-explicit mapping is not one-to-one"
            )
        result[heavy_position] = explicit_index
    if np.any(result < 0):
        raise XTBAlignmentError("raw heavy-to-explicit mapping is incomplete")
    return result


def align_xtb_record(
    record: XTBRawRecord,
    graph_mol: Chem.Mol,
    edge_index: Any,
) -> XTBFeatureBundle:
    num_nodes = graph_mol.GetNumAtoms() if isinstance(graph_mol, Chem.Mol) else 0
    num_edges = _edge_count_hint(edge_index)
    try:
        if not isinstance(record, XTBRawRecord):
            raise XTBAlignmentError("record must be an XTBRawRecord")
        if not isinstance(graph_mol, Chem.Mol):
            raise XTBAlignmentError("graph_mol must be an RDKit Mol")
        edges = _normalize_edge_index(edge_index)
        num_edges = edges.shape[1]
        if any(atom.GetAtomicNum() == 1 for atom in graph_mol.GetAtoms()):
            raise XTBAlignmentError("graph_mol must use heavy-atom graph order")

        run_mol = Chem.MolFromSmiles(record.run_smiles)
        if run_mol is None:
            raise XTBAlignmentError("raw run_smiles cannot be parsed")
        if any(atom.GetAtomicNum() == 1 for atom in run_mol.GetAtoms()):
            raise XTBAlignmentError("raw run_smiles must use heavy-atom order")
        try:
            run_to_graph = build_run_to_graph_mapping(run_mol, graph_mol)
        except ValueError as exc:
            raise XTBAlignmentError(str(exc)) from exc
        inverse_mapping = np.full(num_nodes, -1, dtype=np.int64)
        for run_index, graph_index in enumerate(run_to_graph):
            inverse_mapping[graph_index] = run_index
        if np.any(inverse_mapping < 0):
            raise XTBAlignmentError("run-to-graph mapping is incomplete")

        run_mol_h = Chem.AddHs(Chem.Mol(run_mol))
        collapsed = collapse_explicit_hydrogen_charges(
            run_mol_h,
            record.explicit_charges,
            formal_charge=Chem.GetFormalCharge(run_mol),
        )
        heavy_explicit = _run_heavy_explicit_indices(record, run_mol.GetNumAtoms())
        mapping_complete = bool(
            collapsed.mapping_complete
            and len(run_to_graph) == num_nodes
            and sorted(run_to_graph) == list(range(num_nodes))
        )
        charge_sum_error = float(collapsed.charge_sum_error)
        if not math.isfinite(charge_sum_error) or charge_sum_error < 0.0:
            safe_charge_sum_error = 1_000_000.0
        else:
            safe_charge_sum_error = charge_sum_error
        charge_valid = bool(
            mapping_complete
            and math.isfinite(charge_sum_error)
            and charge_sum_error <= _CHARGE_SUM_TOLERANCE
        )

        unsupported_elements = sorted(
            set(record.explicit_symbols).difference(HIGH_CONFIDENCE_ELEMENTS)
        )
        supported_elements = not unsupported_elements
        node_values = np.zeros(
            (num_nodes, len(XTB_NODE_FEATURE_NAMES)),
            dtype=np.float64,
        )
        node_mask = np.zeros(node_values.shape, dtype=np.bool_)

        for run_index, graph_index in enumerate(run_to_graph):
            explicit_index = int(heavy_explicit[run_index])
            if charge_valid:
                node_values[graph_index, 0] = collapsed.heavy[run_index]
                node_values[graph_index, 1] = collapsed.attached_h[run_index]
                node_mask[graph_index, :2] = True

            covcn, _table_charge, c6aa, alpha = record.atomic_properties[
                explicit_index
            ]
            if (
                record.atomic_property_mask[explicit_index, 0]
                and math.isfinite(float(covcn))
                and covcn >= 0.0
            ):
                node_values[graph_index, 2] = covcn
                node_mask[graph_index, 2] = True
            if (
                record.atomic_property_mask[explicit_index, 2]
                and math.isfinite(float(c6aa))
                and c6aa > 0.0
            ):
                transformed = math.log1p(float(c6aa))
                if math.isfinite(transformed):
                    node_values[graph_index, 3] = transformed
                    node_mask[graph_index, 3] = True
            if (
                record.atomic_property_mask[explicit_index, 3]
                and math.isfinite(float(alpha))
                and alpha > 0.0
            ):
                transformed = math.log1p(float(alpha))
                if math.isfinite(transformed):
                    node_values[graph_index, 4] = transformed
                    node_mask[graph_index, 4] = True

            if record.wbo_available:
                participating_wbo = [
                    value
                    for pair, value in record.wbo_pairs.items()
                    if explicit_index in pair and math.isfinite(value) and value >= 0.0
                ]
                try:
                    total_wbo = math.fsum(participating_wbo)
                except OverflowError:
                    total_wbo = float("inf")
                if math.isfinite(total_wbo) and total_wbo >= 0.0:
                    node_values[graph_index, 5] = total_wbo
                    node_mask[graph_index, 5] = True

        edge_values = np.zeros(
            (num_edges, len(XTB_EDGE_FEATURE_NAMES)),
            dtype=np.float64,
        )
        edge_mask = np.zeros(edge_values.shape, dtype=np.bool_)
        for edge_position, (graph_source, graph_target) in enumerate(edges.T):
            if not (
                0 <= graph_source < num_nodes and 0 <= graph_target < num_nodes
            ):
                raise XTBAlignmentError(
                    f"edge_index contains out-of-range graph edge at {edge_position}"
                )
            run_source = int(inverse_mapping[graph_source])
            run_target = int(inverse_mapping[graph_target])
            explicit_source = int(heavy_explicit[run_source])
            explicit_target = int(heavy_explicit[run_target])
            if explicit_source == explicit_target:
                continue
            pair = tuple(sorted((explicit_source, explicit_target)))
            wbo = record.wbo_pairs.get(pair)
            if (
                record.wbo_available
                and wbo is not None
                and math.isfinite(wbo)
                and wbo >= 0.0
            ):
                edge_values[edge_position, 0] = wbo
                edge_mask[edge_position, 0] = True

        raw_wbo_coverage = (
            0.0
            if not record.wbo_available
            else (
                1.0
                if num_edges == 0
                else float(np.count_nonzero(edge_mask[:, 0])) / float(num_edges)
            )
        )
        if not supported_elements:
            node_values.fill(0.0)
            node_mask.fill(False)
            edge_values.fill(0.0)
            edge_mask.fill(False)
        quality = np.array(
            [
                safe_charge_sum_error,
                raw_wbo_coverage,
                1.0 if mapping_complete else 0.0,
                1.0 if record.status_code == XTB_STATUS_OPT_CONVERGED else 0.0,
                1.0 if supported_elements else 0.0,
            ],
            dtype=np.float64,
        )
        reasons: list[str] = []
        if record.status_code == XTB_STATUS_SINGLE_POINT:
            reasons.append(XTB_SINGLE_POINT_FALLBACK_REASON)
        if not record.atomic_property_mask.any():
            reasons.append("atomic-properties-unavailable")
        elif not record.atomic_property_mask.all():
            reasons.append("atomic-properties-partial")
        if not record.wbo_available:
            reasons.append("wbo-unavailable")
        if not record.xtbout_json_available:
            reasons.append("xtbout-json-unavailable")
        if not charge_valid:
            reasons.append(f"charge-sum-error={safe_charge_sum_error:.8g}")
        if unsupported_elements:
            reasons.append(
                "unsupported-elements=" + ",".join(unsupported_elements)
            )
        reasons = list(dict.fromkeys(reasons))

        return XTBFeatureBundle(
            node_values=node_values,
            node_mask=node_mask,
            edge_values=edge_values,
            edge_mask=edge_mask,
            global_values=record.global_values,
            global_mask=record.global_mask,
            status_code=record.status_code,
            status=record.status,
            quality=quality,
            reason="; ".join(reasons),
        )
    except XTBAlignmentError as exc:
        return XTBFeatureBundle.failed(
            num_nodes,
            num_edges,
            f"alignment-failed: {exc}",
        )
