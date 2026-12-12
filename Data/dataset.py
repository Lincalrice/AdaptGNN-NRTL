"""Encode activity and tie-line rows and collate role-specific molecular graph batches."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from Data.graph_keys import graph_key_for_smiles, resolve_graph_smiles

from Data.graphs import ensure_explicit_num_nodes, text_or_empty

COMPONENT_TYPE_TO_ID = {
    "padding": 0,
    "neutral": 1,
    "ionic_liquid": 2,
    "deep_eutectic_solvent": 3,
}
EMBEDDING_BRANCH_TO_ID = {
    "padding": 0,
    "neutral_encoder": 1,
    "ionic_liquid_encoder": 2,
    "deep_eutectic_solvent_encoder": 3,
}
OBSERVATION_TYPE_TO_ID = {"unknown": 0, "idac": 1, "finite_gamma": 2}
EQUILIBRIUM_TYPE_TO_ID = {"unknown": 0, "lle_tieline": 1, "binary_lle_tieline": 2}
COMPOSITION_OBSERVATION_STATUS_TO_ID = {
    "missing_or_padding": 0,
    "exact_positive": 1,
    "below_detection_limit": 2,
    "reported_zero_without_limit": 3,
}

class _TupleRowView:

    __slots__ = ("_columns", "_index")

    def __init__(self, columns: dict[str, Any], index: int) -> None:
        self._columns = columns
        self._index = index

    def get(self, name: str, default: Any = None) -> Any:
        column = self._columns.get(name)
        return default if column is None else column[self._index]


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}


def number_or_nan(value: Any) -> float:
    if is_missing(value):
        return math.nan
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def int_or_zero(value: Any) -> int:
    number = number_or_nan(value)
    if math.isnan(number):
        return 0
    return int(number)


def json_object(value: Any) -> dict[str, Any]:
    if is_missing(value):
        return {}
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def json_list(value: Any) -> list[dict[str, Any]]:
    if is_missing(value):
        return []
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def vector_from_x_json(payload: Any, n_components: int) -> list[float]:
    values = json_object(payload)
    return [number_or_nan(values.get(f"x{index + 1}")) for index in range(n_components)]


def bool_or_default(value: Any, default: bool = False) -> bool:
    if is_missing(value):
        return bool(default)
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    return bool(default)


def _normalize_composition_vector(values: list[float]) -> list[float] | None:
    if not values or any(not math.isfinite(value) or value < 0.0 for value in values):
        return None
    total = sum(values)
    if total <= 0.0:
        return None
    return [value / total for value in values]


def _infer_feed_phase1_fraction(
    feed_x: list[float],
    phase1_x: list[float],
    phase2_x: list[float],
) -> float:
    direction = [left - right for left, right in zip(phase1_x, phase2_x)]
    denominator = sum(value * value for value in direction)
    if denominator <= 1e-20:
        return 0.5
    numerator = sum(
        (feed_value - right) * direction_value
        for feed_value, right, direction_value in zip(feed_x, phase2_x, direction)
    )
    return min(1.0, max(0.0, numerator / denominator))


def resolve_tieline_feed_row(
    row: pd.Series,
    phase1_x: list[float],
    phase2_x: list[float],
    n_components: int,
) -> dict[str, Any]:
    """Resolve an explicit feed or construct the canonical midpoint feed."""

    explicit_feed = _normalize_composition_vector(
        vector_from_x_json(row.get("feed_x_json"), n_components)
    )
    if explicit_feed is None:
        explicit_feed = _normalize_composition_vector(
            [number_or_nan(row.get(f"component_{index + 1}_x")) for index in range(n_components)]
        )

    normalized_phase1 = _normalize_composition_vector(phase1_x)
    normalized_phase2 = _normalize_composition_vector(phase2_x)
    if normalized_phase1 is None or normalized_phase2 is None:
        if explicit_feed is None:
            raise ValueError(
                f"Tie-line sample {row.get('sample_id')!r} requires either feed_x_json "
                "or valid phase1_x_json and phase2_x_json"
            )
        return {
            "feed_x": explicit_feed,
            "feed_source": text_or_empty(row.get("feed_source")) or "reported_feed",
            "feed_phase1_fraction": 0.5,
            "feed_phase_fraction_source": "unlabeled_feed",
            "feed_tieline_residual": math.nan,
            "feed_on_tieline": False,
        }

    if explicit_feed is None:
        feed_x = [
            0.5 * left + 0.5 * right
            for left, right in zip(normalized_phase1, normalized_phase2)
        ]
        phase1_fraction = 0.5
        feed_source = "constructed_tieline_midpoint"
        fraction_source = "constructed_midpoint"
    else:
        feed_x = explicit_feed
        phase1_fraction = number_or_nan(row.get("feed_phase1_fraction"))
        if not math.isfinite(phase1_fraction) or not 0.0 <= phase1_fraction <= 1.0:
            metadata = json_object(row.get("metadata_json"))
            phase1_fraction = number_or_nan(metadata.get("phase_a_fraction"))
        if not math.isfinite(phase1_fraction) or not 0.0 <= phase1_fraction <= 1.0:
            phase1_fraction = _infer_feed_phase1_fraction(
                feed_x,
                normalized_phase1,
                normalized_phase2,
            )
            fraction_source = "inferred_lever_rule"
        else:
            fraction_source = (
                text_or_empty(row.get("feed_phase_fraction_source"))
                or "reported_phase_fraction"
            )
            reconstructed_from_reported_fraction = [
                phase1_fraction * left + (1.0 - phase1_fraction) * right
                for left, right in zip(normalized_phase1, normalized_phase2)
            ]
            reported_fraction_residual = max(
                abs(value - expected)
                for value, expected in zip(feed_x, reconstructed_from_reported_fraction)
            )
            if reported_fraction_residual > 1e-6:
                phase1_fraction = _infer_feed_phase1_fraction(
                    feed_x,
                    normalized_phase1,
                    normalized_phase2,
                )
                fraction_source = "inferred_lever_rule"
        feed_source = text_or_empty(row.get("feed_source")) or "reported_feed"

    reconstructed = [
        phase1_fraction * left + (1.0 - phase1_fraction) * right
        for left, right in zip(normalized_phase1, normalized_phase2)
    ]
    residual = max(abs(value - expected) for value, expected in zip(feed_x, reconstructed))
    return {
        "feed_x": feed_x,
        "feed_source": feed_source,
        "feed_phase1_fraction": phase1_fraction,
        "feed_phase_fraction_source": fraction_source,
        "feed_tieline_residual": residual,
        "feed_on_tieline": residual <= 1e-6,
    }


def _explicit_observation_status(payload: Any, n_components: int) -> list[int | None]:
    values = json_object(payload)
    output: list[int | None] = []
    for index in range(n_components):
        value = values.get(f"x{index + 1}")
        if is_missing(value):
            output.append(None)
            continue
        if isinstance(value, str):
            status = COMPOSITION_OBSERVATION_STATUS_TO_ID.get(value.strip().lower())
        else:
            try:
                status = int(value)
            except (TypeError, ValueError):
                status = None
        if status not in COMPOSITION_OBSERVATION_STATUS_TO_ID.values():
            raise ValueError(f"Unknown composition observation status: {value!r}")
        output.append(status)
    return output


def composition_observation_status(
    values: list[float],
    detection_limits: list[float] | None = None,
    explicit_status: list[int | None] | None = None,
) -> list[int]:
    if detection_limits is None:
        detection_limits = [math.nan] * len(values)
    if explicit_status is None:
        explicit_status = [None] * len(values)
    if len(detection_limits) != len(values) or len(explicit_status) != len(values):
        raise ValueError("Composition, detection limits and observation statuses must have equal lengths")

    output: list[int] = []
    for value, detection_limit, status in zip(values, detection_limits, explicit_status):
        if status is not None:
            output.append(int(status))
            continue
        value = number_or_nan(value)
        detection_limit = number_or_nan(detection_limit)
        if not math.isfinite(value):
            output.append(COMPOSITION_OBSERVATION_STATUS_TO_ID["missing_or_padding"])
            continue
        if value < 0.0:
            raise ValueError(f"Negative mole fraction: {value}")
        if math.isfinite(detection_limit) and detection_limit > 0.0 and value <= detection_limit:
            output.append(COMPOSITION_OBSERVATION_STATUS_TO_ID["below_detection_limit"])
        elif value > 0.0:
            output.append(COMPOSITION_OBSERVATION_STATUS_TO_ID["exact_positive"])
        else:
            output.append(
                COMPOSITION_OBSERVATION_STATUS_TO_ID[
                    "reported_zero_without_limit"
                ]
            )
    return output


def component_graph_key(component_key: str, graph_role: str, smiles: str) -> str:
    return graph_key_for_smiles(smiles, graph_role)


def component_graph_specs(component: dict[str, Any]) -> list[dict[str, str]]:
    component_type = text_or_empty(component.get("component_type")) or "neutral"
    component_key = text_or_empty(component.get("component_key"))
    if component_type == "ionic_liquid":
        specs = []
        cation_smiles = component.get("cation_smiles")
        anion_smiles = component.get("anion_smiles")
        if text_or_empty(cation_smiles):
            canonical_cation, source_cation = resolve_graph_smiles(
                cation_smiles,
                component.get("raw_cation_smiles"),
            )
            specs.append(
                {
                    "role": "cation",
                    "smiles": canonical_cation,
                    "source_smiles": source_cation,
                    "graph_key": component_graph_key(component_key, "cation", canonical_cation),
                }
            )
        if text_or_empty(anion_smiles):
            canonical_anion, source_anion = resolve_graph_smiles(
                anion_smiles,
                component.get("raw_anion_smiles"),
            )
            specs.append(
                {
                    "role": "anion",
                    "smiles": canonical_anion,
                    "source_smiles": source_anion,
                    "graph_key": component_graph_key(component_key, "anion", canonical_anion),
                }
            )
        return specs

    if component_type == "deep_eutectic_solvent":
        specs = []
        missing_roles = []
        for role, key, raw_key in (
            ("hba", "hba_smiles", "raw_hba_smiles"),
            ("hbd", "hbd_smiles", "raw_hbd_smiles"),
        ):
            smiles = component.get(key)
            if not text_or_empty(smiles):
                missing_roles.append(role.upper())
                continue
            canonical_smiles, source_smiles = resolve_graph_smiles(
                smiles,
                component.get(raw_key),
            )
            specs.append(
                {
                    "role": role,
                    "smiles": canonical_smiles,
                    "source_smiles": source_smiles,
                    "graph_key": component_graph_key(
                        component_key,
                        role,
                        canonical_smiles,
                    ),
                }
            )
        if missing_roles:
            raise ValueError(f"Missing DES graph roles: {', '.join(missing_roles)}")
        from Data.components import des_hbd_members
        specs=[spec for spec in specs if spec["role"]!="hbd"]
        for member in des_hbd_members(component):
            canonical_smiles, source_smiles=resolve_graph_smiles(member["smiles"], None)
            specs.append({"role":"hbd","smiles":canonical_smiles,"source_smiles":source_smiles,
                          "fraction":float(member["fraction"]),
                          "graph_key":component_graph_key(component_key,"hbd",canonical_smiles)})
        return specs

    smiles = component.get("smiles")
    if not text_or_empty(smiles):
        return []
    canonical_smiles, source_smiles = resolve_graph_smiles(
        smiles,
        component.get("raw_smiles"),
    )
    return [
        {
            "role": "neutral",
            "smiles": canonical_smiles,
            "source_smiles": source_smiles,
            "graph_key": component_graph_key(component_key, "neutral", canonical_smiles),
        }
    ]


class BaseNTRLDataset(Dataset):
    def __init__(self, frame, graph_reader):
        self.df = frame.reset_index(drop=True)
        self.graph_cache = graph_reader
        self._column_positions = {name: i for i, name in enumerate(self.df.columns)}
        self._df_columns = self._df_columns_source = None
        self._df_columns_rows = -1
        self._components_by_payload = {}
        self._component_graphs_by_payload = {}
        self._prepared_graphs = {}

    def __len__(self) -> int:
        return int(len(self.df))

    def _column_arrays(self) -> dict[str, Any]:
        frame = self.df
        if (self._df_columns is None
                or self._df_columns_source is not frame
                or self._df_columns_rows != len(frame)):
            self._df_columns = {
                name: frame[name].to_numpy() for name in self._column_positions
            }
            self._df_columns_source = frame
            self._df_columns_rows = len(frame)
        return self._df_columns

    def _batched_rows(self, indices: list[int]) -> list[_TupleRowView]:
        if not indices:
            return []
        idx = np.asarray(indices)
        arrays = self._column_arrays()
        columns = {name: column[idx] for name, column in arrays.items()}
        return [_TupleRowView(columns, position)
                for position in range(idx.size)]

    def __getitems__(self, indices: list[int]) -> list[dict[str, Any]]:
        return [self._sample_from_row(row) for row in self._batched_rows(indices)]

    def _base_sample(self, row: Any) -> dict[str, Any]:
        raw_components = row.get("components_json")
        component_payload = str(raw_components)
        components = self._components_by_payload.get(component_payload)
        if components is None:
            components = json_list(raw_components)
            if components:
                self._components_by_payload[component_payload] = components
        if not components:
            raise ValueError(f"{self.task_type}: missing components_json for sample {row.get('sample_id')}")
        raw_sample_weight = row.get("sample_weight")
        if is_missing(raw_sample_weight):
            sample_weight = 1.0
        else:
            sample_weight = number_or_nan(raw_sample_weight)
            if not math.isfinite(sample_weight) or sample_weight <= 0.0:
                raise ValueError(
                    f"{self.task_type}: expected a finite positive sample_weight: "
                    f"sample_id={row.get('sample_id')!r}, value={raw_sample_weight!r}"
                )
        graphs = self._component_graphs_by_payload.get(component_payload)
        if graphs is None:
            graphs = self._component_graphs(components)
            self._component_graphs_by_payload[component_payload] = graphs
        return {
            "task_type": self.task_type,
            "sample_id": text_or_empty(row.get("sample_id")),
            "sample_weight": sample_weight,
            "system_key": text_or_empty(row.get("system_key")),
            "temperature_K": number_or_nan(row.get("temperature_K")),
            "pressure_kPa": number_or_nan(row.get("pressure_kPa")),
            "components": components,
            "graphs": graphs,
        }

    def _component_graphs(self, components: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        component_graphs: list[list[dict[str, Any]]] = []
        for component in components:
            graph_entries = []
            for spec in component_graph_specs(component):
                graph_key = spec["graph_key"]
                graph = self._prepared_graphs.get(graph_key)
                if graph is None:
                    graph = self.graph_cache.get_graph(
                        spec["source_smiles"],
                        graph_key=graph_key,
                        graph_role=spec["role"],
                    )
                    self._prepared_graphs[graph_key] = graph
                graph_entries.append(
                    {
                        **spec,
                        "graph": graph,
                    }
                )
            component_graphs.append(graph_entries)
        return component_graphs


class ActivityCoefficientDataset(BaseNTRLDataset):
    task_type = "activity_coefficient"

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._sample_from_row(self.df.iloc[index])

    def _sample_from_row(self, row: Any) -> dict[str, Any]:
        sample = self._base_sample(row)
        n_components = int_or_zero(row.get("n_components")) or len(
            sample["components"]
        )
        sample.update(
            {
                "observation_type": text_or_empty(row.get("observation_type")) or "unknown",
                "target_component_index": int_or_zero(row.get("target_component_index")),
                "composition_x": vector_from_x_json(row.get("x_json"), n_components),
                "target_ln_gamma": number_or_nan(row.get("ln_gamma")),
                "target_gamma": number_or_nan(row.get("gamma")),
            }
        )
        return sample


class TielineDataset(BaseNTRLDataset):
    task_type = "tieline_equilibrium"

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._sample_from_row(self.df.iloc[index])

    def _sample_from_row(self, row: Any) -> dict[str, Any]:
        sample = self._base_sample(row)
        n_components = int_or_zero(row.get("n_components")) or len(
            sample["components"]
        )
        phase1_x = vector_from_x_json(row.get("phase1_x_json"), n_components)
        phase2_x = vector_from_x_json(row.get("phase2_x_json"), n_components)
        mass_basis = text_or_empty(row.get("endpoint_observation_basis")) == "mass_fraction"
        sample["endpoint_mass_basis"] = mass_basis
        if mass_basis:
            masses = vector_from_x_json(row.get("endpoint_molar_masses_json"), n_components)
            if not all(math.isfinite(v) and v > 0 for v in masses):
                raise ValueError("Mass fractions require a positive molar mass for each component")
            sample["endpoint_molar_masses"] = masses
            for phase in (1, 2):
                raw_native = row.get(f"phase{phase}_native_json")
                if is_missing(raw_native):
                    continue
                native = vector_from_x_json(raw_native, n_components)
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in native) or abs(sum(native) - 1) > 1e-6:
                    raise ValueError("Invalid mass-fraction endpoints: values must be finite, nonnegative and sum to one")
                sample[f"phase{phase}_native"] = native
        phase1_detection_limit = vector_from_x_json(
            row.get("phase1_detection_limit_json"), n_components
        )
        phase2_detection_limit = vector_from_x_json(
            row.get("phase2_detection_limit_json"), n_components
        )
        sample.update(
            {
                "equilibrium_type": text_or_empty(row.get("equilibrium_type")) or "unknown",
                "phase1_x": phase1_x,
                "phase2_x": phase2_x,
                "phase1_detection_limit": phase1_detection_limit,
                "phase2_detection_limit": phase2_detection_limit,
                "phase1_observation_status": composition_observation_status(
                    phase1_x,
                    phase1_detection_limit,
                    _explicit_observation_status(
                        row.get("phase1_observation_status_json"), n_components
                    ),
                ),
                "phase2_observation_status": composition_observation_status(
                    phase2_x,
                    phase2_detection_limit,
                    _explicit_observation_status(
                        row.get("phase2_observation_status_json"), n_components
                    ),
                ),
            }
        )
        sample.update(resolve_tieline_feed_row(row, phase1_x, phase2_x, n_components))
        return sample

def pad_float_vectors(vectors: list[list[float]], pad_value: float = math.nan) -> torch.Tensor:
    if not vectors:
        return torch.empty((0, 0), dtype=torch.float)
    width = max(len(vector) for vector in vectors)
    output = torch.full((len(vectors), width), float(pad_value), dtype=torch.float)
    for row_index, vector in enumerate(vectors):
        if vector:
            output[row_index, : len(vector)] = torch.tensor(vector, dtype=torch.float)
    return output


def pad_int_vectors(vectors: list[list[int]], pad_value: int = 0) -> torch.Tensor:
    if not vectors:
        return torch.empty((0, 0), dtype=torch.long)
    width = max(len(vector) for vector in vectors)
    output = torch.full((len(vectors), width), int(pad_value), dtype=torch.long)
    for row_index, vector in enumerate(vectors):
        if vector:
            output[row_index, : len(vector)] = torch.tensor(vector, dtype=torch.long)
    return output


def component_type_tensor(samples: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    max_components = max(len(sample["components"]) for sample in samples)
    types = torch.zeros((len(samples), max_components), dtype=torch.long)
    mask = torch.zeros((len(samples), max_components), dtype=torch.bool)
    for sample_index, sample in enumerate(samples):
        for component_index, component in enumerate(sample["components"]):
            component_type = text_or_empty(component.get("component_type")) or "neutral"
            types[sample_index, component_index] = COMPONENT_TYPE_TO_ID.get(component_type, 0)
            mask[sample_index, component_index] = True
    return types, mask


def embedding_branch_tensor(samples: list[dict[str, Any]]) -> tuple[torch.Tensor, list[list[str]]]:
    max_components = max(len(sample["components"]) for sample in samples)
    branches = torch.zeros((len(samples), max_components), dtype=torch.long)
    names: list[list[str]] = []
    for sample_index, sample in enumerate(samples):
        sample_names = []
        for component_index, component in enumerate(sample["components"]):
            component_type = text_or_empty(component.get("component_type")) or "neutral"
            if component_type == "ionic_liquid":
                branch_name = "ionic_liquid_encoder"
            elif component_type == "deep_eutectic_solvent":
                branch_name = "deep_eutectic_solvent_encoder"
            else:
                branch_name = "neutral_encoder"
            branches[sample_index, component_index] = EMBEDDING_BRANCH_TO_ID[branch_name]
            sample_names.append(component_type)
        names.append(sample_names)
    return branches, names


def component_identity_names(samples: list[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            text_or_empty(component.get("component_key"))
            or text_or_empty(component.get("smiles"))
            or "unknown"
            for component in sample["components"]
        ]
        for sample in samples
    ]


def des_ratio_feature_vector(component: dict[str, Any]) -> list[float]:
    hba = number_or_nan(component.get("hba_mole_ratio"))
    hbd = number_or_nan(component.get("hbd_mole_ratio"))
    reported_ratio = number_or_nan(component.get("hbd_per_hba"))
    if math.isfinite(hba) and math.isfinite(hbd) and hba > 0.0 and hbd > 0.0:
        total = hba + hbd
        hba_fraction = hba / total
        hbd_fraction = hbd / total
        implied_ratio = hbd_fraction / hba_fraction
        if math.isfinite(reported_ratio) and not math.isclose(
            reported_ratio,
            implied_ratio,
            rel_tol=2e-8,
            abs_tol=2e-8,
        ):
            raise ValueError("hbd_per_hba differs from the DES molar ratio")
    elif math.isfinite(reported_ratio) and reported_ratio > 0.0:
        implied_ratio = reported_ratio
        hba_fraction = 1.0 / (1.0 + implied_ratio)
        hbd_fraction = 1.0 - hba_fraction
    else:
        raise ValueError("A DES component requires a positive HBA/HBD ratio")
    return [
        hba_fraction,
        hbd_fraction,
        math.log(implied_ratio),
        hba_fraction * hbd_fraction,
    ]


def collate_component_graphs(samples: list[dict[str, Any]]) -> dict[str, Any]:
    neutral_graphs = []
    cation_graphs = []
    anion_graphs = []
    hba_graphs = []
    hbd_graphs = []
    graph_lists = {
        "neutral": neutral_graphs,
        "cation": cation_graphs,
        "anion": anion_graphs,
        "hba": hba_graphs,
        "hbd": hbd_graphs,
    }
    graph_indices_by_key: dict[str, dict[str, int]] = {
        "neutral": {},
        "cation": {},
        "anion": {},
        "hba": {},
        "hbd": {},
    }
    neutral_positions = []
    ionic_positions = []
    cation_positions = []
    anion_positions = []
    des_positions = []
    hba_positions = []
    hbd_positions = []
    neutral_graph_indices = []
    cation_graph_indices = []
    anion_graph_indices = []
    hba_graph_indices = []
    hbd_graph_indices = []
    des_ratio_features = []
    hbd_pool_owner = []
    hbd_pool_weight = []
    occurrence_indices = {
        "neutral": neutral_graph_indices,
        "cation": cation_graph_indices,
        "anion": anion_graph_indices,
        "hba": hba_graph_indices,
        "hbd": hbd_graph_indices,
    }


    ensured_graph_ids: set[int] = set()

    def append_unique_graph(entry: dict[str, Any], role: str, occurrence_key: str) -> None:
        graph = entry["graph"]
        if id(graph) not in ensured_graph_ids:
            graph = ensure_explicit_num_nodes(
                graph,
                expected_key=text_or_empty(entry.get("graph_key")) or occurrence_key,
            )
            ensured_graph_ids.add(id(graph))
        graph_key = text_or_empty(entry.get("graph_key"))
        if not graph_key:
            graph_key = text_or_empty(getattr(graph, "graph_key", "")) or occurrence_key
        role_indices = graph_indices_by_key[role]
        if graph_key not in role_indices:
            role_indices[graph_key] = len(graph_lists[role])
            graph_lists[role].append(graph)
        occurrence_indices[role].append(role_indices[graph_key])

    for sample_index, sample in enumerate(samples):
        for component_index, graph_entries in enumerate(sample["graphs"]):
            roles = {entry["role"]: entry for entry in graph_entries}
            if "neutral" in roles:
                neutral_positions.append([sample_index, component_index])
                append_unique_graph(
                    roles["neutral"],
                    "neutral",
                    f"{sample_index}:{component_index}:neutral",
                )
            if "cation" in roles or "anion" in roles:
                ionic_positions.append([sample_index, component_index])
            if "cation" in roles:
                cation_positions.append([sample_index, component_index])
                append_unique_graph(
                    roles["cation"],
                    "cation",
                    f"{sample_index}:{component_index}:cation",
                )
            if "anion" in roles:
                anion_positions.append([sample_index, component_index])
                append_unique_graph(
                    roles["anion"],
                    "anion",
                    f"{sample_index}:{component_index}:anion",
                )
            if "hba" in roles or "hbd" in roles:
                if "hba" not in roles or "hbd" not in roles:
                    raise ValueError("A DES component requires both HBA and HBD graphs")
                des_positions.append([sample_index, component_index])
                des_ratio_features.append(
                    des_ratio_feature_vector(sample["components"][component_index])
                )
                hba_positions.append([sample_index, component_index])
                append_unique_graph(
                    roles["hba"],
                    "hba",
                    f"{sample_index}:{component_index}:hba",
                )
                hbd_positions.append([sample_index, component_index])
                for entry in graph_entries:
                    if entry["role"]=="hbd":
                        append_unique_graph(entry,"hbd",f"{sample_index}:{component_index}:hbd")
                        hbd_pool_owner.append(len(des_positions)-1)
                        hbd_pool_weight.append(entry.get("fraction",1.0))

    return {
        "hbd_pool_owner":torch.tensor(hbd_pool_owner,dtype=torch.long),
        "hbd_pool_weight":torch.tensor(hbd_pool_weight,dtype=torch.float),
        "neutral_graph_batch": Batch.from_data_list(neutral_graphs) if neutral_graphs else None,
        "cation_graph_batch": Batch.from_data_list(cation_graphs) if cation_graphs else None,
        "anion_graph_batch": Batch.from_data_list(anion_graphs) if anion_graphs else None,
        "hba_graph_batch": Batch.from_data_list(hba_graphs) if hba_graphs else None,
        "hbd_graph_batch": Batch.from_data_list(hbd_graphs) if hbd_graphs else None,
        "neutral_component_positions": torch.tensor(neutral_positions, dtype=torch.long).reshape(-1, 2),
        "ionic_component_positions": torch.tensor(ionic_positions, dtype=torch.long).reshape(-1, 2),
        "cation_component_positions": torch.tensor(cation_positions, dtype=torch.long).reshape(-1, 2),
        "anion_component_positions": torch.tensor(anion_positions, dtype=torch.long).reshape(-1, 2),
        "des_component_positions": torch.tensor(des_positions, dtype=torch.long).reshape(-1, 2),
        "hba_component_positions": torch.tensor(hba_positions, dtype=torch.long).reshape(-1, 2),
        "hbd_component_positions": torch.tensor(hbd_positions, dtype=torch.long).reshape(-1, 2),
        "neutral_graph_indices": torch.tensor(neutral_graph_indices, dtype=torch.long),
        "cation_graph_indices": torch.tensor(cation_graph_indices, dtype=torch.long),
        "anion_graph_indices": torch.tensor(anion_graph_indices, dtype=torch.long),
        "hba_graph_indices": torch.tensor(hba_graph_indices, dtype=torch.long),
        "hbd_graph_indices": torch.tensor(hbd_graph_indices, dtype=torch.long),
        "des_ratio_features": torch.tensor(des_ratio_features, dtype=torch.float).reshape(-1, 4),
    }


def nrtl_collate_fn(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    task_types = {sample["task_type"] for sample in samples}
    if len(task_types) != 1:
        raise ValueError(f"Each batch must have a single task type: {sorted(task_types)}")

    component_types, component_mask = component_type_tensor(samples)
    embedding_branches, component_type_names = embedding_branch_tensor(samples)
    batch: dict[str, Any] = {
        "task_type": samples[0]["task_type"],
        "sample_id": [sample["sample_id"] for sample in samples],
        "sample_weight": torch.tensor(
            [sample.get("sample_weight", 1.0) for sample in samples],
            dtype=torch.float,
        ),
        "system_key": [sample["system_key"] for sample in samples],
        "temperature_K": torch.tensor([sample["temperature_K"] for sample in samples], dtype=torch.float),
        "pressure_kPa": torch.tensor([sample["pressure_kPa"] for sample in samples], dtype=torch.float),
        "component_type_ids": component_types,
        "embedding_branch_ids": embedding_branches,
        "component_type_names": component_type_names,
        "component_identity_names": component_identity_names(samples),
        "component_mask": component_mask,
    }
    batch.update(collate_component_graphs(samples))

    if batch["task_type"] == "activity_coefficient":
        batch["composition_x"] = pad_float_vectors([sample["composition_x"] for sample in samples])
        batch["target_component_index"] = torch.tensor(
            [sample["target_component_index"] for sample in samples],
            dtype=torch.long,
        )
        batch["target_ln_gamma"] = torch.tensor(
            [sample["target_ln_gamma"] for sample in samples],
            dtype=torch.float,
        )
        batch["target_gamma"] = torch.tensor(
            [sample["target_gamma"] for sample in samples],
            dtype=torch.float,
        )
        batch["observation_type"] = [sample["observation_type"] for sample in samples]
        batch["observation_type_id"] = torch.tensor(
            [OBSERVATION_TYPE_TO_ID.get(sample["observation_type"], 0) for sample in samples],
            dtype=torch.long,
        )
    elif batch["task_type"] == "tieline_equilibrium":
        batch["phase1_x"] = pad_float_vectors([sample["phase1_x"] for sample in samples])
        batch["phase2_x"] = pad_float_vectors([sample["phase2_x"] for sample in samples])
        feed_vectors = [
            sample.get("feed_x")
            or [
                0.5 * left + 0.5 * right
                for left, right in zip(sample["phase1_x"], sample["phase2_x"])
            ]
            for sample in samples
        ]
        batch["feed_x"] = pad_float_vectors(feed_vectors)
        batch["feed_source"] = [
            sample.get("feed_source", "constructed_tieline_midpoint")
            for sample in samples
        ]
        batch["feed_phase1_fraction"] = torch.tensor(
            [sample.get("feed_phase1_fraction", 0.5) for sample in samples],
            dtype=torch.float,
        )
        batch["feed_phase_fraction_source"] = [
            sample.get("feed_phase_fraction_source", "constructed_midpoint")
            for sample in samples
        ]
        batch["feed_tieline_residual"] = torch.tensor(
            [sample.get("feed_tieline_residual", 0.0) for sample in samples],
            dtype=torch.float,
        )
        batch["feed_on_tieline"] = torch.tensor(
            [sample.get("feed_on_tieline", True) for sample in samples],
            dtype=torch.bool,
        )
        phase1_detection_limits = [
            sample.get("phase1_detection_limit", [math.nan] * len(sample["phase1_x"]))
            for sample in samples
        ]
        phase2_detection_limits = [
            sample.get("phase2_detection_limit", [math.nan] * len(sample["phase2_x"]))
            for sample in samples
        ]
        phase1_status = [
            sample.get("phase1_observation_status")
            or composition_observation_status(sample["phase1_x"], phase1_detection_limits[index])
            for index, sample in enumerate(samples)
        ]
        phase2_status = [
            sample.get("phase2_observation_status")
            or composition_observation_status(sample["phase2_x"], phase2_detection_limits[index])
            for index, sample in enumerate(samples)
        ]
        batch["phase1_detection_limit"] = pad_float_vectors(phase1_detection_limits)
        batch["phase2_detection_limit"] = pad_float_vectors(phase2_detection_limits)
        batch["phase1_observation_status"] = pad_int_vectors(phase1_status)
        batch["phase2_observation_status"] = pad_int_vectors(phase2_status)
        batch["endpoint_mass_basis"] = torch.tensor(
            [sample.get("endpoint_mass_basis", False) for sample in samples], dtype=torch.bool)
        batch["endpoint_molar_masses"] = pad_float_vectors([
            sample.get("endpoint_molar_masses", [1.] * len(sample["phase1_x"]))
            for sample in samples], pad_value=1.)
        for phase in (1, 2):
            batch[f"phase{phase}_native"] = pad_float_vectors([
                sample.get(f"phase{phase}_native", sample[f"phase{phase}_x"])
                for sample in samples], pad_value=0.)
        batch["equilibrium_type"] = [sample["equilibrium_type"] for sample in samples]
        batch["equilibrium_type_id"] = torch.tensor(
            [EQUILIBRIUM_TYPE_TO_ID.get(sample["equilibrium_type"], 0) for sample in samples],
            dtype=torch.long,
        )
    return batch
