from __future__ import annotations

import hashlib
from typing import Any

from Data.smiles import normalize_smiles, require_canonical_smiles


GRAPH_CACHE_SCHEMA_VERSION = 3


def graph_key_for_smiles(smiles: Any, graph_role: Any = "molecule") -> str:
    canonical_smiles = require_canonical_smiles(smiles)
    role = str(graph_role).strip() if graph_role is not None else ""
    role = role or "molecule"
    digest = hashlib.sha1(f"{role}||{canonical_smiles}".encode("utf-8")).hexdigest()[:16]
    return f"graph_{digest}"


def resolve_graph_smiles(canonical_value: Any, source_value: Any = None) -> tuple[str, str]:
    canonical_smiles = require_canonical_smiles(canonical_value)
    source_normalization = normalize_smiles(source_value)
    if source_normalization.error == "missing":
        source_normalization = normalize_smiles(canonical_value)
    if not source_normalization.valid or source_normalization.raw is None:
        raise ValueError(
            "Cannot canonicalize graph source_smiles: "
            f"error={source_normalization.error}, raw={source_normalization.raw!r}"
        )
    if source_normalization.canonical != canonical_smiles:
        raise ValueError(
            "Graph source_smiles and canonical SMILES differ: "
            f"source={source_normalization.raw!r}, canonical={canonical_smiles!r}"
        )
    return canonical_smiles, source_normalization.raw
