from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real
from typing import Any

from rdkit import Chem, rdBase


RDKIT_VERSION = rdBase.rdkitVersion


@dataclass(frozen=True)
class SmilesNormalization:
    raw: str | None
    canonical: str | None
    valid: bool
    error: str | None


def _is_missing_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, Real):
        try:
            if math.isnan(value):
                return True
        except (TypeError, ValueError):
            pass
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null", "<na>", "nat"}


_MISSING_RESULT = SmilesNormalization(
    raw=None, canonical=None, valid=False, error="missing"
)
_NORMALIZE_CACHE_SIZE = 1 << 16


@lru_cache(maxsize=_NORMALIZE_CACHE_SIZE)
def _canonicalize_stripped(raw: str) -> SmilesNormalization:
    try:
        mol = Chem.MolFromSmiles(raw)
    except Exception:
        mol = None
    if mol is None:
        return SmilesNormalization(raw=raw, canonical=None, valid=False, error="rdkit_parse_failed")

    try:
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return SmilesNormalization(
            raw=raw,
            canonical=None,
            valid=False,
            error="rdkit_canonicalization_failed",
        )

    try:
        roundtrip_mol = Chem.MolFromSmiles(canonical)
    except Exception:
        roundtrip_mol = None
    if roundtrip_mol is None:
        return SmilesNormalization(
            raw=raw,
            canonical=canonical,
            valid=False,
            error="rdkit_roundtrip_parse_failed",
        )

    try:
        roundtrip_canonical = Chem.MolToSmiles(
            roundtrip_mol,
            canonical=True,
            isomericSmiles=True,
        )
    except Exception:
        return SmilesNormalization(
            raw=raw,
            canonical=canonical,
            valid=False,
            error="rdkit_roundtrip_canonicalization_failed",
        )
    if roundtrip_canonical != canonical:
        return SmilesNormalization(
            raw=raw,
            canonical=canonical,
            valid=False,
            error="canonicalization_unstable",
        )

    return SmilesNormalization(raw=raw, canonical=canonical, valid=True, error=None)


def normalize_smiles(value: Any) -> SmilesNormalization:
    if _is_missing_like(value):
        return _MISSING_RESULT
    return _canonicalize_stripped(str(value).strip())


def require_canonical_smiles(value: Any) -> str:
    normalization = normalize_smiles(value)
    if not normalization.valid or normalization.canonical is None:
        raise ValueError(
            f"SMILES normalization failed: error={normalization.error}, raw={normalization.raw!r}"
        )
    return normalization.canonical
