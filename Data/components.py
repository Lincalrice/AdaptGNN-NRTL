from __future__ import annotations

import math

def des_hbd_members(component):
    """Return donor species and their mole fractions within the donor pool."""
    members=(component.get("stoichiometry") or {}).get("hbd_members")
    if members is None:
        return [{"smiles":component.get("hbd_smiles"),"fraction":1.0}]
    if not members or any(not math.isfinite(float(m["fraction"])) or float(m["fraction"])<=0 for m in members):
        raise ValueError("DES donor pool requires positive finite member fractions")
    if abs(sum(float(m["fraction"]) for m in members)-1)>1e-8:
        raise ValueError("DES donor member fractions must sum to one")
    return members
